"""
discover.py
CLI entry point per spec S2/S4: python -m discovery.discover_journal_articles.discover.
Wires the two halves of a run: identify (search every source -> known
filter -> relevance scoring -> identity check -> manifest) then acquire
(access -> topic routing -> sidecar -> optional Zotero sync). --no-fetch
stops after the first; --acquire-relevant runs only the second. Never
imports indexer/ and never invokes convert_journal_articles.py -- a PDF
(+ sidecar) on disk is this subproject's entire contract with the rest
of the pipeline.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from core.env.gemini_utils import load_dotenv_override
from core.env.openalex import describe_quota, low_budget_warning, openalex_key, openalex_quota
from discovery.discover_journal_articles.access import resolve_full_text
from discovery.discover_journal_articles.acquire import acquire
from discovery.discover_journal_articles.atomic_io import write_bytes_atomic
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import (
    resolve_work_by_doi,
    resolve_work_by_openalex_id,
)
from discovery.discover_journal_articles.funnel import Funnel, format_report, load_runs
from discovery.discover_journal_articles.identity import identity_decision, key_for, record_relevant, transition
from discovery.discover_journal_articles.manifest import (
    is_doi_key,
    is_openalex_key,
    load_manifest,
    manifest_path,
    save_manifest,
    skip_already_seen,
)
from discovery.discover_journal_articles.metadata_sidecar import write_sidecar
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.reference_gate import (
    build_citation, make_client, write_reference_check_file,
)
from discovery.discover_journal_articles.relevance import (
    _DEFAULT_MODEL_NAME, load_relevance_model, score_candidates, select_relevant, source_of,
)
from discovery.discover_journal_articles.sources import search_all
from discovery.discover_journal_articles.sources.base import SourceAdapter
from discovery.discover_journal_articles.sources.crossref import CrossrefAdapter
from discovery.discover_journal_articles.sources.datacite import DataCiteAdapter
from discovery.discover_journal_articles.sources.reliefweb import ReliefWebAdapter
from discovery.discover_journal_articles.sources.worldbank import WorldBankAdapter
from discovery.discover_journal_articles.sources.file_import import SUPPORTED_SUFFIXES, FileImportAdapter
from discovery.discover_journal_articles.sources.openalex import OpenAlexAdapter
from discovery.discover_journal_articles.topic_routing import pdf_filename, route_to_folder
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist
from discovery.discover_journal_articles.zotero_sync import sync_to_zotero

_DEFAULT_BATCH_SIZE = 25
_DEFAULT_MAX_RESULTS = 100
_DEFAULT_MAX_EXAMINED = 300
_DEFAULT_RELEVANCE_THRESHOLD = 0.5
_WAYS_TO_RUN = (
    "Ways to run: --relevance-prompt with --topic, --faculty or --import-file (plus --import-label); "
    "--query-file with a saved query; --acquire-relevant to fetch papers already recorded as relevant; "
    "--retry with a needs_manual key."
)


def _count_stage(works, funnel: Funnel, stage: str):
    for work in works:
        funnel.count(source_of(work), stage)
        yield work


def _count_scored(scored, funnel: Funnel):
    for item in scored:
        funnel.count(source_of(item.candidate), "scored")
        yield item


def _count_retrieved(works, counts: dict):
    """Wraps the lazy resolve_works() generator to count every candidate
    OpenAlex actually returned, before skip_already_seen filters any of
    them -- spec A.3's "retrieved" count, distinct from "already_seen"
    (deduplicated) and "examined" (scored)."""
    for work in works:
        counts["retrieved"] += 1
        yield work


def _sync_zotero_if_configured(work, pdf_path, topic_folder: str, args) -> None:
    library_id = getattr(args, "zotero_library_id", None) or os.environ.get("ZOTERO_LIBRARY_ID")
    api_key = getattr(args, "zotero_api_key", None) or os.environ.get("ZOTERO_API_KEY")
    if not library_id or not api_key:
        print("WARNING: --zotero passed but ZOTERO_LIBRARY_ID/ZOTERO_API_KEY not set; skipping sync.")
        return
    try:
        sync_to_zotero(work, pdf_path, topic_folder, library_id, api_key)
    except Exception as err:
        print(f"WARNING: Zotero sync failed for {pdf_path.name}: {err}")


def _query_for(args: argparse.Namespace) -> Query:
    """The saved --query-file when there is one; otherwise this run's flags, saved there if it was named."""
    query_file = getattr(args, "query_file", None)
    if query_file and Path(query_file).exists():
        ignored = [flag for flag, name in (("--topic", "topic"), ("--faculty", "faculty"),
                                           ("--relevance-prompt", "relevance_prompt"))
                   if getattr(args, name, None)]
        if ignored:
            print(f"WARNING: {query_file} supplies the query; ignoring {', '.join(ignored)}.")
        query = Query.load(query_file)
        print(f"Loaded query from {query_file}")
        unapplied = [name for name in ("year_from", "year_to", "kinds") if getattr(query, name)]
        if unapplied:
            print(f"WARNING: the query sets {', '.join(unapplied)}, which is not applied yet; results are not "
                  "filtered by it.")
        return query
    query = Query.from_args(args)
    if query_file:
        Path(query_file).parent.mkdir(parents=True, exist_ok=True)
        query.save(query_file)
        print(f"Saved this run's query to {query_file}")
    return query


_SEARCH_SOURCES = {"openalex": OpenAlexAdapter, "crossref": CrossrefAdapter, "datacite": DataCiteAdapter,
                   "worldbank": WorldBankAdapter, "reliefweb": ReliefWebAdapter}


def _adapters(args: argparse.Namespace, query: Query, mailto: str) -> list[SourceAdapter]:
    adapters: list[SourceAdapter] = []
    import_file = getattr(args, "import_file", None)
    if import_file:  # first, so the run's ceilings cannot be used up before the owner's list is read
        adapters.append(FileImportAdapter(import_file, args.import_label, mailto))
    if query.topics or query.authors or query.seeds:
        # In the order named: the run's ceilings are shared, so an earlier source can use them up.
        names = dict.fromkeys(getattr(args, "source", None) or ["openalex"])
        adapters.extend(_SEARCH_SOURCES[name](mailto) for name in names)
    return adapters


def _deadline(args: argparse.Namespace) -> float | None:
    seconds = getattr(args, "time_budget_seconds", None)
    return time.monotonic() + seconds if seconds else None


def _new_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _zotero_hook(args: argparse.Namespace):
    if not getattr(args, "zotero", False):
        return None
    return lambda c, path, folder: _sync_zotero_if_configured(c, path, folder, args)


def identify(
    args: argparse.Namespace, query: Query, adapters: list[SourceAdapter], manifest: dict, funnel: Funnel,
    counts: dict | None = None, held: list | None = None, deadline: float | None = None,
) -> list[str]:
    """Search, known filter, scoring, selection and identity check. Records what passes as "relevant", saves the
    manifest and returns those keys; nothing is downloaded. `counts` gets the run's totals and `held` the
    (citation, DOI) pairs the reference check refused."""
    counts = {} if counts is None else counts
    held = [] if held is None else held
    for name in ("retrieved", "examined", "accepted", "already_seen"):
        counts.setdefault(name, 0)
    counts.setdefault("stopped_reason", None)
    check_references = bool(getattr(args, "check_references", False))
    client = make_client() if check_references else None
    if check_references:
        for name in ("reference_held", "reference_defect", "no_doi_unchecked"):
            counts.setdefault(name, 0)

    model = load_relevance_model()
    candidates = search_all(query, adapters, args.batch_size, funnel=funnel)
    found = _count_stage(_count_retrieved(candidates, counts), funnel, "found")
    unseen = _count_stage(skip_already_seen(found, manifest, counts), funnel, "new")
    scored_stream = _count_scored(score_candidates(unseen, model, query.relevance_prompt), funnel)
    scored, examined = select_relevant(
        scored_stream, args.relevance_threshold, args.max_results, args.max_examined, funnel=funnel,
    )
    for scored_work in scored:
        funnel.count(source_of(scored_work.candidate), "relevant")
    counts["examined"] = examined
    counts["accepted"] = len(scored)

    relevant_keys: list[str] = []
    for scored_work in scored:
        work = scored_work.candidate
        source = source_of(work)
        verdict, reference_note = "unchecked", None
        if check_references:
            # The check needs the network, so it stops at the deadline; an unchecked paper is not recorded.
            if deadline is not None and time.monotonic() >= deadline:
                counts["stopped_reason"] = "time_budget_exhausted"
                break
            if work.doi is None:
                counts["no_doi_unchecked"] += 1
            else:
                verdict, decision = identity_decision(work, client, check_references)
                if verdict == "held":
                    counts["reference_defect" if decision.outcome == "reference_defect" else "reference_held"] += 1
                    held.append((build_citation(work), work.doi))
                    funnel.count(source, "identity_held")
                    continue
                reference_note = decision.caveat or None

        candidate = work if isinstance(work, Candidate) else Candidate.from_work(work)
        try:
            key = record_relevant(manifest, candidate, scored_work.score, scored_work.scored_from, reference_note)
        except ValueError as err:  # one record that cannot be keyed must not stop the run
            print(f"WARNING: not recorded: {err}")
            funnel.failure(source, f"not recorded: {err}")
            continue
        funnel.count(source, f"identity_{verdict}")
        if not getattr(args, "no_fetch", False):  # queued on disk now, so that even a killed run is taken up again
            manifest[key]["fetch_pending"] = True
        if key in relevant_keys:  # merged with a paper this run already recorded
            funnel.duplicate(source, key_for(candidate), candidate.title, key)
        else:
            relevant_keys.append(key)

    save_manifest(manifest_path(args.articles_dir), manifest)
    return relevant_keys


def _warn_stopped(counts: dict, unrecorded: bool = False) -> None:
    """`unrecorded`: the reference check stopped part way, so some relevant papers are not in the manifest."""
    if counts["stopped_reason"]:
        print("WARNING: the time budget ran out before every relevant paper was tried; papers recorded as relevant "
              "but not tried stay recorded as relevant. The next search run tries the ones queued for it; "
              "--acquire-relevant fetches them all now.")
    if unrecorded:
        print("WARNING: the reference check did not reach every paper, and those were not recorded: rerun the "
              "search for them (--acquire-relevant will not find them).")


def _check_recorded(
    manifest: dict, targets: list[str], funnel: Funnel, deadline: float | None, counts: dict, held: list,
    carried: set[str] = frozenset(),
) -> list[str]:
    """The reference check for entries recorded earlier: the keys among `targets` that may be fetched. A held or
    defective one is counted, added to `held` and left "relevant", out of the queue the next run takes up."""
    client = make_client()
    keys: list[str] = []
    for key in targets:
        entry = manifest[key]
        if deadline is not None and time.monotonic() >= deadline:
            counts["stopped_reason"] = "time_budget_exhausted"
            break
        candidate = Candidate.from_dict(entry["candidate"])
        verdict, decision = identity_decision(candidate, client, True)
        if candidate.doi is None:
            counts["no_doi_unchecked"] += 1
        funnel.count(source_of(candidate) + (" (carried over)" if key in carried else ""), f"identity_{verdict}")
        if verdict == "held":
            if not (decision.tier == "UNRESOLVED" or decision.reason.startswith("check failed:")):  # outage: stay queued
                entry.pop("fetch_pending", None)
            counts["reference_defect" if decision.outcome == "reference_defect" else "reference_held"] += 1
            held.append((build_citation(candidate), candidate.doi))
            continue
        if decision is not None and decision.caveat:
            entry["reference_check_note"] = decision.caveat
        keys.append(key)
    return keys


def _acquire_recorded(args: argparse.Namespace, mailto: str, core_api_key: str | None) -> dict:
    """--acquire-relevant: full text for every "relevant" manifest entry, with no search."""
    manifest_file = manifest_path(args.articles_dir)
    manifest = load_manifest(manifest_file)
    deadline = _deadline(args)
    funnel = Funnel(_new_run_id(), None)
    checks: dict = {}
    try:
        keys = None
        if getattr(args, "check_references", False):
            checks = {"reference_held": 0, "reference_defect": 0, "no_doi_unchecked": 0, "stopped_reason": None}
            held: list[tuple[str, str]] = []
            targets = [k for k, e in manifest.items() if e.get("status") == "relevant"]
            keys = _check_recorded(manifest, targets, funnel, deadline, checks, held)
            write_reference_check_file(args.articles_dir, held)
        counts = acquire(args.articles_dir, manifest, keys, mailto, core_api_key,
                         deadline=deadline, funnel=funnel, zotero=_zotero_hook(args))
        stopped = checks.pop("stopped_reason", None)
        counts.update(checks)
        counts["stopped_reason"] = stopped or counts["stopped_reason"]
        funnel.stopped_reason = counts["stopped_reason"]
    except BaseException:
        funnel.stopped_reason = "error"
        raise
    finally:
        save_manifest(manifest_file, manifest)
        funnel.write(args.articles_dir)
    _warn_stopped(counts)
    write_needs_manual_worklist(manifest, args.articles_dir)
    return counts


def _report_openalex_budget(before: bool = False) -> None:
    """With a key, warns before a search if little of today's budget is left, and says what is left after it. Asking
    costs nothing, and a failure to ask is ignored."""
    quota = openalex_quota() if openalex_key() else None
    if quota is None:
        return
    if not before:
        print(describe_quota(quota))
    warning = low_budget_warning(quota)
    if warning:
        print(warning)


def run(args: argparse.Namespace) -> dict:
    mailto = getattr(args, "mailto", None) or os.environ.get("OPENALEX_CONTACT_EMAIL")
    core_api_key = getattr(args, "core_api_key", None) or os.environ.get("CORE_API_KEY")
    if getattr(args, "acquire_relevant", False):
        return _acquire_recorded(args, mailto, core_api_key)

    query = _query_for(args)
    manifest_file = manifest_path(args.articles_dir)
    manifest = load_manifest(manifest_file)
    counts = {
        "retrieved": 0, "examined": 0, "accepted": 0, "already_seen": 0,
        "fetched": 0, "needs_manual": 0, "stopped_reason": None, "carried_over": 0,
        # Populated below with the on-disk path of every PDF this run
        # actually fetched -- run_all.py (TODO-0037) scopes its downstream
        # conversion/index-card stage to exactly these, never the whole
        # corpus, so a combined discover+convert invocation never silently
        # reconverts papers that were already on disk before this run.
        "fetched_paths": [],
    }
    deadline = _deadline(args)
    held: list[tuple[str, str]] = []
    funnel = Funnel(_new_run_id(), query, model=_DEFAULT_MODEL_NAME, threshold=args.relevance_threshold)

    _report_openalex_budget(before=True)
    try:
        relevant_keys = identify(args, query, _adapters(args, query, mailto), manifest, funnel,
                                 counts=counts, held=held, deadline=deadline)
        unrecorded = counts["stopped_reason"] is not None  # only the reference check stops identify
        leftovers = [] if getattr(args, "no_fetch", False) else [
            k for k, e in manifest.items()
            if e.get("status") == "relevant" and e.get("fetch_pending") and k not in relevant_keys
        ]
        counts["carried_over"] = len(leftovers)
        if leftovers:
            print(f"Also trying {len(leftovers)} paper(s) that an earlier run did not get to.")
        carried = set(leftovers)
        if getattr(args, "check_references", False):
            leftovers = _check_recorded(manifest, leftovers, funnel, deadline, counts, held, carried)
            write_reference_check_file(args.articles_dir, held)
        if getattr(args, "no_fetch", False):
            print(f"Not fetching (--no-fetch): {len(relevant_keys)} paper(s) recorded as relevant; fetch them "
                  "with `python -m discovery.discover_journal_articles.discover --acquire-relevant`.")
        else:
            acquired = acquire(args.articles_dir, manifest, leftovers + relevant_keys, mailto, core_api_key,
                               deadline=deadline, funnel=funnel, zotero=_zotero_hook(args), carried=carried)
            for name in ("fetched", "needs_manual", "fetched_paths"):
                counts[name] = acquired[name]
            counts["stopped_reason"] = counts["stopped_reason"] or acquired["stopped_reason"]
        funnel.stopped_reason = counts["stopped_reason"]
    except BaseException:
        funnel.stopped_reason = "error"
        raise
    finally:
        save_manifest(manifest_file, manifest)  # files already written stay recorded
        funnel.write(args.articles_dir)

    _warn_stopped(counts, unrecorded)
    _report_openalex_budget()
    write_needs_manual_worklist(manifest, args.articles_dir)
    failed = [f["source"] for f in funnel.record()["failures"]]
    if failed:  # added only then, so the CLIs can exit non-zero
        counts["failed_sources"] = failed
    return counts


def retry_needs_manual(args: argparse.Namespace) -> dict:
    """Re-attempts full-text access for exactly the manifest keys named
    in args.retry, under the current (fixed) fallback chain -- never
    touches discovery/scoring or any other manifest entry. A manifest
    key built from an OpenAlex id (rather than a DOI) is resolved via
    GET /works/{id} directly instead of resolve_work_by_doi."""
    mailto = getattr(args, "mailto", None) or os.environ.get("OPENALEX_CONTACT_EMAIL")
    core_api_key = getattr(args, "core_api_key", None) or os.environ.get("CORE_API_KEY")

    manifest_file = manifest_path(args.articles_dir)
    manifest = load_manifest(manifest_file)
    counts = {"fetched": 0, "needs_manual": 0, "not_found": 0}

    for key in args.retry:
        entry = manifest.get(key)
        if entry is None or entry.get("status") != "needs_manual":
            counts["not_found"] += 1
            continue

        if is_doi_key(key):
            work = resolve_work_by_doi(key, mailto)
        else:  # any other key cannot be looked up
            work = resolve_work_by_openalex_id(key, mailto) if is_openalex_key(key) else None
        if work is None:
            counts["not_found"] += 1
            continue

        result = resolve_full_text(work, mailto, core_api_key)
        if result.status == "fetched":
            folder = route_to_folder(args.articles_dir, work)
            pdf_path = folder / pdf_filename(work)
            write_bytes_atomic(pdf_path, result.content)
            write_sidecar(pdf_path, work, entry.get("relevance_score"), result.tier)
            transition(manifest, key, "fetched", folder=folder.name, metadata={"pdf_name": pdf_path.name})
            counts["fetched"] += 1
        else:
            counts["needs_manual"] += 1

    save_manifest(manifest_file, manifest)
    write_needs_manual_worklist(manifest, args.articles_dir)
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Resolve a faculty name or topic query into full-text PDFs under research/journal-articles/."
    )
    parser.add_argument("--faculty", action="append", default=[], help="Faculty name to query (repeatable).")
    parser.add_argument("--topic", action="append", default=[], help="Topic/keyword query (repeatable).")
    parser.add_argument(
        "--relevance-prompt",
        help="Free-text description of what you're actually looking for -- scored against each "
             "candidate's abstract, not just matched by author/topic name. Required unless using --retry, "
             "--acquire-relevant or a saved --query-file.",
    )
    parser.add_argument("--relevance-threshold", type=float, default=_DEFAULT_RELEVANCE_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-results", type=int, default=_DEFAULT_MAX_RESULTS)
    parser.add_argument("--max-examined", type=int, default=_DEFAULT_MAX_EXAMINED)
    parser.add_argument(
        "--time-budget-seconds", type=float, default=900.0,
        help="Stop the fetch loop cleanly after this many seconds of wall-clock time, reporting partial "
             "counts instead of implying the run completed. Default 900 (15 min), per spec A.5; pass 0 "
             "for no limit.",
    )
    parser.add_argument(
        "--retry", action="append", default=[], metavar="ID",
        help="Re-attempt access for this existing needs_manual manifest key (a DOI or an OpenAlex ID; repeatable). "
             "Skips discovery/scoring entirely and touches no other manifest entry.",
    )
    parser.add_argument("--zotero", action="store_true", help="Also sync fetched papers into Zotero.")
    parser.add_argument("--check-references", action="store_true",
                        help="Before downloading, check each work's DOI against the registry that issued it; a "
                             "work whose registered title or authors disagree is held, not fetched.")
    parser.add_argument("--no-fetch", action="store_true",
                        help="Stop after recording what is relevant (the reference check still runs); "
                             "download nothing.")
    parser.add_argument("--acquire-relevant", action="store_true",
                        help="Skip the search and fetch every manifest entry recorded as relevant.")
    parser.add_argument("--source", action="append", choices=sorted(_SEARCH_SOURCES),
                        help="Where to search (repeatable; default openalex). Sources are read in the order given "
                             "and share the run's ceilings. Seeds are only followed by openalex.")
    parser.add_argument("--import-file", metavar="PATH",
                        help="Also take candidates from a hand-exported .ris, .bib or .csv list.")
    parser.add_argument("--import-label", metavar="NAME",
                        help="Name of the --import-file source (required with it).")
    parser.add_argument("--query-file", metavar="PATH",
                        help="Load the query from this JSON file; if it does not exist yet, save this run's query "
                             "there.")
    default_articles_dir = Path(__file__).resolve().parent.parent.parent.parent / "research" / "journal-articles"
    parser.add_argument("--articles-dir", default=str(default_articles_dir))
    args = parser.parse_args()

    load_dotenv_override()
    if not os.environ.get("OPENALEX_CONTACT_EMAIL"):
        print("ERROR: OPENALEX_CONTACT_EMAIL must be set in .env (required by OpenAlex/Unpaywall).")
        sys.exit(1)

    if args.retry:
        ignored = [
            flag for flag, present in (
                ("--faculty", bool(args.faculty)),
                ("--topic", bool(args.topic)),
                ("--zotero", args.zotero),
                ("--no-fetch", args.no_fetch),
                ("--acquire-relevant", args.acquire_relevant),
                ("--import-file", bool(args.import_file)),
                ("--query-file", bool(args.query_file)),
            ) if present
        ]
        if ignored:
            print(f"WARNING: --retry ignores {', '.join(ignored)} -- it only re-attempts the named IDs.")
        counts = retry_needs_manual(args)
        print(f"\nRetried: {len(args.retry)}")
        print(f"Fetched: {counts['fetched']}")
        print(f"Still needs manual: {counts['needs_manual']}")
        print(f"Not found / not retryable: {counts['not_found']}")
        return

    if args.acquire_relevant:
        if args.no_fetch:
            parser.error("--acquire-relevant only fetches, so it cannot be combined with --no-fetch")
        ignored = [flag for flag, value in (
            ("--faculty", args.faculty), ("--topic", args.topic), ("--relevance-prompt", args.relevance_prompt),
            ("--import-file", args.import_file), ("--query-file", args.query_file),
        ) if value]
        if ignored:
            print(f"WARNING: --acquire-relevant ignores {', '.join(ignored)} -- it does not search.")
        counts = run(args)
        print(f"\nFetched: {counts['fetched']}")
        print(f"Needs manual download: {counts['needs_manual']}")
        _print_reference_check(counts, args, "fetched")
        _print_outcome(counts, args)
        return

    if args.import_file and not args.import_label:
        parser.error("--import-file needs --import-label <name> to name the source")
    if args.import_file:  # fail here, before the relevance model loads
        if not Path(args.import_file).is_file():
            parser.error(f"--import-file {args.import_file} does not exist")
        if Path(args.import_file).suffix.lower() not in SUPPORTED_SUFFIXES:
            parser.error(f"--import-file {args.import_file}: use one of {', '.join(SUPPORTED_SUFFIXES)}")
    missing = ""
    if args.query_file and not Path(args.query_file).exists():
        missing = f"--query-file {args.query_file} does not exist, so the query is this run's flags. "
    if args.query_file and Path(args.query_file).exists():
        try:
            query = Query.load(args.query_file)
        except (OSError, ValueError, TypeError) as err:
            parser.error(f"could not read --query-file {args.query_file}: {err}")
    else:
        query = Query.from_args(args)
    if not query.relevance_prompt:
        parser.error(f"{missing}--relevance-prompt is required to search. {_WAYS_TO_RUN}")
    if not (query.topics or query.authors or query.seeds or args.import_file):
        parser.error(f"{missing}nothing to search. {_WAYS_TO_RUN}")

    counts = run(args)

    print(f"\nRetrieved: {counts['retrieved']}")
    print(f"Examined and scored: {counts['examined']}")
    print(f"Already seen (skipped): {counts['already_seen']}")
    print(f"Accepted (passed relevance threshold): {counts['accepted']}")
    print(f"Fetched: {counts['fetched']}")
    print(f"Needs manual download: {counts['needs_manual']}")
    _print_reference_check(counts, args, "recorded" if args.no_fetch else "fetched")
    _print_outcome(counts, args)


def _print_reference_check(counts: dict, args: argparse.Namespace, unchecked: str) -> None:
    if "reference_held" not in counts:
        return
    print(f"Reference check: {counts['reference_defect']} defective and {counts['reference_held']} held "
          f"(not fetched), {counts['no_doi_unchecked']} with no DOI {unchecked} unchecked.")
    if counts["reference_defect"] or counts["reference_held"]:
        print(f"Held DOIs: {Path(args.articles_dir) / '.discovery' / 'reference_check.md'}")


def _print_outcome(counts: dict, args: argparse.Namespace) -> None:
    """The end of every search or acquire summary: early stop, worklist and this run's funnel table."""
    if counts["stopped_reason"]:
        print(f"\nWARNING: run stopped early ({counts['stopped_reason']}); the counts above are partial.")
    if counts["needs_manual"] or counts.get("already_seen"):
        print(f"Manual-download worklist: {Path(args.articles_dir) / 'needs_manual_downloads.md'}")
    report = format_report(load_runs(args.articles_dir)[-1:])
    if report:
        print(f"\n{report}")
    _exit_if_a_source_failed(counts)


def _exit_if_a_source_failed(counts: dict) -> None:
    """After the summary: a run that lost a source must not look like a success to a script."""
    if counts.get("failed_sources"):
        print(f"\nERROR: source(s) failed: {', '.join(counts['failed_sources'])}; see the reasons above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
