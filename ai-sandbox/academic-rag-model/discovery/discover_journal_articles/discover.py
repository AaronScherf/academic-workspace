"""
discover.py
CLI entry point per spec S2/S4: python -m discovery.discover_journal_articles.discover.
Wires discovery -> relevance scoring -> dedup -> access -> topic routing
-> sidecar -> manifest -> optional Zotero sync, in that order. Never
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
from discovery.discover_journal_articles.access import resolve_full_text
from discovery.discover_journal_articles.atomic_io import write_bytes_atomic
from discovery.discover_journal_articles.discovery import (
    doi_url,
    resolve_work_by_doi,
    resolve_work_by_openalex_id,
    resolve_works,
)
from discovery.discover_journal_articles.funnel import Funnel, format_report, load_runs
from discovery.discover_journal_articles.manifest import (
    load_manifest,
    manifest_key,
    manifest_path,
    record_outcome,
    save_manifest,
    skip_already_seen,
)
from discovery.discover_journal_articles.metadata_sidecar import write_sidecar
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.reference_gate import (
    build_citation, decide, make_client, write_reference_check_file,
)
from discovery.discover_journal_articles.relevance import (
    _DEFAULT_MODEL_NAME, load_relevance_model, select_relevant_works,
)
from discovery.discover_journal_articles.topic_routing import pdf_filename, route_to_folder
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist
from discovery.discover_journal_articles.zotero_sync import sync_to_zotero

_DEFAULT_BATCH_SIZE = 25
_DEFAULT_MAX_RESULTS = 100
_DEFAULT_MAX_EXAMINED = 300
_DEFAULT_RELEVANCE_THRESHOLD = 0.5


def _source_of(work) -> str:
    """A Candidate names its source; a Work from resolve_works came from OpenAlex."""
    return getattr(work, "source", "") or "openalex"


def _count_stage(works, funnel: Funnel, stage: str):
    for work in works:
        funnel.count(_source_of(work), stage)
        yield work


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


def run(args: argparse.Namespace) -> dict:
    mailto = getattr(args, "mailto", None) or os.environ.get("OPENALEX_CONTACT_EMAIL")
    core_api_key = getattr(args, "core_api_key", None) or os.environ.get("CORE_API_KEY")

    manifest_file = manifest_path(args.articles_dir)
    manifest = load_manifest(manifest_file)
    counts = {
        "retrieved": 0, "examined": 0, "accepted": 0, "already_seen": 0,
        "fetched": 0, "needs_manual": 0, "stopped_reason": None,
        # Populated below with the on-disk path of every PDF this run
        # actually fetched -- run_all.py (TODO-0037) scopes its downstream
        # conversion/index-card stage to exactly these, never the whole
        # corpus, so a combined discover+convert invocation never silently
        # reconverts papers that were already on disk before this run.
        "fetched_paths": [],
    }

    time_budget_seconds = getattr(args, "time_budget_seconds", None)
    deadline = time.monotonic() + time_budget_seconds if time_budget_seconds else None

    check_references = bool(getattr(args, "check_references", False))
    client = make_client() if check_references else None
    held: list[tuple[str, str]] = []
    if check_references:
        counts.update({"reference_held": 0, "reference_defect": 0, "no_doi_unchecked": 0})

    funnel = Funnel(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"), Query.from_args(args),
        model=_DEFAULT_MODEL_NAME, threshold=args.relevance_threshold,
    )

    def record_rejected(work, score):
        funnel.below_threshold(_source_of(work), manifest_key(work), work.title, score)

    model = load_relevance_model()
    works = resolve_works(args.faculty, args.topic, mailto, args.batch_size)
    found_works = _count_stage(_count_retrieved(works, counts), funnel, "found")
    unseen_works = _count_stage(skip_already_seen(found_works, manifest, counts), funnel, "new")
    # "scored" counts what the scorer pulled and examined, not the one extra it reads to hit its ceiling.
    examined_sources: list[str] = []

    def note_sources(stream):
        for work in stream:
            examined_sources.append(_source_of(work))
            yield work

    scored, examined = select_relevant_works(
        note_sources(unseen_works), model, args.relevance_prompt, args.relevance_threshold,
        args.max_results, args.max_examined, on_rejected=record_rejected,
    )
    for source in examined_sources[:examined]:
        funnel.count(source, "scored")
    for scored_work in scored:
        funnel.count(_source_of(scored_work.work), "relevant")
    counts["examined"] = examined
    counts["accepted"] = len(scored)

    for scored_work in scored:
        if deadline is not None and time.monotonic() >= deadline:
            counts["stopped_reason"] = "time_budget_exhausted"
            break

        work = scored_work.work
        key = manifest_key(work)

        reference_note = None
        if check_references:
            if work.doi is None:
                counts["no_doi_unchecked"] += 1
            else:
                citation = build_citation(work)
                decision = decide(citation, work.doi, client)
                if not decision.fetch:
                    counts["reference_defect" if decision.outcome == "reference_defect" else "reference_held"] += 1
                    held.append((citation, work.doi))
                    funnel.count(_source_of(work), "identity_held")
                    continue
                reference_note = decision.caveat or None

        result = resolve_full_text(work, mailto, core_api_key, deadline=deadline)
        if result.status == "fetched":
            folder = route_to_folder(args.articles_dir, work)
            pdf_path = folder / pdf_filename(work)
            write_bytes_atomic(pdf_path, result.content)
            write_sidecar(pdf_path, work, scored_work.score, result.tier, reference_note=reference_note)
            record_outcome(manifest, key, "fetched", folder=folder.name,
                           metadata={"reference_check_note": reference_note} if reference_note else None)
            counts["fetched"] += 1
            funnel.count(_source_of(work), "fetched")
            counts["fetched_paths"].append(str(pdf_path))
            if args.zotero:
                _sync_zotero_if_configured(work, pdf_path, folder.name, args)
        else:
            folder = route_to_folder(args.articles_dir, work)
            record_outcome(manifest, key, "needs_manual", folder=folder.name, metadata={
                "title": work.title,
                "authors": work.authors,
                "year": work.year,
                "doi_url": doi_url(work),
                **({"reference_check_note": reference_note} if reference_note else {}),
            })
            counts["needs_manual"] += 1
            funnel.count(_source_of(work), "needs_manual")

    save_manifest(manifest_file, manifest)
    write_needs_manual_worklist(manifest, args.articles_dir)
    if check_references:
        write_reference_check_file(args.articles_dir, held)
    funnel.stopped_reason = counts["stopped_reason"]
    funnel.write(args.articles_dir)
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

        work = resolve_work_by_openalex_id(key, mailto) if key.startswith("http") else resolve_work_by_doi(key, mailto)
        if work is None:
            counts["not_found"] += 1
            continue

        result = resolve_full_text(work, mailto, core_api_key)
        if result.status == "fetched":
            folder = route_to_folder(args.articles_dir, work)
            pdf_path = folder / pdf_filename(work)
            write_bytes_atomic(pdf_path, result.content)
            write_sidecar(pdf_path, work, entry.get("relevance_score"), result.tier)
            record_outcome(manifest, key, "fetched", folder=folder.name)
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
             "candidate's abstract, not just matched by author/topic name. Required unless using --retry.",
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
        help="Re-attempt access for this existing needs_manual manifest key (bare DOI only; repeatable). "
             "Skips discovery/scoring entirely and touches no other manifest entry.",
    )
    parser.add_argument("--zotero", action="store_true", help="Also sync fetched papers into Zotero.")
    parser.add_argument("--check-references", action="store_true",
                        help="Before downloading, check each work's DOI against the registry that issued it; a "
                             "work whose registered title or authors disagree is held, not fetched.")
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

    if not args.relevance_prompt:
        parser.error("--relevance-prompt is required (unless using --retry)")
    if not args.faculty and not args.topic:
        parser.error("at least one --faculty or --topic is required (unless using --retry)")

    counts = run(args)

    print(f"\nRetrieved: {counts['retrieved']}")
    print(f"Examined and scored: {counts['examined']}")
    print(f"Already seen (skipped): {counts['already_seen']}")
    print(f"Accepted (passed relevance threshold): {counts['accepted']}")
    print(f"Fetched: {counts['fetched']}")
    print(f"Needs manual download: {counts['needs_manual']}")
    if "reference_held" in counts:
        print(f"Reference check: {counts['reference_defect']} defective and {counts['reference_held']} held "
              f"(not fetched), {counts['no_doi_unchecked']} with no DOI fetched unchecked.")
        if counts["reference_defect"] or counts["reference_held"]:
            print(f"Held DOIs: {Path(args.articles_dir) / '.discovery' / 'reference_check.md'}")
    if counts["stopped_reason"]:
        print(f"\nWARNING: run stopped early ({counts['stopped_reason']}); the counts above are partial.")
    if counts["needs_manual"] or counts["already_seen"]:
        print(f"Manual-download worklist: {Path(args.articles_dir) / 'needs_manual_downloads.md'}")
    report = format_report(load_runs(args.articles_dir)[-1:])
    if report:
        print(f"\n{report}")


if __name__ == "__main__":
    main()
