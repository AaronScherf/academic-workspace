"""
snowball.py
Citation-based snowball sampling per spec 2026-09-02: a third discovery
route seeded from papers already in the corpus, using OpenAlex's own
forward-citation graph ("papers that cite this one") -- no bibliography
text-parsing needed. Deliberately never auto-fetched: propose() records
candidates as a checkbox worklist for human review; confirm() fetches
only what's checked. Reuses the existing relevance/access/manifest/
worklist machinery unchanged.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from core.env.gemini_utils import load_dotenv_override
from discovery.discover_journal_articles.access import resolve_full_text
from discovery.discover_journal_articles.atomic_io import write_bytes_atomic
from discovery.discover_journal_articles.discovery import doi_url, iter_citing_works, resolve_work_by_doi
from discovery.discover_journal_articles.manifest import (
    load_manifest,
    is_title_key,
    manifest_key,
    manifest_path,
    record_outcome,
    save_manifest,
    skip_already_seen,
)
from discovery.discover_journal_articles.metadata_sidecar import write_sidecar
from discovery.discover_journal_articles.reference_gate import (
    build_citation, decide, make_client, write_reference_check_file,
)
from discovery.discover_journal_articles.relevance import load_relevance_model, select_relevant_works
from discovery.discover_journal_articles.topic_routing import pdf_filename, route_to_folder
from discovery.discover_journal_articles.worklist import (
    _read_checked_links,
    write_needs_manual_worklist,
    write_snowball_candidates_worklist,
)

_DEFAULT_BATCH_SIZE = 25
_DEFAULT_MAX_RESULTS = 50
_DEFAULT_MAX_EXAMINED = 200
_DEFAULT_RELEVANCE_THRESHOLD = 0.5


def iter_seed_openalex_ids(manifest: dict, mailto: str, seed_dois: list[str] | None = None):
    """Yields (seed_key, openalex_id) pairs. seed_key is what a
    downstream proposed candidate records as its cites_seed metadata
    (the seed's own DOI when known, else its OpenAlex id); openalex_id
    is what iter_citing_works() actually queries against."""
    if seed_dois:
        for doi in seed_dois:
            work = resolve_work_by_doi(doi, mailto)
            if work is None:
                print(f"WARNING: could not resolve seed DOI {doi!r}; skipping.")
                continue
            yield doi, work.openalex_id
        return

    for key, entry in manifest.items():
        if entry.get("status") not in ("fetched", "downloaded") or is_title_key(key):
            continue
        if key.startswith("http"):
            yield key, key
            continue
        work = resolve_work_by_doi(key, mailto)
        if work is None:
            print(f"WARNING: could not resolve seed {key!r} to an OpenAlex id; skipping.")
            continue
        yield key, work.openalex_id


def iter_snowball_candidates(
    manifest: dict, mailto: str, batch_size: int, counts: dict, seed_map: dict,
    seed_dois: list[str] | None = None,
):
    for seed_key, openalex_id in iter_seed_openalex_ids(manifest, mailto, seed_dois):
        citing = iter_citing_works(openalex_id, mailto, batch_size)
        for work in skip_already_seen(citing, manifest, counts):
            seed_map.setdefault(manifest_key(work), seed_key)
            yield work


def propose(args) -> dict:
    manifest_file = manifest_path(args.articles_dir)
    manifest = load_manifest(manifest_file)
    counts = {"examined": 0, "accepted": 0, "already_seen": 0, "proposed": 0}
    seed_map: dict[str, str] = {}

    model = load_relevance_model()
    candidates = iter_snowball_candidates(
        manifest, args.mailto, args.batch_size, counts, seed_map, args.seed_doi or None,
    )
    scored, examined = select_relevant_works(
        candidates, model, args.relevance_prompt, args.relevance_threshold,
        args.max_results, args.max_examined,
    )
    counts["examined"] = examined
    counts["accepted"] = len(scored)

    for scored_work in scored:
        work = scored_work.work
        key = manifest_key(work)
        folder = route_to_folder(args.articles_dir, work)
        record_outcome(manifest, key, "proposed", folder=folder.name, metadata={
            "title": work.title,
            "authors": work.authors,
            "year": work.year,
            "doi_url": doi_url(work),
            "relevance_score": scored_work.score,
            "scored_from": scored_work.scored_from,
            "cites_seed": seed_map.get(key),
        })
        counts["proposed"] += 1

    save_manifest(manifest_file, manifest)
    write_snowball_candidates_worklist(manifest, args.articles_dir)
    return counts


def confirm(args) -> dict:
    manifest_file = manifest_path(args.articles_dir)
    manifest = load_manifest(manifest_file)
    checked_links = _read_checked_links(Path(args.articles_dir) / "snowball_candidates.md")

    counts = {"confirmed": 0, "fetched": 0, "needs_manual": 0}
    check_references = bool(getattr(args, "check_references", False))
    client = make_client() if check_references else None
    held: list[tuple[str, str]] = []
    if check_references:
        counts.update({"reference_held": 0, "reference_defect": 0})
    for key, entry in list(manifest.items()):
        if entry.get("status") != "proposed":
            continue
        link = entry.get("doi_url") or (key if key.startswith("http") else f"https://doi.org/{key}")
        if link not in checked_links:
            continue
        counts["confirmed"] += 1

        work = resolve_work_by_doi(key, args.mailto) if not key.startswith("http") else None
        if work is None:
            print(f"WARNING: could not re-resolve {key!r}; leaving as proposed.")
            counts["confirmed"] -= 1
            continue

        reference_note = None
        if check_references:
            citation = build_citation(work)
            decision = decide(citation, key, client)
            if not decision.fetch:
                # Stays "proposed" (no manifest change), so the next confirm checks it again.
                counts["reference_defect" if decision.outcome == "reference_defect" else "reference_held"] += 1
                held.append((citation, key))
                continue
            reference_note = decision.caveat or None

        result = resolve_full_text(work, args.mailto, args.core_api_key)
        # Reuse the folder/title/authors/year already recorded at propose
        # time rather than re-deriving from `work` here -- confirmed real
        # 2026-09-02 that re-resolving by DOI can hand back a work with
        # different (or empty) concepts than what propose() saw, silently
        # rerouting the PDF and rewriting metadata the user already
        # reviewed in the worklist.
        folder_name = entry.get("folder") or route_to_folder(args.articles_dir, work).name
        folder = Path(args.articles_dir) / folder_name
        folder.mkdir(parents=True, exist_ok=True)
        if result.status == "fetched":
            pdf_path = folder / pdf_filename(work)
            write_bytes_atomic(pdf_path, result.content)
            write_sidecar(pdf_path, work, entry.get("relevance_score"), result.tier, reference_note=reference_note)
            record_outcome(manifest, key, "fetched", folder=folder.name,
                           metadata={"reference_check_note": reference_note} if reference_note else None)
            counts["fetched"] += 1
        else:
            record_outcome(manifest, key, "needs_manual", folder=folder.name, metadata={
                "title": entry.get("title", work.title),
                "authors": entry.get("authors", work.authors),
                "year": entry.get("year", work.year),
                "doi_url": entry.get("doi_url") or doi_url(work),
                **({"reference_check_note": reference_note} if reference_note else {}),
            })
            counts["needs_manual"] += 1

    save_manifest(manifest_file, manifest)
    write_snowball_candidates_worklist(manifest, args.articles_dir)
    write_needs_manual_worklist(manifest, args.articles_dir)
    if check_references:
        write_reference_check_file(args.articles_dir, held)
    return counts


def confirm_summary(counts: dict, articles_dir) -> str:
    """The lines `confirm` prints. With --check-references it also says how many were held or defective, and where
    the held list is, as `discover` does."""
    lines = ["", f"Confirmed: {counts['confirmed']}", f"Fetched: {counts['fetched']}",
             f"Needs manual download: {counts['needs_manual']}"]
    if "reference_held" in counts:
        lines.append(f"Reference check: {counts['reference_defect']} defective and {counts['reference_held']} held "
                     "(not fetched).")
        if counts["reference_defect"] or counts["reference_held"]:
            lines.append(f"Held DOIs: {Path(articles_dir) / '.discovery' / 'reference_check.md'}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Citation-based snowball sampling: propose candidates from the corpus's own "
                     "citation network, then confirm which to fetch.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    default_articles_dir = Path(__file__).resolve().parent.parent.parent.parent / "research" / "journal-articles"

    propose_parser = subparsers.add_parser(
        "propose", help="Find and score citing-paper candidates, write a checkbox worklist.",
    )
    propose_parser.add_argument(
        "--relevance-prompt", required=True,
        help="Free-text description of what you're actually looking for -- scored against each "
             "candidate's abstract, same as discover.py's own flag.",
    )
    propose_parser.add_argument("--relevance-threshold", type=float, default=_DEFAULT_RELEVANCE_THRESHOLD)
    propose_parser.add_argument("--batch-size", type=int, default=_DEFAULT_BATCH_SIZE)
    propose_parser.add_argument("--max-results", type=int, default=_DEFAULT_MAX_RESULTS)
    propose_parser.add_argument("--max-examined", type=int, default=_DEFAULT_MAX_EXAMINED)
    propose_parser.add_argument(
        "--seed-doi", action="append", default=[],
        help="Scope seeding to these DOIs instead of every fetched/downloaded paper in the corpus (repeatable).",
    )
    propose_parser.add_argument("--articles-dir", default=str(default_articles_dir))

    confirm_parser = subparsers.add_parser(
        "confirm", help="Fetch full text for whatever's checked in snowball_candidates.md.",
    )
    confirm_parser.add_argument("--articles-dir", default=str(default_articles_dir))
    confirm_parser.add_argument("--check-references", action="store_true",
                                help="Before downloading, check each ticked candidate's DOI against the registry that "
                                     "issued it; a mismatch is held (left proposed) and listed in "
                                     ".discovery/reference_check.md.")

    args = parser.parse_args()

    load_dotenv_override()
    args.mailto = os.environ.get("OPENALEX_CONTACT_EMAIL")
    if not args.mailto:
        print("ERROR: OPENALEX_CONTACT_EMAIL must be set in .env (required by OpenAlex).")
        sys.exit(1)
    args.core_api_key = os.environ.get("CORE_API_KEY")

    if args.command == "propose":
        counts = propose(args)
        print(f"\nExamined: {counts['examined']}")
        print(f"Already seen (skipped): {counts['already_seen']}")
        print(f"Accepted (passed relevance threshold): {counts['accepted']}")
        print(f"Proposed: {counts['proposed']}")
        if counts["proposed"]:
            print(f"Review: {Path(args.articles_dir) / 'snowball_candidates.md'}")
    else:
        print(confirm_summary(confirm(args), args.articles_dir))


if __name__ == "__main__":
    main()
