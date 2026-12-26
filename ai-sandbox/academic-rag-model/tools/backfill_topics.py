"""
backfill_topics.py
One-time pass per spec Section B.3: existing sidecars only ever stored
flat Concept display-names (Topics weren't fetched historically). Looks
up each manifest entry against the live OpenAlex API -- by DOI, or by
GET /works/{id} directly for an entry keyed by OpenAlex ID instead of a
DOI -- and writes the resulting `topics` list into that paper's
existing sidecar, touching nothing else -- not its folder, not its PDF.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from core.env.gemini_utils import load_dotenv_override
from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.discovery import resolve_work_by_doi, resolve_work_by_openalex_id
from discovery.discover_journal_articles.manifest import is_doi_key, is_openalex_key, load_manifest, manifest_path
from discovery.discover_journal_articles.topic_routing import paper_stem


def backfill_topics(manifest: dict, articles_dir, mailto: str) -> dict:
    articles_dir = Path(articles_dir)
    counts = {"updated": 0, "skipped_no_folder": 0, "skipped_not_found": 0}

    for key, entry in manifest.items():
        folder = entry.get("folder")
        if not folder:
            counts["skipped_no_folder"] += 1
            continue
        sidecar = articles_dir / folder / f"{paper_stem(key, entry)}.meta.json"
        if not sidecar.exists():
            counts["skipped_no_folder"] += 1
            continue
        if is_doi_key(key):
            work = resolve_work_by_doi(key, mailto)
        else:  # any other key is nothing to look it up by
            work = resolve_work_by_openalex_id(key, mailto) if is_openalex_key(key) else None
        if work is None:
            counts["skipped_not_found"] += 1
            continue

        sidecar_data = json.loads(sidecar.read_text(encoding="utf-8"))
        sidecar_data["topics"] = [
            {"id": t.id, "display_name": t.display_name, "score": t.score} for t in work.topics
        ]
        write_json_atomic(sidecar, sidecar_data)
        counts["updated"] += 1

    return counts


def _default_articles_dir() -> Path:
    # tools/backfill_topics.py sits at the same depth as tools/audit_metadata.py
    # and tools/reconcile_needs_manual.py -- three parents up from this file
    # reaches <ai-sandbox>/, matching their own default.
    return Path(__file__).resolve().parent.parent.parent / "research" / "journal-articles"


def main():
    parser = argparse.ArgumentParser(description="Backfill OpenAlex Topics data into existing journal-article sidecars.")
    parser.add_argument("--articles-dir", default=str(_default_articles_dir()))
    args = parser.parse_args()

    load_dotenv_override()
    mailto = os.environ.get("OPENALEX_CONTACT_EMAIL")
    if not mailto:
        print("ERROR: OPENALEX_CONTACT_EMAIL must be set in .env.")
        raise SystemExit(1)

    manifest = load_manifest(manifest_path(args.articles_dir))
    counts = backfill_topics(manifest, args.articles_dir, mailto)
    print(f"Updated: {counts['updated']}")
    print(f"Skipped (no folder/sidecar): {counts['skipped_no_folder']}")
    print(f"Skipped (not found in OpenAlex): {counts['skipped_not_found']}")


if __name__ == "__main__":
    main()
