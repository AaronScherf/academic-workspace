"""
add_sources.py
Route 5: record documents you name that are not (or may not be) journal articles with a DOI: evaluation reports,
World Bank ICRs, GAO reports, policy pages. python -m discovery.discover_journal_articles.add_sources --list items.json

This is a list reader, not a crawler: nothing is searched or downloaded. Each item becomes a `needs_manual` entry
(one a search had recorded as `relevant`, not yet fetched, is moved there with the list's fields),
so it appears on needs_manual_downloads.md labelled "No DOI", with its kind, issuer and document number, and the
owner saves the file into the listed folder by hand (as DECfinder and similar sites require). Entries use the same
manifest as every other route; the key is the item's DOI when it has one, else the canonical URL
(manifest.canonical_url). A document already known by its key, an alias, or its (issuer, document number) pair is not
duplicated: a new URL for it is added to `aliases`.

items.json is a list of objects: {"title", "url", "kind", "issuer", "issuer_doc_id", "doi", "authors", "year",
"folder", "access_note"}. Only `title` and `url` are required. `kind` is one of KINDS (default `report`).

A `dataset` is recorded the same way (no DOI; issuer, any document number and the source URL) and listed for manual
download. Its file stays exactly as downloaded: tick the row, then `python -m discovery.discover_journal_articles.
datasets register <url> <file>` records where it lives, and datasets.md lists what was downloaded, from where, and
where. See datasets.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.indexer.index_card import PUBLICATION_KINDS
from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.identity import record_relevant, transition
from discovery.discover_journal_articles.manifest import (
    add_alias,
    canonical_url,
    entry_identifiers,
    find_by_ids,
    is_doi_key,
    load_manifest,
    load_project_folders,
    manifest_path,
    project_folders_path,
    save_manifest,
)
from discovery.discover_journal_articles.projects import check_slug
from discovery.discover_journal_articles.topic_routing import sanitize_topic_name
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist

KINDS = PUBLICATION_KINDS


def rejection_reason(title: str, url: str, kind: str) -> str:
    """Why an item cannot be recorded, or "" when it can."""
    if not title:
        return "missing title"
    if not url:
        return "missing url"
    if kind not in KINDS:
        return f"unknown kind {kind!r}; use one of {', '.join(KINDS)}"
    return ""


def _retitled(manifest: dict, url: str, item: dict, doi: str | None, handled: set[str]) -> str | None:
    """The one entry an earlier run recorded at `url` that `item` may be under a new title, or None. Titles that
    disagree normally mean two documents on one page; the exception is a list rerun after a document number was
    added or removed, so exactly one side has a number. `handled` holds the keys this run's items already have."""
    if not url:
        return None
    numbered = bool(item.get("issuer") and item.get("issuer_doc_id"))
    found = []
    for key, entry in manifest.items():
        known = entry_identifiers(key, entry)
        if (key not in handled and url in known and not (doi and any(map(is_doi_key, known)))
                and bool(entry.get("issuer") and entry.get("issuer_doc_id")) != numbered):
            found.append(key)
    return found[0] if len(found) == 1 else None


def add_sources(items: list[dict], articles_dir, folder: str | None = None, project: str | None = None) -> list[dict]:
    """Records each item; returns one {"title", "key", "outcome", "reason"} per item (`reason` says why a rejected item was). `folder` is the default for items that
    name none. `project` is a project slug: entries get `projects: [slug]` (pinned; carried to the sidecar and card),
    and their folders are listed in project_folders.json so audits leave them where they are."""
    manifest_file = manifest_path(articles_dir)
    manifest = load_manifest(manifest_file)
    results: list[dict] = []
    project_dirs: set[str] = set()
    handled: set[str] = set()
    for item in items:
        title, url = (item.get("title") or "").strip(), (item.get("url") or "").strip()
        kind = item.get("kind") or "report"
        reason = rejection_reason(title, url, kind)
        if reason:
            results.append({"title": title or "(no title)", "key": None, "outcome": "rejected", "reason": reason})
            continue
        canonical = canonical_url(url)
        doi = item["doi"].strip().lower() if item.get("doi") else None
        key = doi or canonical
        existing = find_by_ids(manifest, [key, canonical], item.get("issuer"), item.get("issuer_doc_id"), title)
        known_title = title
        if existing is None:
            existing = _retitled(manifest, canonical, item, doi, handled)
            if existing is not None:
                known_title = manifest[existing].get("title") or title
                reason = f"same URL as {known_title!r}, taken to be that document retitled"
        if existing is None or manifest[existing].get("status") == "relevant":
            candidate = Candidate(
                title=known_title, authors=item.get("authors") or [], year=item.get("year"), doi=doi,
                urls=[canonical or url], source="manual_list", issuer=item.get("issuer"),
                issuer_doc_id=item.get("issuer_doc_id"), kind=kind,
            )
            existing = record_relevant(manifest, candidate, None, "none", key=key)
        handled.add(existing)
        if canonical:
            add_alias(manifest, existing, canonical)
        old = manifest[existing]
        if old.get("status") != "relevant":  # never downgraded
            results.append({"title": title, "key": existing, "outcome": "already_seen", "reason": reason})
            continue
        # A search may have found it first: what the list leaves out is kept.
        folder_name = sanitize_topic_name(item.get("folder") or folder) if (item.get("folder") or folder) else None
        metadata = {
            "title": title, "authors": item.get("authors") or old.get("authors") or [],
            "year": item.get("year") or old.get("year"), "doi_url": canonical, "url": canonical,
            "kind": item.get("kind") or old.get("kind") or kind,
            **{k: item[k] for k in ("issuer", "issuer_doc_id", "access_note") if item.get(k)},
        }
        if project:
            metadata["projects"] = list(dict.fromkeys([*(old.get("projects") or []), project]))
        folder_name = folder_name or old.get("folder")
        if project and folder_name:
            project_dirs.add(folder_name)
        transition(manifest, existing, "needs_manual", folder=folder_name, metadata=metadata)
        results.append({"title": title, "key": existing, "outcome": "needs_manual", "reason": reason})
    save_manifest(manifest_file, manifest)
    if project_dirs:
        write_json_atomic(project_folders_path(articles_dir), sorted(load_project_folders(articles_dir) | project_dirs))
    write_needs_manual_worklist(manifest, articles_dir)
    return results


def main():
    parser = argparse.ArgumentParser(description="Record named non-journal documents on the needs-manual worklist.")
    parser.add_argument("--list", required=True, help="JSON file: a list of item objects (see the module docstring).")
    parser.add_argument("--folder", help="Default folder for items that name none.")
    parser.add_argument("--project", metavar="SLUG",
                        help="Tag the items with this project (an independent-research/projects folder name) and "
                             "list their folders as project folders: audits and topic proposals leave them alone.")
    default_articles_dir = Path(__file__).resolve().parent.parent.parent.parent / "research" / "journal-articles"
    parser.add_argument("--articles-dir", default=str(default_articles_dir))
    args = parser.parse_args()
    if args.project and check_slug(args.articles_dir, args.project):
        print(check_slug(args.articles_dir, args.project))
    items = json.loads(Path(args.list).read_text(encoding="utf-8"))
    for r in add_sources(items, args.articles_dir, args.folder, args.project):
        print(f"{r['outcome']:14} {r['title']}" + (f"  ({r['reason']})" if r["reason"] else ""))


if __name__ == "__main__":
    main()
