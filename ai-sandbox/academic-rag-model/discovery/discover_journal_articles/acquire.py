"""
acquire.py
Full text for manifest entries whose status is "relevant". Each entry ends as
"fetched" (PDF and sidecar written) or "needs_manual" with why in
`failure_reason`. The manifest is changed in memory; the caller saves it.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import replace
from pathlib import Path

from discovery.discover_journal_articles.access import AccessResult, _is_public_http_url, resolve_full_text
from discovery.discover_journal_articles.atomic_io import write_bytes_atomic
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import doi_url
from discovery.discover_journal_articles.funnel import Funnel, scrub
from discovery.discover_journal_articles.identity import transition
from discovery.discover_journal_articles.manifest import load_project_folders
from discovery.discover_journal_articles.metadata_sidecar import write_sidecar
from discovery.discover_journal_articles.relevance import load_relevance_model, source_of
from discovery.discover_journal_articles.topic_match import load_topic_index, topic_index_path
from discovery.discover_journal_articles.topic_routing import (
    needs_topic_index, paper_stem, pdf_filename, route_with_score,
)


def lazy_topic_matcher(articles_dir):
    """A callable returning (topic index, model), loaded on the first call only; (None, None) when unavailable.
    A caller that runs acquire() more than once shares one, so both load once."""
    loaded: list[tuple] = []

    def matcher() -> tuple:
        if not loaded:
            try:
                loaded.append((load_topic_index(topic_index_path(articles_dir)), load_relevance_model()))
            except Exception as err:
                print(scrub(f"WARNING: the OpenAlex topic index is unavailable ({err})"))
                loaded.append((None, None))
        return loaded[0]

    return matcher


def _file_name(manifest: dict, key: str, candidate: Candidate, folder: str) -> str:
    """pdf_filename, made unique when another fetched entry has that file (two documents listed at one URL)."""
    name = pdf_filename(candidate)
    taken = {f"{paper_stem(k, e)}.pdf" for k, e in manifest.items()
             if k != key and e.get("status") == "fetched" and e.get("folder") == folder}
    if name in taken:
        name = f"{Path(name).stem}-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]}.pdf"
    return name


def acquire(
    articles_dir, manifest: dict, keys: list[str] | None, mailto: str, core_api_key: str | None,
    deadline: float | None = None, funnel: Funnel | None = None, zotero=None, topic_matcher=None,
    carried: set[str] = frozenset(),
) -> dict:
    """Takes every "relevant" entry, or those among `keys`. `deadline` is a time.monotonic() timestamp checked
    before each entry and before each download; an entry not reached, or not tried in full, stays "relevant". `zotero`, when given, is called with
    (candidate, pdf_path, folder_name) after a fetch. `skipped_no_url` counts the needs_manual entries that had
    nothing to try. Every entry taken is marked
    "fetch_pending" until it ends fetched or needs_manual, so one cut off by the time budget or a crash is tried by
    the next search run. `carried` are such leftovers: the funnel counts them apart. `fetched_tiers` names the source of each file in `fetched_paths`, in the same order."""
    counts = {"fetched": 0, "needs_manual": 0, "skipped_no_url": 0, "fetched_paths": [], "fetched_tiers": [],
              "stopped_reason": None}

    targets = [k for k in (list(manifest) if keys is None else keys)
               if (manifest.get(k) or {}).get("status") == "relevant"]
    for k in targets:
        manifest[k]["fetch_pending"] = True

    def count(candidate: Candidate, stage: str) -> None:
        if funnel is not None:
            funnel.count(source_of(candidate) + (" (carried over)" if key in carried else ""), stage)

    project_folders = load_project_folders(articles_dir)
    topic_matcher = topic_matcher or lazy_topic_matcher(articles_dir)

    for key in targets:
        entry = manifest.get(key)
        if not entry or entry.get("status") != "relevant":
            continue
        if deadline is not None and time.monotonic() >= deadline:
            counts["stopped_reason"] = "time_budget_exhausted"
            break

        candidate = Candidate.from_dict(entry["candidate"])
        note = entry.get("reference_check_note")
        metadata = {
            "title": candidate.title,
            "authors": candidate.authors,
            "year": candidate.year,
            "doi_url": entry.get("doi_url") or doi_url(candidate),
            **({"reference_check_note": note} if note else {}),
        }

        # URLs from anywhere but OpenAlex (imported files and lists) may not reach a non-public address.
        untrusted = candidate.source != "openalex"
        url = candidate.oa_url
        if untrusted and url and not _is_public_http_url(url):
            url = None
        # A report with no DOI is often known only by where it was listed.
        if not url and not candidate.doi:
            url = next((u for u in candidate.urls if not untrusted or _is_public_http_url(u)), None)
        target = replace(candidate, oa_url=url)

        if not (target.doi or target.oa_url or target.arxiv_id):
            result = None
            counts["skipped_no_url"] += 1
        else:
            count(candidate, "fetch_attempted")
            try:
                result = resolve_full_text(target, mailto, core_api_key, deadline=deadline)
            except ValueError as err:  # unparseable page or URL data; one such page must not stop the run, or block the queue on every later one
                print(scrub(f"WARNING: could not download {candidate.title!r}: {type(err).__name__}: {err}"))
                result = AccessResult(status="needs_manual")
            if result.cut_off:  # not every URL was tried, so the entry stays "relevant"
                counts["stopped_reason"] = "time_budget_exhausted"
                break

        score = None
        if entry.get("folder"):
            folder = Path(articles_dir) / entry["folder"]
            folder.mkdir(parents=True, exist_ok=True)
        else:
            project = next((s for s in entry.get("projects") or [] if s in project_folders), None)
            index, model = topic_matcher() if not project and needs_topic_index(candidate) else (None, None)
            folder, score = route_with_score(articles_dir, candidate, project, index, model)

        if result is not None and result.status == "fetched":
            pdf_path = folder / _file_name(manifest, key, candidate, folder.name)
            write_bytes_atomic(pdf_path, result.content)
            write_sidecar(pdf_path, candidate, entry.get("relevance_score"), result.tier,
                          projects=entry.get("projects"), reference_note=note, topic_match_score=score)
            transition(manifest, key, "fetched", folder=folder.name, metadata={**metadata, "pdf_name": pdf_path.name})
            counts["fetched"] += 1
            counts["fetched_paths"].append(str(pdf_path))
            counts["fetched_tiers"].append(result.tier)
            count(candidate, "fetched")
            if zotero is not None:
                zotero(candidate, pdf_path, folder.name)
        else:
            reason = "no_file_offered" if result is None else result.reason
            if reason:
                metadata["failure_reason"] = reason
            transition(manifest, key, "needs_manual", folder=folder.name, metadata=metadata)
            counts["needs_manual"] += 1
            count(candidate, "needs_manual")

    return counts
