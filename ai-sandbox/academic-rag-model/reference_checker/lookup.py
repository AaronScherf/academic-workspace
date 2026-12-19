"""
Batch lookup for agents: check a list of articles against the registries before using them.

    python -m reference_checker.lookup items.json [--format json|markdown]

Each item is an object with `title`, `authors` (list), `year`, and optionally `venue`, `doi`, `url`,
`where_found` and `snippet`. The title is an explicit field, so nothing is guessed from prose. Nothing is ever
dropped: every item comes back with a status. Identity only (author, year and title against a registry
record); whether a paper supports a claim is not checked.

This module is deliberately separate from the review ledger and the push gate: it imports only the checker's
own functions, writes no review items or defects, and keeps its own run log, so it can be assessed apart from
the gate.

Data sent to the registries: the DOI, or the title and author surnames (what the checker already sends).
`where_found` and `snippet` never leave the machine.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from reference_checker.checker import (DEFAULT_CACHE, SCOPE_NOTE, RegistryClient, check, citation_text,
                                       search_cited_title_hits, strict_tier, surname_of)

VERIFIED, VERIFIED_NO_DOI, DEFECT, FLAGGED, GRAY_CANDIDATE = (
    "VERIFIED", "VERIFIED_NO_DOI", "DEFECT", "FLAGGED", "GRAY_CANDIDATE")
CLEAN = {VERIFIED, VERIFIED_NO_DOI}
_DEFECT_TIERS = {"NOT_FOUND", "WRONG_WORK", "TITLE_WRONG"}
_YEAR_TOLERANCE = 1


@dataclass(frozen=True)
class LookupResult:
    index: int
    status: str
    reason: str
    doi: str | None
    registry_title: str


def _year(value) -> int | None:
    try:
        return int(str(value).strip()[:4])
    except (TypeError, ValueError):
        return None


def _lookup_one(index: int, entry: dict, client) -> LookupResult:
    title = str(entry.get("title") or "").strip()
    if not title:
        return LookupResult(index, FLAGGED, "no title: name the work", entry.get("doi"), "")
    names = [str(name) for name in entry.get("authors") or []]
    year = _year(entry.get("year"))
    citation = citation_text(names, year, title)
    doi = str(entry.get("doi") or "").strip() or None
    if doi:
        row = check({"citation": citation, "identifier": doi, "kind": "doi"}, client)
        tier, reason = strict_tier([row])
        registered = ((row.get("registry_answer") or {}).get("record") or {}).get("title") or ""
        if tier in ("CONFIRMED", "DESCRIBED"):
            return LookupResult(index, VERIFIED, reason, doi, registered)
        status = DEFECT if tier in _DEFECT_TIERS else FLAGGED
        return LookupResult(index, status, f"{tier}: {reason}", doi, registered)

    hits, complete = search_cited_title_hits(citation, client, title=title, with_authors=True)
    if hits:
        cited = {surname_of(name).casefold() for name in names if surname_of(name)}
        same_authors = [hit for hit in hits
                        if not cited or cited & {surname.casefold() for surname in hit.get("authors") or []}]
        if not same_authors:
            return LookupResult(index, FLAGGED, "a record with this title exists, but its authors differ from "
                                "the cited authors", None, hits[0]["title"])
        in_year = [hit for hit in same_authors
                   if not year or not _year(hit.get("year")) or abs(year - _year(hit["year"])) <= _YEAR_TOLERANCE]
        if not in_year:
            dates = sorted({str(_year(hit.get("year"))) for hit in same_authors})
            return LookupResult(index, FLAGGED, f"records with this title are dated {', '.join(dates)}, not {year}",
                                None, same_authors[0]["title"])
        # prefer a record that has a DOI and the cited year, then any with a DOI, then the best score
        hit = min(in_year, key=lambda h: (not h.get("doi"), not (year and _year(h.get("year")) == year)))
        if hit.get("doi"):
            return LookupResult(index, VERIFIED, f"no DOI given; found in {hit['source']} by title and authors",
                                hit["doi"], hit["title"])
        return LookupResult(index, VERIFIED_NO_DOI, f"registry record without a DOI found in {hit['source']}", None,
                            hit["title"])
    if not complete:
        return LookupResult(index, FLAGGED, "registry search unavailable: could not rule the title out", None, "")
    if entry.get("url") and entry.get("where_found"):
        return LookupResult(index, GRAY_CANDIDATE, "not in Crossref or OpenAlex; retrieved from "
                            f"{entry['where_found']}: record via add_sources (no-DOI route), not verified", None, "")
    return LookupResult(index, FLAGGED, "not found in Crossref or OpenAlex, and no retrieval evidence given", None, "")


def lookup_items(items: list[dict], client) -> list[LookupResult]:
    """One result per item, in order. Never raises on a malformed item: it comes back FLAGGED."""
    results = []
    for index, entry in enumerate(items):
        if not isinstance(entry, dict):
            results.append(LookupResult(index, FLAGGED, "item is not an object", None, ""))
            continue
        results.append(_lookup_one(index, entry, client))
    return results


def _cell(value) -> str:
    return " ".join(str(value or "").replace("|", "/").split())


def render_markdown(items: list[dict], results: list[LookupResult]) -> str:
    lines = ["| # | Title | Status | DOI | Reason |", "|---|---|---|---|---|"]
    for entry, result in zip(items, results):
        title = entry.get("title") if isinstance(entry, dict) else ""
        lines.append(f"| {result.index + 1} | {_cell(title)[:80]} | {result.status} | {result.doi or ''} | "
                     f"{_cell(result.reason)} |")
    counts = _counts(results)
    lines += ["", "Counts: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) if counts else "Counts: none",
              "", SCOPE_NOTE, ""]
    return "\n".join(lines)


def _counts(results: list[LookupResult]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    return counts


def _load_items(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("items")
    if not isinstance(data, list):
        raise ValueError("the JSON must be a list of items, or an object with an `items` list")
    return data


def _log_run(cache: Path, results: list[LookupResult], seconds: float) -> None:
    try:
        cache.mkdir(parents=True, exist_ok=True)
        entry = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "items": len(results),
                 "counts": _counts(results), "seconds": round(seconds, 2)}
        with (cache / "lookup_runs.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry) + "\n")
    except OSError:
        pass  # the run log is for assessment only; never fail a lookup over it


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Check a list of articles against the registries before use.")
    parser.add_argument("input", type=Path, help="JSON list of items (title, authors, year, doi, url, where_found)")
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--offline", action="store_true", help="use cached answers only")
    parser.add_argument("--refresh", action="store_true", help="refresh cached registry answers")
    parser.add_argument("--pace", type=float, default=0.2, help="minimum seconds between requests")
    parser.add_argument("--exit-nonzero-on-findings", action="store_true",
                        help="exit 1 when any item is not VERIFIED or VERIFIED_NO_DOI (default is exit 0)")
    args = parser.parse_args(argv)
    try:
        items = _load_items(args.input)
    except (OSError, ValueError) as error:  # json.JSONDecodeError is a ValueError
        print(f"cannot read {args.input}: {error}", file=sys.stderr)
        return 2
    started = time.monotonic()
    results = lookup_items(items, RegistryClient(args.cache, args.pace, not args.offline, args.refresh))
    _log_run(args.cache, results, time.monotonic() - started)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.format == "json":
        print(json.dumps({"scope": SCOPE_NOTE, "counts": _counts(results),
                          "results": [asdict(result) for result in results]}, indent=2, ensure_ascii=False))
    else:
        print(render_markdown(items, results), end="")
    return 1 if args.exit_nonzero_on_findings and any(r.status not in CLEAN for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
