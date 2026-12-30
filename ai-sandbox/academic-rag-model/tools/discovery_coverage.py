"""
discovery_coverage.py
Which studies of a known list (a 3ie evidence gap map export) does each discovery source hold? Every study is
looked up directly: by DOI in batches, or by title where the list gives none. This is the upper bound of what a
topic search of that source could return. The list is only read.

    python -m tools.discovery_coverage <export.csv> --out <folder> --sha256-prefix <hex> --max-requests <n>

Answers are kept in <folder>/state.json, so a second run asks only about what is still unanswered; a request
that failed is never counted as "not there". No contact address is sent.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from discovery.discover_journal_articles import http_utils
from discovery.discover_journal_articles.http_utils import FetchError, fetch_with_retries
from discovery.discover_journal_articles.manifest import fold_title, titles_agree
from discovery.discover_journal_articles.sources.registry_common import plain_text

_BATCH = 50
_PAUSE_SECONDS = {"openalex": 0.2, "crossref": 1.0, "datacite": 0.7, "worldbank": 1.0}
_MAX_CONSECUTIVE_FAILURES = 5
_DOI_RE = re.compile(r"10\.\d{4,9}/\S+")
_FOUND = ("doi", "title+author")


@dataclass
class Study:
    title: str
    doi: str | None
    surname: str
    kind: str


def load_studies(path: Path) -> list[Study]:
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as handle:
        rows = list(csv.DictReader(handle))
    studies = []
    for row in rows:
        match = _DOI_RE.search(row.get("DOI") or "")
        studies.append(Study(
            title=" ".join((row.get("Title") or "").split()),
            doi=match.group(0).rstrip(".,;").lower() if match else None,
            surname=(row.get("Author_Names") or "").split(";")[0].split(",")[0].strip(),
            kind=(row.get("Publication_Of_Type") or "").strip() or "(blank)",
        ))
    return studies


def best_match(study: Study, records) -> str | None:
    """"title+author", "title" or None over (title, authors) pairs. An empty title matches nothing."""
    best = None
    surname = fold_title(study.surname)
    for title, authors in records:
        if not fold_title(title) or not titles_agree(study.title, title):
            continue
        if surname and any(surname in fold_title(author) for author in authors):
            return "title+author"
        best = "title"
    return best


def _record(doi, title, authors) -> dict:
    doi = (doi or "").lower().removeprefix("https://doi.org/")
    return {"doi": doi, "title": plain_text(title), "authors": [plain_text(a) for a in authors if a]}


def _openalex(payload) -> list[dict]:
    return [_record(w.get("doi"), w.get("title"),
                    [(a.get("author") or {}).get("display_name") for a in w.get("authorships") or []])
            for w in payload.get("results") or []]


def _crossref(payload) -> list[dict]:
    return [_record(item.get("DOI"), (item.get("title") or [""])[0],
                    [" ".join(p for p in (a.get("given"), a.get("family")) if p) or a.get("name")
                     for a in item.get("author") or []])
            for item in (payload.get("message") or {}).get("items") or []]


def _datacite(payload) -> list[dict]:
    records = []
    for data in payload.get("data") or []:
        attributes = data.get("attributes") or {}
        titles = [t.get("title") for t in attributes.get("titles") or [] if t.get("title")]
        records.append(_record(attributes.get("doi"), titles[0] if titles else "",
                               [c.get("name") or c.get("familyName") for c in attributes.get("creators") or []]))
    return records


def _worldbank(payload) -> list[dict]:
    records = []
    for key, document in (payload.get("documents") or {}).items():
        if key == "facets":
            continue
        dois = (document.get("dois") or "").replace(",", " ").split()
        records.append(_record(dois[0] if dois else "", document.get("display_title"),
                               [a.get("author") for a in (document.get("authors") or {}).values()]))
    return records


PARSERS = {"openalex": _openalex, "crossref": _crossref, "datacite": _datacite, "worldbank": _worldbank}


def _words(text: str) -> str:
    """The title without punctuation that a query syntax could read as an operator."""
    return " ".join(re.findall(r"\w+", text))


def _doi_request(source: str, dois: list[str]) -> tuple[str, dict]:
    if source == "openalex":
        return "https://api.openalex.org/works", {
            "filter": "doi:" + "|".join(dois), "per-page": 2 * _BATCH, "select": "doi,title"}
    if source == "crossref":
        return "https://api.crossref.org/works", {
            "filter": ",".join(f"doi:{d}" for d in dois), "rows": 2 * _BATCH, "select": "DOI"}
    quoted = " OR ".join('"' + d.replace("\\", "\\\\").replace('"', '\\"') + '"' for d in dois)
    return "https://api.datacite.org/dois", {"query": f"doi:({quoted})", "page[size]": 2 * _BATCH}


def _title_request(source: str, title: str) -> tuple[str, dict]:
    words = _words(title).lower()  # lower case: "OR" and "NOT" are not operators then
    if source == "openalex":
        return "https://api.openalex.org/works", {
            "filter": f"title.search:{words}", "per-page": 5, "select": "doi,title,authorships"}
    if source == "crossref":
        return "https://api.crossref.org/works", {"query.bibliographic": words, "rows": 5}
    if source == "datacite":
        return "https://api.datacite.org/dois", {
            "query": "titles.title:(" + " AND ".join(words.split()) + ")", "page[size]": 5}
    return "https://search.worldbank.org/api/v3/wds", {"format": "json", "qterm": words, "rows": 5}


def _eligible(source: str, study: Study) -> bool:
    """The World Bank search has no DOI lookup: it is asked about rows without a DOI and its own DOIs."""
    return source != "worldbank" or not study.doi or study.doi.startswith("10.1596/")


class CapReached(Exception):
    pass


class RequestCap:
    """Wraps requests.request, so that every HTTP attempt counts, retries included."""

    def __init__(self, limit: int, request):
        self.limit, self.request, self.used = limit, request, 0

    def __call__(self, *args, **kwargs):
        if self.used >= self.limit:
            raise CapReached(f"the cap of {self.limit} requests is used up")
        self.used += 1
        return self.request(*args, **kwargs)


def run_source(source: str, studies: list[Study], state: dict, max_titles: int | None = None,
               save=lambda: None) -> None:
    """Fills state["<source>:<row>"] with "doi", "title+author", "title" or None for each unanswered study."""
    todo = [(i, s) for i, s in enumerate(studies) if _eligible(source, s) and f"{source}:{i}" not in state]
    # A comma or a bar separates values in the OpenAlex and Crossref filters.
    by_doi = [(i, s) for i, s in todo if s.doi and source != "worldbank" and not set(",|") & set(s.doi)]
    by_title = [(i, s) for i, s in todo if (not s.doi or source == "worldbank") and _words(s.title)]
    batches = [("doi", by_doi[n:n + _BATCH]) for n in range(0, len(by_doi), _BATCH)]
    batches += [("title", [item]) for item in by_title[:max_titles]]
    failures = 0
    for mode, items in batches:
        if mode == "doi":
            url, params = _doi_request(source, sorted({s.doi for _, s in items if s.doi}))
        else:
            url, params = _title_request(source, items[0][1].title)
        time.sleep(_PAUSE_SECONDS[source])
        try:
            records = PARSERS[source](fetch_with_retries("GET", url, params=params).json())
        except (FetchError, ValueError) as err:
            failures += 1
            print(f"{source}: {mode} request for row {items[0][0]} failed: {type(err).__name__} "
                  f"{getattr(err, 'status_code', '')}")
            if failures >= _MAX_CONSECUTIVE_FAILURES:
                print(f"{source}: stopped after {failures} failures in a row")
                return
            continue
        failures = 0
        found = {r["doi"] for r in records}
        for i, study in items:
            if mode == "doi":
                state[f"{source}:{i}"] = "doi" if study.doi in found else None
            elif study.doi and study.doi in found:
                state[f"{source}:{i}"] = "doi"
            else:
                state[f"{source}:{i}"] = best_match(study, [(r["title"], r["authors"]) for r in records])
        save()


def summarise(studies: list[Study], state: dict) -> dict:
    sources = [s for s in PARSERS if any(f"{s}:{i}" in state for i in range(len(studies)))]
    found = {s: {i for i in range(len(studies)) if state.get(f"{s}:{i}") in _FOUND} for s in sources}
    union = set().union(*found.values()) if found else set()
    return {
        "studies": len(studies),
        "union_found": len(union),
        "sources": {s: {
            "asked": sum(f"{s}:{i}" in state for i in range(len(studies))),
            "found": len(found[s]),
            "title_only": sum(state.get(f"{s}:{i}") == "title" for i in range(len(studies))),
            "only_here": len(found[s] - set().union(*(found[o] for o in sources if o != s))),
        } for s in sources},
        "overlap": {f"{a}+{b}": len(found[a] & found[b]) for a, b in combinations(sources, 2)},
        "by_type": {kind: {
            "studies": total,
            "any": sum(studies[i].kind == kind for i in union),
            **{s: sum(studies[i].kind == kind for i in found[s]) for s in sources},
        } for kind, total in Counter(s.kind for s in studies).most_common()},
        "by_doi": {label: {
            "studies": sum(bool(s.doi) == has for s in studies),
            "any": sum(bool(studies[i].doi) == has for i in union),
            **{s: sum(bool(studies[i].doi) == has for i in found[s]) for s in sources},
        } for label, has in (("with_doi", True), ("without_doi", False))},
    }


def _write_detail(path: Path, studies: list[Study], state: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["row", "title", "type", "doi", *PARSERS])
        for i, study in enumerate(studies):
            answers = [(state[f"{s}:{i}"] or "no") if f"{s}:{i}" in state else "not asked" for s in PARSERS]
            writer.writerow([i, study.title, study.kind, study.doi or "", *answers])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("export", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-prefix", required=True, help="refuse any other file")
    parser.add_argument("--max-requests", type=int, required=True, help="HTTP attempts in this run")
    parser.add_argument("--source", action="append", choices=list(PARSERS), help="default: all")
    parser.add_argument("--max-titles", type=int, help="title lookups per source in this run")
    args = parser.parse_args(argv)

    if not hashlib.sha256(args.export.read_bytes()).hexdigest().startswith(args.sha256_prefix.lower()):
        parser.error("the file does not have that SHA-256")
    studies = load_studies(args.export)
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    def save() -> None:
        state_path.write_text(json.dumps(state), encoding="utf-8")

    cap = RequestCap(args.max_requests, http_utils.requests.request)
    http_utils.requests.request = cap
    try:
        for source in args.source or list(PARSERS):
            run_source(source, studies, state, args.max_titles, save)
            print(f"{source}: done, {cap.used} requests used in this run", flush=True)
    except CapReached as err:
        print(f"stopped: {err}")
    finally:
        http_utils.requests.request = cap.request
        save()

    summary = summarise(studies, state)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_detail(args.out / "detail.csv", studies, state)
    print(json.dumps(summary["sources"]), f"union {summary['union_found']}/{summary['studies']}")
    print(f"{cap.used} requests used in this run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
