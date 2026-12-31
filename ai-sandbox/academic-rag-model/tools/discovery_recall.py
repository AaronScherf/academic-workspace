"""
discovery_recall.py
How many studies of a known list does a topic search of each discovery source return? Each query is run alone
against each source, through the pipeline's own adapters, and the top results are matched against the list.

    python -m tools.discovery_recall <export.csv> --queries <note.md> --out <folder> --sha256-prefix <hex>
        --max-requests <n>

A query counts only when it ran to the end; a second run repeats the unfinished ones. No contact address is sent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from itertools import islice
from pathlib import Path

from discovery.discover_journal_articles import http_utils, relevance
from discovery.discover_journal_articles.discover import _DEFAULT_RELEVANCE_THRESHOLD
from discovery.discover_journal_articles.http_utils import FetchError
from discovery.discover_journal_articles.manifest import fold_title, titles_agree
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources.crossref import CrossrefAdapter
from discovery.discover_journal_articles.sources.datacite import DataCiteAdapter
from discovery.discover_journal_articles.sources.openalex import OpenAlexAdapter
from discovery.discover_journal_articles.sources.worldbank import WorldBankAdapter
from tools.discovery_coverage import CapReached, RequestCap, Study, load_studies

ADAPTERS = {"openalex": OpenAlexAdapter, "crossref": CrossrefAdapter, "datacite": DataCiteAdapter,
            "worldbank": WorldBankAdapter}
PAGE_SIZE = {"openalex": 200, "crossref": 200, "datacite": 200, "worldbank": 100}
DEPTH = 1000
DEPTHS = (50, 200, 1000)
_PROMPT = ("Impact evaluations and systematic reviews of agriculture, food system and rural market interventions "
           "in low- and middle-income countries")
_QUERY_ROW_RE = re.compile(r"^\|\s*(\d+\.\d+)\s*\|[^|]*\|\s*([^|]+?)\s*\|\s*$", re.MULTILINE)
_MAX_CONSECUTIVE_FAILURES = 3


def read_queries(path: Path) -> list[tuple[str, str]]:
    """(id, query) from the rows "| 1.1 | category | query |" of the query note."""
    return _QUERY_ROW_RE.findall(Path(path).read_text(encoding="utf-8"))


class StudyIndex:
    """Finds the studies a search result is: the same DOI, or an agreeing title and the first author's surname."""

    def __init__(self, studies: list[Study]):
        self.studies = studies
        self.by_doi: dict[str, list[int]] = {}
        self.by_surname: dict[str, list[int]] = {}
        for row, study in enumerate(studies):
            if study.doi:
                self.by_doi.setdefault(study.doi, []).append(row)
            if fold_title(study.surname):
                self.by_surname.setdefault(fold_title(study.surname), []).append(row)

    def find(self, candidate) -> list[int]:
        rows = set(self.by_doi.get((candidate.doi or "").lower(), []))
        if fold_title(candidate.title):
            keys = set()
            for author in candidate.authors:
                words = [fold_title(w) for w in author.split()]
                keys.update(words)
                keys.update("".join(words[n:]) for n in range(len(words)))  # surnames of several words
            rows.update(row for key in keys for row in self.by_surname.get(key, [])
                        if titles_agree(self.studies[row].title, candidate.title))
        return sorted(rows)


def run_query(adapter, text: str, index: StudyIndex, depth: int, score) -> dict:
    """{"examined": n, "matches": {row: [rank of first appearance, relevance score]}}"""
    examined, matches = 0, {}
    results = adapter.search(Query(topics=[text]), PAGE_SIZE[adapter.name])
    for rank, candidate in enumerate(islice(results, depth), start=1):
        examined = rank
        for row in index.find(candidate):
            if str(row) not in matches:
                matches[str(row)] = [rank, score(candidate)]
    return {"examined": examined, "matches": matches}


def run(adapters, queries, index: StudyIndex, depth: int, score, state: dict, save=lambda: None) -> None:
    for adapter in adapters:
        failures = 0
        for query_id, text in queries:
            key = f"{adapter.name}:{query_id}"
            if key in state:
                continue
            try:
                state[key] = run_query(adapter, text, index, depth, score)
            except (FetchError, ValueError) as err:
                failures += 1
                print(f"{key}: failed: {type(err).__name__} {getattr(err, 'status_code', '')}", flush=True)
                if failures >= _MAX_CONSECUTIVE_FAILURES:
                    print(f"{adapter.name}: stopped after {failures} failures in a row")
                    break
                continue
            failures = 0
            save()
            print(f"{key}: {state[key]['examined']} results, {len(state[key]['matches'])} of the list", flush=True)


def _figures(results: list[dict], threshold: float) -> dict:
    """Studies found within each depth by any of `results`, and how many of them the threshold would drop. A study
    scores its best result; one with nothing to score is not counted as below."""
    found, below = {}, {}
    for depth in DEPTHS:
        scores: dict[str, list] = {}
        for result in results:
            for row, (rank, score) in result["matches"].items():
                if rank <= depth:
                    scores.setdefault(row, []).append(score)
        found[str(depth)] = len(scores)
        below[str(depth)] = sum(all(s is not None and s < threshold for s in values) for values in scores.values())
    return {"found": found, "below_threshold": below}


def summarise(studies: list[Study], state: dict, threshold: float = _DEFAULT_RELEVANCE_THRESHOLD) -> dict:
    by_source: dict[str, list[dict]] = {}
    for key, result in state.items():
        by_source.setdefault(key.split(":")[0], []).append(result)
    return {
        "studies": len(studies),
        "threshold": threshold,
        "sources": {source: {"queries": len(results), "results": sum(r["examined"] for r in results),
                             **_figures(results, threshold)} for source, results in by_source.items()},
        "any": _figures(list(state.values()), threshold),
        "queries": {key: {"results": r["examined"], **_figures([r], threshold)["found"]}
                    for key, r in state.items()},
    }


class Counted:
    """Wraps requests.request and counts the status codes and errors, so that retries have a recorded cause."""

    def __init__(self, request):
        self.request, self.statuses = request, Counter()

    def __call__(self, *args, **kwargs):
        try:
            response = self.request(*args, **kwargs)
        except Exception as err:
            self.statuses[type(err).__name__] += 1
            raise
        self.statuses[str(response.status_code)] += 1
        return response


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("export", type=Path)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sha256-prefix", required=True, help="refuse any other file")
    parser.add_argument("--max-requests", type=int, required=True, help="HTTP attempts in this run")
    parser.add_argument("--source", action="append", choices=list(ADAPTERS), help="default: all")
    args = parser.parse_args(argv)

    if not hashlib.sha256(args.export.read_bytes()).hexdigest().startswith(args.sha256_prefix.lower()):
        parser.error("the file does not have that SHA-256")
    queries = read_queries(args.queries)
    if not queries:
        parser.error("no queries in that note")
    studies = load_studies(args.export)
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    def save() -> None:
        state_path.write_text(json.dumps(state), encoding="utf-8")

    model = relevance.load_relevance_model()  # local; fails here, before any request, if it is not installed
    prompt = relevance.embed_text(model, _PROMPT)

    def score(candidate):
        value = relevance.score_work(model, prompt, candidate)[0]
        return None if value is None else round(value, 4)

    real = http_utils.requests.request
    counted = Counted(real)
    cap = RequestCap(args.max_requests, counted)
    http_utils.requests.request = cap
    try:
        adapters = [ADAPTERS[name](None) for name in args.source or list(ADAPTERS)]
        run(adapters, queries, StudyIndex(studies), DEPTH, score, state, save)
    except CapReached as err:
        print(f"stopped: {err}")
    finally:
        http_utils.requests.request = real
        save()

    summary = summarise(studies, state)
    summary["last_run"] = {"requests": cap.used, "answers": dict(counted.statuses)}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({s: v["found"] for s, v in summary["sources"].items()}), "any", summary["any"]["found"])
    print(f"{cap.used} requests used in this run; answers {dict(counted.statuses)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
