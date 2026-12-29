"""
topic_match.py
Nearest OpenAlex taxonomy folder for a paper that OpenAlex did not classify.
The taxonomy (level-0 concepts, or the fields or subfields of the topics) is
read once, cached beside the manifest, and compared with the paper by the
local relevance model.

`python -m discovery.discover_journal_articles.topic_match --evaluate` reports
how often this agrees with OpenAlex on the corpus's own OpenAlex papers.
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Topic
from discovery.discover_journal_articles.http_utils import fetch_with_retries
from discovery.discover_journal_articles.manifest import load_manifest, load_project_folders, manifest_path
from discovery.discover_journal_articles.relevance import cosine_similarity, embed_text, load_relevance_model
from discovery.discover_journal_articles.topic_routing import sanitize_topic_name

_OPENALEX_BASE = "https://api.openalex.org"
LEVELS = ("concept", "field", "subfield")  # concept first: it wins a tie, being how folders are named today


@dataclass
class TopicIndex:
    names: list[str]  # folder names; at field and subfield level one row per topic, so names repeat
    texts: list[str]
    level: str
    embeddings: list[list[float]] | None = None  # filled on first use
    topic_folders: dict[str, str] = field(default_factory=dict)  # topic id -> folder, for evaluate_agreement


def topic_index_path(articles_dir) -> Path:
    return Path(articles_dir) / ".discovery" / "openalex_topics.json"


def _fetch_all(part: str, fetcher) -> list[dict]:
    """Every record of /concepts (level 0 only) or /topics, page by page: OpenAlex refuses cursor paging past the
    first page without an API key. RuntimeError when it returned none, or fewer than it says there are: a partial
    list would be cached for good."""
    params = {"per-page": 200, "page": 1}
    if part == "concepts":
        params["filter"] = "level:0"
    mailto = os.environ.get("OPENALEX_CONTACT_EMAIL")
    if mailto:
        params["mailto"] = mailto
    keep = ("id", "display_name", "description", "keywords", "field", "subfield")
    records: dict[str, dict] = {}  # by id, so a record that moves between pages is not counted twice
    while True:
        data = fetcher("GET", f"{_OPENALEX_BASE}/{part}", params=dict(params)).json()
        results = data.get("results") or []
        for r in results:
            records[r.get("id") or r.get("display_name")] = {k: r[k] for k in keep if r.get(k)}
        meta = data.get("meta") or {}
        expected = meta.get("count") or 0
        if not results or (expected and len(records) >= expected):
            break
        params["page"] += 1
    if not records:
        raise RuntimeError(f"OpenAlex returned no {part}")
    if len(records) < expected:
        raise RuntimeError(f"OpenAlex returned {len(records)} of {expected} {part}")
    return list(records.values())


def _build(level: str, records: list[dict]) -> TopicIndex:
    index = TopicIndex(names=[], texts=[], level=level)
    for record in records:
        owner = record if level == "concept" else record.get(level) or {}
        if not owner.get("display_name"):
            continue
        folder = sanitize_topic_name(owner["display_name"])
        parts = [owner["display_name"]]
        if level != "concept":
            parts.append(record.get("display_name"))
            if record.get("id"):
                index.topic_folders[record["id"]] = folder
        # /topics gives keywords as objects with a display_name; plain strings are accepted too.
        keywords = [k.get("display_name") if isinstance(k, dict) else k for k in record.get("keywords") or []]
        parts += [record.get("description"), ", ".join(k for k in keywords if k)]
        index.names.append(folder)
        index.texts.append(". ".join(p for p in parts if p))
    return index


def _existing_folders(articles_dir: Path) -> set[str]:
    if not articles_dir.is_dir():
        return set()
    skip = load_project_folders(articles_dir) | {"misc"}
    return {p.name for p in articles_dir.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name not in skip}


def load_topic_index(cache_path, level: str | None = None, fetcher=None) -> TopicIndex:
    """Reads the taxonomy from `cache_path`, fetching and saving what it lacks. With no `level`, takes the one whose
    names match the most topic folders in the articles directory holding the cache (see topic_index_path)."""
    if level is not None and level not in LEVELS:
        raise ValueError(f"unknown topic level: {level!r}")
    cache_path = Path(cache_path)
    fetcher = fetcher or fetch_with_retries
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    def build(name: str) -> TopicIndex:
        part = "concepts" if name == "concept" else "topics"
        if not cache.get(part):
            cache[part] = _fetch_all(part, fetcher)
            write_json_atomic(cache_path, cache)
        return _build(name, cache[part])

    if level is not None:
        return build(level)
    folders = _existing_folders(cache_path.parent.parent)
    indexes = [build(name) for name in LEVELS]
    matches = [len(folders & set(i.names)) for i in indexes]
    chosen = indexes[matches.index(max(matches))]
    counts = ", ".join(f"{i.level} {n}" for i, n in zip(indexes, matches))
    print(f"OpenAlex topic level: {chosen.level} (of {len(folders)} existing topic folders, names matched: {counts})")
    return chosen


def nearest_topic(candidate: Candidate, index: TopicIndex, model) -> tuple[str, float]:
    """The folder of the taxonomy entry closest to the paper's title and abstract (title alone without one),
    and the cosine score."""
    if not index.names:
        raise ValueError("the topic index is empty")
    if index.embeddings is None:
        index.embeddings = [embed_text(model, text) for text in index.texts]
    text = f"{candidate.title}\n\n{candidate.abstract}" if candidate.abstract else candidate.title
    paper = embed_text(model, text)
    scores = [cosine_similarity(paper, e) for e in index.embeddings]
    best = max(range(len(scores)), key=scores.__getitem__)
    return index.names[best], scores[best]


def _own_folder(candidate: Candidate, index: TopicIndex) -> str | None:
    """The folder the paper's OpenAlex classification gives at the index's level."""
    if index.level == "concept":
        return sanitize_topic_name(candidate.concepts[0]) if candidate.concepts else None
    return index.topic_folders.get(candidate.topics[0].id) if candidate.topics else None


def evaluate_agreement(index: TopicIndex, model, labelled: list[Candidate]) -> float:
    """Fraction of the papers with an OpenAlex label whose nearest_topic is that label's folder."""
    results = []
    for candidate in labelled:
        own = _own_folder(candidate, index)
        if own:
            results.append(nearest_topic(candidate, index, model)[0] == own)
    return sum(results) / len(results) if results else 0.0


def labelled_from_sidecars(articles_dir, manifest: dict) -> list[Candidate]:
    """The corpus's OpenAlex-identified papers. Sidecars hold no abstract, so it comes from the manifest entry
    that has one, if any."""
    abstracts = {}
    for entry in manifest.values():
        stored = entry.get("candidate") or {}
        if stored.get("openalex_id") and stored.get("abstract"):
            abstracts[stored["openalex_id"]] = stored["abstract"]
    labelled = []
    for path in sorted(Path(articles_dir).glob("*/*.meta.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        openalex_id = data.get("openalex_id")
        if not openalex_id or not data.get("title"):
            continue
        labelled.append(Candidate(
            title=data["title"], abstract=abstracts.get(openalex_id), openalex_id=openalex_id,
            concepts=list(data.get("concepts") or []), topics=[Topic(**t) for t in data.get("topics") or []],
        ))
    return labelled


def main(argv: list[str] | None = None) -> int:
    default_dir = Path(__file__).resolve().parent.parent.parent.parent / "research" / "journal-articles"
    parser = argparse.ArgumentParser(description="Nearest-OpenAlex-topic routing for non-OpenAlex papers.")
    parser.add_argument("--evaluate", action="store_true", help="Report agreement with OpenAlex on the corpus.")
    parser.add_argument("--articles-dir", default=str(default_dir))
    parser.add_argument("--level", choices=LEVELS, help="Default: matched against the existing folder names.")
    args = parser.parse_args(argv)
    if not args.evaluate:
        parser.error("nothing to do: pass --evaluate")
    index = load_topic_index(topic_index_path(args.articles_dir), level=args.level)
    manifest = load_manifest(manifest_path(args.articles_dir))
    labelled = [c for c in labelled_from_sidecars(args.articles_dir, manifest) if _own_folder(c, index)]
    agreement = evaluate_agreement(index, load_relevance_model(), labelled)
    print(f"Agreement with OpenAlex at {index.level} level: {agreement:.3f} on {len(labelled)} papers "
          f"({sum(1 for c in labelled if c.abstract)} with an abstract, the rest on title alone)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
