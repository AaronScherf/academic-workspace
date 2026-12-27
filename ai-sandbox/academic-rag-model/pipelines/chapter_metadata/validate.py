"""Mechanical validation of quota-model chapter metadata (no model calls, no index writes).

A subscription agent reads one published chapter and returns a JSON payload. This module decides,
by rule alone, whether the payload may be used to prefill the chapter's index card. Identity never
comes from the model: the title and page extent come from the split result's verified cut, the
hash from the live chapter file, the book-level fields from the parent card.

Payload (exact keys; anything else, including `title`, `tags` and `pages`, is rejected):

    {"book": str, "chapter_file": str, "content_hash": str, "split_result_id": str,
     "summary": str, "level": "introductory"|"intermediate"|"advanced", "has_solutions": bool,
     "evidence": [{"supports": "has_solutions"|"summary", "page": int, "quote": str}, ...]}

Design: docs in the hub, winter_review/handoffs/textbook-reuse-writer-and-dedupe-design-v1.md §4.

    python -m pipelines.chapter_metadata.validate --book-dir DIR --chapters DIR \
        --payloads FILE.json --out REPORT.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from dataclasses import dataclass

from core.indexer.chunk_index import description_free_key
from core.indexer.index_card import KNOWN_LEVELS, compute_content_hash

ALLOWED_KEYS = frozenset({
    "book", "chapter_file", "content_hash", "split_result_id",
    "summary", "level", "has_solutions", "evidence",
})
SUMMARY_MIN_CHARS = 60
SUMMARY_MAX_CHARS = 1200
QUOTE_MIN_CHARS = 25
QUOTE_MAX_CHARS = 400
EVIDENCE_SUPPORTS = ("has_solutions", "summary")
_PAGE_MARKER = re.compile(r"<!-- page (\d+) -->")
_WS = re.compile(r"\s+")


@dataclass
class ChapterFacts:
    book: str
    chapter_file: str
    content_hash: str
    split_result_id: str
    title: str
    first_page: int
    last_page: int
    text: str


def norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def page_texts(text: str) -> dict[int, str]:
    """Normalised text of each page, keyed by the page number in its marker. Image-description blocks
    are model-written, not the book's words, so they are removed and can never count as evidence."""
    marks = list(_PAGE_MARKER.finditer(text))
    pages: dict[int, str] = {}
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        pages[int(m.group(1))] = pages.get(int(m.group(1)), "") + " " + description_free_key(text[m.end():end])
    return {p: t.strip() for p, t in pages.items()}


def validate_payload(payload: object, facts: ChapterFacts) -> list[str]:
    """Every reason the payload is unusable; empty means accepted."""
    if not isinstance(payload, dict):
        return ["payload is not a JSON object"]
    errors: list[str] = []
    extra = sorted(set(payload) - ALLOWED_KEYS)
    missing = sorted(ALLOWED_KEYS - set(payload))
    if extra:
        errors.append(f"unexpected keys (identity fields are not the model's to set): {extra}")
    if missing:
        errors.append(f"missing keys: {missing}")
    if errors:
        return errors

    for key, live in (("book", facts.book), ("chapter_file", facts.chapter_file),
                      ("content_hash", facts.content_hash), ("split_result_id", facts.split_result_id)):
        if payload[key] != live:
            errors.append(f"{key} does not match the live chapter: {payload[key]!r} != {live!r}")

    summary = payload["summary"]
    if not isinstance(summary, str):
        errors.append("summary is not a string")
    else:
        s = norm(summary)
        if not SUMMARY_MIN_CHARS <= len(s) <= SUMMARY_MAX_CHARS:
            errors.append(f"summary length {len(s)} outside {SUMMARY_MIN_CHARS}-{SUMMARY_MAX_CHARS}")
        if s.casefold() == norm(facts.title).casefold():
            errors.append("summary repeats the chapter title")
        if s.lstrip().startswith(("#", "```", "|")):
            errors.append("summary contains Markdown structure, not prose")

    if payload["level"] not in KNOWN_LEVELS:
        errors.append(f"level {payload['level']!r} not in {KNOWN_LEVELS}")
    if not isinstance(payload["has_solutions"], bool):
        errors.append("has_solutions is not a boolean")

    evidence = payload["evidence"]
    if not isinstance(evidence, list):
        return errors + ["evidence is not a list"]
    pages = page_texts(facts.text)
    supported: set[str] = set()
    for i, item in enumerate(evidence):
        label = f"evidence[{i}]"
        if not isinstance(item, dict) or set(item) != {"supports", "page", "quote"}:
            errors.append(f"{label} must have exactly supports, page and quote")
            continue
        if item["supports"] not in EVIDENCE_SUPPORTS:
            errors.append(f"{label}.supports {item['supports']!r} not in {EVIDENCE_SUPPORTS}")
        page, quote = item["page"], item["quote"]
        if not isinstance(page, int) or isinstance(page, bool) or not facts.first_page <= page <= facts.last_page:
            errors.append(f"{label}.page {page!r} outside the chapter's pages {facts.first_page}-{facts.last_page}")
            continue
        if not isinstance(quote, str) or not QUOTE_MIN_CHARS <= len(norm(quote)) <= QUOTE_MAX_CHARS:
            errors.append(f"{label}.quote length outside {QUOTE_MIN_CHARS}-{QUOTE_MAX_CHARS}")
            continue
        if norm(quote) not in pages.get(page, ""):
            errors.append(f"{label}.quote does not occur verbatim on page {page}")
            continue
        supported.add(item["supports"])
    if payload["has_solutions"] is True and "has_solutions" not in supported:
        errors.append("has_solutions is true without a verified quote supporting it")
    return errors


def load_chapter_facts(chapters_dir: str, chapter_file: str, split_result: dict) -> ChapterFacts:
    """Facts for one published chapter: hash from the file, title and pages from the verified cut."""
    cut = next((c for c in split_result["cuts"] if c["filename"] == chapter_file), None)
    if cut is None:
        raise KeyError(f"{chapter_file} is not a cut in split run {split_result.get('runid')}")
    path = os.path.join(chapters_dir, chapter_file)
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read().replace("\r\n", "\n")
    return ChapterFacts(
        book=split_result["book"], chapter_file=chapter_file, content_hash=compute_content_hash(path),
        split_result_id=split_result["runid"], title=cut["title"],
        first_page=int(cut["first_tag"]), last_page=int(cut["last_tag"]), text=text,
    )


def validate_batch(payloads: list[dict], chapters_dir: str, split_result: dict) -> dict:
    accepted, rejected = [], []
    for payload in payloads:
        name = payload.get("chapter_file") if isinstance(payload, dict) else None
        try:
            facts = load_chapter_facts(chapters_dir, str(name), split_result)
        except (KeyError, OSError) as err:
            rejected.append({"chapter_file": name, "errors": [f"cannot load the chapter: {err}"]})
            continue
        errors = validate_payload(payload, facts)
        if errors:
            rejected.append({"chapter_file": name, "errors": errors})
        else:
            accepted.append({"chapter_file": name, "title": facts.title, "first_page": facts.first_page,
                             "last_page": facts.last_page, "content_hash": facts.content_hash,
                             "split_result_id": facts.split_result_id, "summary": payload["summary"],
                             "level": payload["level"], "has_solutions": payload["has_solutions"]})
    return {"accepted": accepted, "rejected": rejected}


def select_split_run(book_dir: str) -> dict:
    """The split result the published chapters came from. Prefer the run named in the book's
    split_source.json; otherwise the newest. Refuse a result that was not a successful publish."""
    runs_dir = os.path.join(book_dir, ".split_runs")
    named = None
    source_path = os.path.join(book_dir, "split_source.json")
    if os.path.isfile(source_path):
        with open(source_path, "r", encoding="utf-8") as f:
            named = json.load(f).get("run")
    if named:
        path = os.path.join(runs_dir, named, "result.json")
        if not os.path.isfile(path):
            raise SystemExit(f"split_source.json names run {named}, but {path} does not exist")
    else:
        runs = sorted(glob.glob(os.path.join(runs_dir, "*", "result.json")))
        if not runs:
            raise SystemExit("no split run result found under --book-dir")
        path = runs[-1]
    with open(path, "r", encoding="utf-8") as f:
        result = json.load(f)
    if result.get("mode") != "publish" or result.get("status") != "ok":
        raise SystemExit(f"split run {result.get('runid')} is not a successful publish "
                         f"(mode={result.get('mode')!r}, status={result.get('status')!r})")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--book-dir", required=True, help="resources book folder holding .split_runs/")
    ap.add_argument("--chapters", required=True, help="folder holding the published chapter files")
    ap.add_argument("--payloads", required=True, help="JSON list of payloads from the quota model")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    split_result = select_split_run(args.book_dir)
    with open(args.payloads, "r", encoding="utf-8") as f:
        payloads = json.load(f)
    report = validate_batch(payloads, args.chapters, split_result)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"split run {split_result['runid']}: accepted {len(report['accepted'])}, rejected {len(report['rejected'])}")
    return 0 if not report["rejected"] else 1


if __name__ == "__main__":
    sys.exit(main())
