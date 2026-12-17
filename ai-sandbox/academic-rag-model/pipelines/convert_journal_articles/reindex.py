"""Retries journal-article index cards stuck at needs_indexing.

A transcript whose card generation failed (for example the Gemini call was blocked) keeps a stub card
(`needs_indexing: true`, no summary or embedding). `index_search rebuild --file` only accepts the
`academic_notes/<course>/` layout, and re-running `--submit` skips papers that already have a transcript, so
nothing else retried these. This does, for the `journal-articles/<course>/` layout: one paid generation call per
card, replacing only the stub (identity fields such as DOI are kept), a card at a time so a failure or an
interruption keeps the progress already made. `--plan` makes no API calls and writes nothing.

    python -m pipelines.convert_journal_articles.reindex --index-root <research> --plan
    python -m pipelines.convert_journal_articles.reindex --index-root <research> --use-paid-key
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from core.env.corpus_write_lock import corpus_write_lock
from core.indexer.index_card import (
    compute_content_hash, compute_file_id, generate_index_card, list_courses, load_shard,
    recompute_course_entry, save_shard,
)
from pipelines.convert_journal_articles.convert_journal_articles import _JOURNAL_DOC_TYPES

_DEFAULT_MAX_PAID = 25
# Generated fields replace the stub's empty ones; everything else on the stub (identity, offering, paths) stays.
_KEEP_FROM_STUB = ("file_id", "path", "course", "source_pdf_path", "source_asset_path", "offering_label", "rag_md_path")


def _safe_join(root: str, rel: str | None) -> str | None:
    if not rel or "\\" in rel or ".." in rel.split("/") or os.path.isabs(rel):
        return None
    return os.path.join(root, *rel.split("/"))


def _inspect(root: str, card: dict) -> tuple[dict | None, str | None]:
    """(row, None) when the stub can be retried; (None, reason) when it must be skipped."""
    md = _safe_join(root, card.get("path"))
    pdf = _safe_join(root, card.get("source_pdf_path"))
    if md is None or pdf is None:
        return None, "unsafe or missing path"
    if Path(md).is_symlink() or not os.path.isfile(md):
        return None, "transcript Markdown is missing"
    if Path(pdf).is_symlink() or not os.path.isfile(pdf):
        return None, "source PDF is missing"
    if compute_file_id(pdf) != card.get("file_id"):
        return None, "source PDF does not match the card's file_id"
    return {"path": card["path"], "course": card["course"], "file_id": card["file_id"],
            "md": md, "pdf": pdf}, None


def plan(index_root: str, course: str | None = None) -> dict:
    """Which needs_indexing stubs would be retried or skipped. No API calls, no writes."""
    retry, skipped = [], []
    for name in ([course] if course else list_courses(index_root)):
        for card in load_shard(index_root, name):
            if not card.get("needs_indexing") or card.get("source_kind") is not None:
                continue
            row, reason = _inspect(index_root, card)
            if row is None:
                skipped.append({"path": card.get("path"), "course": name, "reason": reason})
            else:
                retry.append(row)
    return {"retry": retry, "skipped": skipped, "estimated_paid_cards": len(retry)}


def retry_all(index_root: str, client, course: str | None = None, max_paid: int = _DEFAULT_MAX_PAID) -> dict:
    """Generates a real card for every retryable stub. Raises ValueError, before any call, when more than
    `max_paid` cards would be generated."""
    from pypdf import PdfReader

    p = plan(index_root, course)
    if p["estimated_paid_cards"] > max_paid:
        raise ValueError(f"{p['estimated_paid_cards']} paid cards would be generated, over --max-paid {max_paid}")
    applied, failed, touched = 0, [], set()
    for row in p["retry"]:
        stub = next(c for c in load_shard(index_root, row["course"]) if c["file_id"] == row["file_id"])
        with open(row["md"], encoding="utf-8") as handle:
            content = handle.read()
        try:
            generated = generate_index_card(
                file_id=stub["file_id"], path=stub["path"], source_pdf_path=stub["source_pdf_path"],
                course=row["course"], folder_category=stub.get("doc_type") or "journal_article",
                content_sample=content, page_count=len(PdfReader(row["pdf"]).pages), client=client,
                content_hash=compute_content_hash(row["md"]), known_doc_types=_JOURNAL_DOC_TYPES,
                source_asset_path=stub.get("source_asset_path"), offering_label=stub.get("offering_label"),
            )
        except Exception as err:  # the stub stays; the next card is still tried
            failed.append({"path": row["path"], "error": str(err)})
            continue
        replacement = {**stub, **generated}
        for key in _KEEP_FROM_STUB:
            replacement[key] = stub.get(key)
        # Re-read the shard each time: the replacement lands before the next paid call, so an interruption
        # loses at most the card in flight.
        save_shard(index_root, row["course"], [replacement if c["file_id"] == stub["file_id"] else c
                                               for c in load_shard(index_root, row["course"])])
        touched.add(row["course"])
        applied += 1
    for name in touched:
        recompute_course_entry(index_root, name)
    return {"applied": applied, "failed": failed, "skipped": p["skipped"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Retry journal-article index cards stuck at needs_indexing.")
    parser.add_argument("--index-root", required=True, help="The research folder holding .index/ and journal-articles/.")
    parser.add_argument("--course", default=None, help="Limit to one index course (default: all).")
    parser.add_argument("--plan", action="store_true", help="Report what would be retried. No API calls, no writes.")
    parser.add_argument("--max-paid", type=int, default=_DEFAULT_MAX_PAID,
                        help="Refuse when more cards than this would be generated (default 25).")
    parser.add_argument("--use-paid-key", action="store_true",
                        help="Use PAID_GEMINI_KEY instead of GEMINI_API_KEY (a free-tier key has a small daily quota).")
    args = parser.parse_args()

    if args.plan:
        p = plan(args.index_root, args.course)
        print(json.dumps({"estimated_paid_cards": p["estimated_paid_cards"],
                          "retry": [r["path"] for r in p["retry"]], "skipped": p["skipped"]}, indent=2))
        return

    from core.env.gemini_utils import get_gemini_client, load_dotenv_override

    load_dotenv_override()
    client = get_gemini_client("PAID_GEMINI_KEY" if args.use_paid_key else "GEMINI_API_KEY")
    if client is None:
        raise SystemExit(1)
    with corpus_write_lock([args.index_root], "journal index-card retry"):
        result = retry_all(args.index_root, client, args.course, args.max_paid)
    print(json.dumps({"applied": result["applied"], "failed": result["failed"],
                      "skipped": len(result["skipped"])}, indent=2))


if __name__ == "__main__":
    main()
