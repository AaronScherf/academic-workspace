"""Recompute stored passages' page_range from their source files. No model calls; text, ids and
vectors are untouched, and a file whose passages no longer match its source is left alone.

    python -m tools.refresh_page_ranges --root <hub>           # preview
    python -m tools.refresh_page_ranges --root <hub> --apply
"""
from __future__ import annotations

import argparse
import sys
from contextlib import nullcontext

from core.env.corpus_write_lock import corpus_write_lock
from core.indexer.chunk_index import _chunks_from_source, load_chunks, save_chunks
from core.indexer.index_card import list_courses, load_shard


def refresh(academic_hub_root: str, apply: bool) -> dict:
    stats = {"changed": 0, "unchanged": 0, "files_skipped": 0}
    lease = corpus_write_lock([academic_hub_root], "refresh page ranges") if apply else nullcontext()
    with lease:
        for course in list_courses(academic_hub_root):
            chunks = load_chunks(academic_hub_root, course)
            by_file: dict[str, list[dict]] = {}
            for record in chunks:
                by_file.setdefault(record["file_id"], []).append(record)
            dirty = False
            for card in load_shard(academic_hub_root, course):
                records = sorted(by_file.get(card["file_id"], []), key=lambda r: r["chunk_index"])
                if not records or card.get("orphaned"):
                    continue
                try:
                    raws = _chunks_from_source(academic_hub_root, card)
                except OSError:
                    raws = []
                if [r["text"] for r in raws] != [r["text"] for r in records]:
                    stats["files_skipped"] += 1
                    continue
                for record, raw in zip(records, raws):
                    if record["page_range"] == raw["page_range"]:
                        stats["unchanged"] += 1
                        continue
                    stats["changed"] += 1
                    if apply:
                        record["page_range"] = raw["page_range"]
                        dirty = True
            if dirty:
                save_chunks(academic_hub_root, course, chunks)
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)
    print(refresh(args.root, args.apply))
    return 0


if __name__ == "__main__":
    sys.exit(main())
