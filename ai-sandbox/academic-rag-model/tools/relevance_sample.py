"""Draw a sample of discovery records for hand labelling, and measure the relevance scorer against the labels.

    python -m tools.relevance_sample --seen PATH --out PATH [--n 50] [--seed 0]

Set each item's `label` to true (relevant) or false, then call `evaluate`. seen.json holds what already passed
relevance, so recall is relative to the labelled sample, not to everything the sources returned.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Callable

from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.manifest import load_manifest


def build_sample(seen_path, n: int, seed: int) -> list[dict]:
    """Up to `n` titled entries, the same for a given seed whatever order the file holds them in."""
    items = []
    for key, entry in sorted(load_manifest(seen_path).items()):
        stored = entry.get("candidate") or {}
        title = entry.get("title") or stored.get("title")
        if not title:
            continue
        abstract = stored.get("abstract") or None
        items.append({"key": key, "title": title, "abstract": abstract,
                      "scored_from": "abstract" if abstract else "title", "label": None})
    return random.Random(seed).sample(items, min(n, len(items)))


def _at_threshold(scored: list[tuple[float, bool]], threshold: float) -> dict:
    tp = sum(1 for score, label in scored if score >= threshold and label)
    fp = sum(1 for score, label in scored if score >= threshold and not label)
    fn = sum(1 for score, label in scored if score < threshold and label)
    return {
        "threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": len(scored) - tp - fp - fn,
        "precision": tp / (tp + fp) if tp + fp else None,  # None: nothing selected
        "recall": tp / (tp + fn) if tp + fn else None,  # None: nothing relevant
    }


def evaluate(labelled: list[dict], scorer: Callable[[str], float], thresholds: list[float]) -> dict:
    """Precision and recall per threshold, for items scored from an abstract and from a title alone. `scorer`
    maps a text to its relevance score; an item is selected at score >= threshold, as in select_relevant.
    Items whose label is None are counted and left out."""
    groups: dict[str, list[tuple[float, bool]]] = {"abstract": [], "title": []}
    unlabelled = 0
    for item in labelled:
        label = item.get("label")
        if label is None:
            unlabelled += 1
            continue
        if not isinstance(label, bool):
            raise ValueError(f"label must be true or false, not {label!r}: {item.get('title')}")
        source = "abstract" if item.get("abstract") else "title"
        groups[source].append((scorer(item[source]), label))

    report: dict = {"unlabelled": unlabelled}
    for source, scored in groups.items():
        report[source] = {
            "count": len(scored),
            "relevant": sum(1 for _, label in scored if label),
            "thresholds": [_at_threshold(scored, t) for t in thresholds],
        }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write a sample of discovery records for relevance labelling.")
    parser.add_argument("--seen", required=True, help="Path to the discovery seen.json.")
    parser.add_argument("--out", required=True, help="Where to write the sample (must not exist).")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if not Path(args.seen).is_file():
        parser.error(f"no such file: {args.seen}")
    if Path(args.out).exists():
        parser.error(f"{args.out} exists; it may hold labels, so choose another path")
    sample = build_sample(args.seen, args.n, args.seed)
    write_json_atomic(Path(args.out), sample)
    print(f"Wrote {len(sample)} items to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
