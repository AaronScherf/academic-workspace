"""
review.py
Round 1 is accepted by hand. This module builds the items for the review page (an interactive Artifact published by
whoever runs the chase, with its answers stored in the page's db), applies the answers, and exports them as labelled
examples (score, scored-from, label) for measuring the relevance threshold (TODO-0098). It does not touch the
manifest: `Chaser.resume` records the accepted keys.

Decisions are "accept", "reject" (not relevant) or "offtopic" (relevant to the field, not to this review). Only
"accept" is accepted. A candidate with no decision stays undecided and is not accepted.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from discovery.discover_journal_articles.candidate import Candidate
from discovery.snowball.chase import RoundResult, load_state

DECISIONS = frozenset({"accept", "reject", "offtopic"})


def _dir(articles_dir, run_id: str) -> Path:
    return Path(articles_dir) / ".discovery" / "snowball" / run_id


def review_items(result: RoundResult) -> list[dict]:
    """What the review page shows for each scored candidate of the round."""
    from discovery.discover_journal_articles.identity import key_for

    items = []
    for s in result.scored:
        cand: Candidate = s.candidate  # type: ignore[assignment]
        key = key_for(cand)
        items.append({"key": key, "title": cand.title, "authors": list(cand.authors), "year": cand.year,
                      "abstract": cand.abstract, "score": s.score, "scored_from": s.scored_from,
                      "found_by": list(result.found_by.get(key, []))})
    return items


def items_from_state(articles_dir, run_id: str) -> list[dict]:
    """The same items for a chase that is awaiting review, read from its state file."""
    state = load_state(articles_dir, run_id)
    items = []
    for p in state["pending"]:
        cand = Candidate.from_dict(p["candidate"])
        items.append({"key": p["key"], "title": cand.title, "authors": list(cand.authors), "year": cand.year,
                      "abstract": cand.abstract, "score": p["score"], "scored_from": p["scored_from"],
                      "found_by": p["found_by"]})
    return items


def write_review(articles_dir, run_id: str, items: list[dict]) -> Path:
    """The ledger of items under review (for the code; the page is the place to decide)."""
    path = _dir(articles_dir, run_id) / "review.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=1), encoding="ascii", newline="\n")
    return path


def _decisions_path(articles_dir, run_id: str) -> Path:
    return _dir(articles_dir, run_id) / "decisions.json"


def _load_decisions(articles_dir, run_id: str) -> dict[str, str]:
    path = _decisions_path(articles_dir, run_id)
    return json.loads(path.read_text(encoding="ascii")) if path.exists() else {}


def apply_decisions(articles_dir, run_id: str, decisions: Mapping[str, str]) -> list[str]:
    """Stores the answers (a later answer for a key replaces an earlier one) and returns the accepted keys, in the
    order they were scored. Raises ValueError for an unknown decision or a key that is not under review."""
    pending = [p["key"] for p in load_state(articles_dir, run_id)["pending"]]
    for key, decision in decisions.items():
        if decision not in DECISIONS:
            raise ValueError(f"unknown decision {decision!r} for {key!r}; use one of {sorted(DECISIONS)}")
        if key not in pending:
            raise ValueError(f"{key!r} is not under review in run {run_id!r}")
    merged = {**_load_decisions(articles_dir, run_id), **decisions}
    path = _decisions_path(articles_dir, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=1), encoding="ascii", newline="\n")
    return [k for k in pending if merged.get(k) == "accept"]


def export_labels(articles_dir, run_id: str) -> Path:
    """Writes labels.jsonl: one line per decided candidate (key, title, score, scored_from, label, run_id). Rewritten
    from the stored decisions each time, so exporting twice gives the same file."""
    decisions = _load_decisions(articles_dir, run_id)
    lines = []
    for p in load_state(articles_dir, run_id)["pending"]:
        if p["key"] in decisions:
            lines.append(json.dumps({"key": p["key"], "title": Candidate.from_dict(p["candidate"]).title,
                                     "score": p["score"], "scored_from": p["scored_from"],
                                     "label": decisions[p["key"]], "run_id": run_id}))
    path = _dir(articles_dir, run_id) / "labels.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="ascii", newline="\n")
    return path
