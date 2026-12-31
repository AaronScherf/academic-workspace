"""
roundlog.py
The append-only round log, <articles_dir>/.discovery/rounds.jsonl: one JSON line per batch, round and stopping
decision. It sits beside runs.jsonl (one line per run) and never changes it. ASCII only on disk, as runs.jsonl.
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from discovery.snowball.stopping import Batch


def rounds_path(articles_dir) -> Path:
    return Path(articles_dir) / ".discovery" / "rounds.jsonl"


def append_record(articles_dir, record: dict) -> Path:
    """Appends one line. A line a crash left unfinished is ended first, so only that line is lost."""
    path = rounds_path(articles_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record).encode("ascii") + b"\n"
    with path.open("a+b") as f:
        if f.seek(0, 2):
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                line = b"\n" + line
        f.write(line)
    return path


def load_records(articles_dir, run_id: str | None = None) -> list[dict]:
    """Every readable line, or those of one run. A truncated or damaged line is skipped."""
    path = rounds_path(articles_dir)
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and (run_id is None or record.get("run_id") == run_id):
            records.append(record)
    return records


def batches_from_records(records: Iterable[dict]) -> list[Batch]:
    """The `batch` records as stopping-rule input."""
    batches = []
    for r in records:
        if r.get("kind") != "batch":
            continue
        found_by = r.get("found_by")
        batches.append(Batch(
            index=r["index"], examined=r["examined"], new_included=r["new_included"],
            included_ids=tuple(r.get("included_ids") or ()),
            found_by={k: tuple(v) for k, v in found_by.items()} if found_by else None,
            round=r.get("round"), source=r.get("source"), ranked=bool(r.get("ranked", False)),
            calls=r.get("calls", 0), cost=r.get("cost", 0.0), seconds=r.get("seconds", 0.0),
        ))
    return batches
