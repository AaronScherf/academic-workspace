"""
funnel.py
Per-run funnel log: how many candidates each source carried through each
stage, what was left out, and why. One JSON line per run in
<articles_dir>/.discovery/runs.jsonl; format_report turns records into the
per-source table.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from discovery.discover_journal_articles.query import Query

STAGES = (
    "found", "new", "scored", "relevant", "identity_confirmed", "identity_held", "identity_unchecked",
    "fetch_attempted", "fetched", "needs_manual", "failed",
)
# Outcomes: each is a share of the step before it, and no later stage is measured from them.
_OUTCOME_STAGES = {"identity_confirmed", "identity_held", "identity_unchecked", "fetched", "needs_manual", "failed"}
_ACQUIRE_STAGES = ("fetch_attempted", "fetched", "needs_manual", "failed")
_LOW_FETCH_SHARE = 0.5
# Query parameters that carry the owner's address or a key (mailto, email, api_key, access_token...).
_SECRET_PARAM_RE = re.compile(r"""([?&][\w.-]*(?:mailto|email|key|token|appname)=)[^&\s'"]+""", re.IGNORECASE)


def scrub(text: str) -> str:
    """`text` without secrets in request URLs. Use it on any error message before printing or recording it."""
    return _SECRET_PARAM_RE.sub(r"\1REDACTED", text)


class Funnel:
    def __init__(self, run_id: str, query: Query | None, model: str | None = None,
                 threshold: float | None = None):
        self.run_id = run_id
        self.query = query
        self.model = model
        self.threshold = threshold
        self.stopped_reason: str | None = None  # set if the run ended before trying every item
        self.ceiling_reached: str | None = None  # "max_results" or "max_examined"; later candidates were not read
        self.date = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._counts: dict[str, dict[str, int]] = {}
        self._skipped: list[dict] = []
        self._failures: list[dict] = []
        self._below_threshold: list[dict] = []
        self._duplicates: list[dict] = []

    def count(self, source: str, stage: str, n: int = 1) -> None:
        if stage not in STAGES:
            raise ValueError(f"unknown funnel stage {stage!r}")
        stages = self._counts.setdefault(source, {})
        stages[stage] = stages.get(stage, 0) + n

    def skipped(self, source: str, part: str) -> None:
        self._skipped.append({"source": source, "part": part})

    def failure(self, source: str, reason: str) -> None:
        self._failures.append({"source": source, "reason": scrub(reason)})

    def below_threshold(self, source: str, key: str, title: str, score: float | None) -> None:
        self._below_threshold.append({"source": source, "key": key, "title": title, "score": score})

    def duplicate(self, source: str, key: str, title: str, kept: str) -> None:
        """A candidate dropped, or merged, as a repeat of the one under `kept` in the same run."""
        self._duplicates.append({"source": source, "key": key, "title": title, "kept": kept})

    def record(self) -> dict:
        return {
            "run_id": self.run_id,
            "date": self.date,
            "query": asdict(self.query) if self.query is not None else None,
            "model": self.model,
            "threshold": self.threshold,
            "stopped_reason": self.stopped_reason,
            "ceiling_reached": self.ceiling_reached,
            "counts": self._counts,
            "skipped": self._skipped,
            "failures": self._failures,
            "below_threshold": self._below_threshold,
            "duplicates": self._duplicates,
        }

    def write(self, articles_dir) -> Path:
        """Appends this run as one line; earlier lines are never rewritten."""
        path = _runs_path(articles_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(self.record()).encode("ascii") + b"\n"
        with path.open("a+b") as f:
            # A write that died part way leaves no newline; start on a fresh line so only that one is lost.
            if f.seek(0, 2):
                f.seek(-1, 2)
                if f.read(1) != b"\n":
                    line = b"\n" + line
            f.write(line)
        return path


def _runs_path(articles_dir) -> Path:
    return Path(articles_dir) / ".discovery" / "runs.jsonl"


def load_runs(articles_dir) -> list[dict]:
    path = _runs_path(articles_dir)
    if not path.exists():
        return []
    records = []
    for number, line in enumerate(path.read_bytes().split(b"\n"), start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line.decode("utf-8")))
        except ValueError as err:  # bad JSON or a cut-off character
            print(f"WARNING: skipping corrupt line {number} of {path}: {err}")
    return records


def _totals(records: list[dict]) -> dict[str, dict[str, int]]:
    totals: dict[str, dict[str, int]] = {}
    for record in records:
        for source, stages in record.get("counts", {}).items():
            merged = totals.setdefault(source, {})
            for stage, n in stages.items():
                merged[stage] = merged.get(stage, 0) + n
    return totals


def format_report(records: list[dict]) -> str:
    """Totals over `records`. Each rate is a share of the source's previous stage."""
    totals = _totals(records)
    lines = []
    present = [stage for stage in STAGES if any(stage in stages for stages in totals.values())]
    if present:
        rows = [["source", *present]]
        for source, stages in totals.items():
            row, base = [source], None
            for stage in present:
                n = stages.get(stage, 0)
                row.append(f"{n} ({n / base:.0%})" if base else str(n))
                if stage not in _OUTCOME_STAGES:
                    base = n
            rows.append(row)
        widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
        lines += ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]

    for record in records:
        lines += [f"Skipped: {s['source']} does not support {s['part']} queries" for s in record.get("skipped", [])]
        lines += [f"Failed: {f['source']}: {f['reason']}" for f in record.get("failures", [])]

    lines += [f"Stopped early ({r['stopped_reason']}): fetch rates are partial"
              for r in records if r.get("stopped_reason")]
    lines += [f"Ceiling reached ({r['ceiling_reached']}): any later candidates were not read"
              for r in records if r.get("ceiling_reached")]
    duplicates = sum(len(r.get("duplicates") or []) for r in records)
    if duplicates:
        lines.append(f"Duplicates dropped: {duplicates} (listed in .discovery/runs.jsonl)")

    # A stopped run never tried some items, so it says nothing about how well a source fetches.
    for source, stages in _totals([r for r in records if not r.get("stopped_reason")]).items():
        relevant, fetched = stages.get("relevant", 0), stages.get("fetched", 0)
        if relevant and any(s in stages for s in _ACQUIRE_STAGES) and fetched / relevant < _LOW_FETCH_SHARE:
            lines.append(f"FLAG {source}: fetched {fetched} of {relevant} relevant ({fetched / relevant:.0%})")
    return "\n".join(lines)
