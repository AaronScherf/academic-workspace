"""
replay.py
Offline support for the recorded test (design section 7). `RecordingGraph` wraps a real citation graph and saves every
answer to a JSON file; `FixtureGraph` serves those answers back with no network and raises KeyError for anything not
recorded; `replay` takes a run's round log and says, for each stopping rule, where it would have stopped and how much
recall that gave up. Using `RecordingGraph` on a live graph is a paid-quota step that needs the owner's go-ahead.

Recall is measured against a known list and against the subset of it that the source can reach, so a coverage gap is
not blamed on the chaser. Ids are candidate keys (DOI, else OpenAlex ID), the same space as the log's `included_ids`.
"""
from __future__ import annotations

import json
from collections.abc import Collection, Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path

from discovery.discover_journal_articles.candidate import Candidate
from discovery.snowball.roundlog import batches_from_records
from discovery.snowball.stopping import Rule

_METHODS = ("references", "citations")


class FixtureGraph:
    has_citation_graph = True
    calls = 0

    def __init__(self, path, name: str = "fixture"):
        self.name = name
        self._answers = json.loads(Path(path).read_text(encoding="ascii"))

    def _serve(self, method: str, paper_id: str, limit: int) -> Iterator[Candidate]:
        self.calls += 1
        return iter([Candidate.from_dict(d) for d in islice(self._answers[method][paper_id], limit)])

    def references(self, paper_id: str, limit: int) -> Iterator[Candidate]:
        return self._serve("references", paper_id, limit)

    def citations(self, paper_id: str, limit: int) -> Iterator[Candidate]:
        return self._serve("citations", paper_id, limit)


class RecordingGraph:
    has_citation_graph = True

    def __init__(self, inner, path):
        self.inner, self.path, self.name = inner, Path(path), inner.name
        self._answers: dict[str, dict[str, list[dict]]] = {m: {} for m in _METHODS}
        if self.path.exists():
            self._answers.update(json.loads(self.path.read_text(encoding="ascii")))

    @property
    def calls(self) -> int:
        return getattr(self.inner, "calls", 0)

    @property
    def cost(self) -> float:
        return getattr(self.inner, "cost", 0.0)

    def _record(self, method: str, paper_id: str, limit: int) -> Iterator[Candidate]:
        got = list(getattr(self.inner, method)(paper_id, limit))
        self._answers[method][paper_id] = [c.to_dict() for c in got]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._answers), encoding="ascii", newline="\n")
        return iter(got)

    def references(self, paper_id: str, limit: int) -> Iterator[Candidate]:
        return self._record("references", paper_id, limit)

    def citations(self, paper_id: str, limit: int) -> Iterator[Candidate]:
        return self._record("citations", paper_id, limit)


def replay(records: Sequence[dict], known_ids: Collection[str], reachable_ids: Collection[str],
           rules: Mapping[str, Rule]) -> list[dict]:
    """One row per rule. A rule is applied to each round's batches in turn, as the chaser does; the first round it
    says stop on (ignoring a refusal) is its stop round. Recall at that point counts the inclusions of every round up
    to and including it."""
    batches = batches_from_records(records)
    rounds = sorted({b.round for b in batches if b.round is not None})
    known, reachable = set(known_ids), set(reachable_ids)

    def recall(upto: int | None) -> tuple[float, float]:
        found = {i for b in batches if b.round is not None and (upto is None or b.round <= upto)
                 for i in b.included_ids}
        return (len(found & known) / len(known) if known else 0.0,
                len(found & reachable) / len(reachable) if reachable else 0.0)

    full_known, full_reach = recall(None)
    rows = []
    for name, rule in rules.items():
        stop_round = None
        for r in rounds:
            result = rule([b for b in batches if b.round == r])
            if result.stop and not result.refused:
                stop_round = r
                break
        at_known, at_reach = recall(stop_round)
        rows.append({
            "rule": name, "stop_round": stop_round,
            "recall_at_stop_vs_known": at_known, "recall_at_stop_vs_reachable": at_reach,
            "recall_full_depth_vs_known": full_known, "recall_full_depth_vs_reachable": full_reach,
            "recall_given_up": full_known - at_known,
        })
    return rows
