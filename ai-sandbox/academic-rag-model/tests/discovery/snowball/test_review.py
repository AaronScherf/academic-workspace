import json

import pytest

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.relevance import ScoredCandidate
from discovery.snowball.chase import RoundResult, save_state
from discovery.snowball.review import apply_decisions, export_labels, review_items, write_review


def _scored(n, score, scored_from="abstract"):
    cand = Candidate(title=f"Paper {n}", authors=["A. Author"], year=2020, abstract=None if scored_from == "title"
                     else f"abstract {n}", openalex_id=f"W{n}", source="fake")
    return ScoredCandidate(cand, score, scored_from)


def _state(tmp_path, scored, found_by):
    pending = [{"key": s.candidate.openalex_id, "candidate": s.candidate.to_dict(), "score": s.score,
                "scored_from": s.scored_from, "found_by": found_by[s.candidate.openalex_id]} for s in scored]
    save_state(tmp_path, "run1", {"phase": "awaiting_review", "pending": pending, "found_by": found_by,
                                  "round": {"seeds": [], "stop_reason": None, "already_seen": 0, "calls": 0,
                                            "cost": 0.0, "seconds": 0.0}})


@pytest.fixture
def three(tmp_path):
    scored = [_scored(1, 0.8), _scored(2, 0.55, "title"), _scored(3, 0.3)]
    _state(tmp_path, scored, {"W1": ["references:S1"], "W2": ["references:S1", "citations:S2"], "W3": ["citations:S2"]})
    return tmp_path


def test_items_show_score_scored_from_and_found_by():
    scored = [_scored(1, 0.8), _scored(2, 0.55, "title")]
    result = RoundResult(1, ["S1"], scored, found_by={"W1": ["references:S1"], "W2": ["citations:S2"]})
    items = review_items(result)
    assert [i["key"] for i in items] == ["W1", "W2"]
    assert items[0]["score"] == 0.8 and items[0]["found_by"] == ["references:S1"]
    assert items[1]["scored_from"] == "title" and items[1]["abstract"] is None
    assert items[0]["title"] == "Paper 1" and items[0]["year"] == 2020 and items[0]["authors"] == ["A. Author"]


def test_write_review_is_a_ledger_for_code(tmp_path):
    path = write_review(tmp_path, "run1", [{"key": "W1"}])
    assert path.parts[-3:] == ("snowball", "run1", "review.json")
    assert json.loads(path.read_text(encoding="ascii")) == [{"key": "W1"}]


def test_apply_accepts_only_accept(three):
    accepted = apply_decisions(three, "run1", {"W1": "accept", "W2": "reject", "W3": "offtopic"})
    assert accepted == ["W1"]


def test_offtopic_is_rejected_but_labelled_distinct_from_reject(three):
    apply_decisions(three, "run1", {"W2": "reject", "W3": "offtopic"})
    rows = {r["key"]: r for r in map(json.loads, export_labels(three, "run1").read_text(encoding="ascii").splitlines())}
    assert rows["W2"]["label"] == "reject" and rows["W3"]["label"] == "offtopic"


def test_undecided_candidates_stay_undecided(three):
    accepted = apply_decisions(three, "run1", {"W1": "accept"})
    assert accepted == ["W1"]
    rows = [json.loads(line) for line in export_labels(three, "run1").read_text(encoding="ascii").splitlines()]
    assert [r["key"] for r in rows] == ["W1"]


def test_labels_export_has_score_and_label_for_every_decision(three):
    apply_decisions(three, "run1", {"W1": "accept", "W2": "reject", "W3": "offtopic"})
    rows = [json.loads(line) for line in export_labels(three, "run1").read_text(encoding="ascii").splitlines()]
    assert {(r["key"], r["score"], r["scored_from"], r["label"], r["run_id"]) for r in rows} == {
        ("W1", 0.8, "abstract", "accept", "run1"), ("W2", 0.55, "title", "reject", "run1"),
        ("W3", 0.3, "abstract", "offtopic", "run1")}
    assert all(r["title"] for r in rows)


def test_apply_twice_is_idempotent_and_later_decision_wins(three):
    apply_decisions(three, "run1", {"W1": "accept", "W2": "reject"})
    apply_decisions(three, "run1", {"W1": "accept", "W2": "accept"})
    rows = [json.loads(line) for line in export_labels(three, "run1").read_text(encoding="ascii").splitlines()]
    assert len(rows) == 2
    assert {r["key"]: r["label"] for r in rows} == {"W1": "accept", "W2": "accept"}


def test_unknown_decision_or_key_is_refused(three):
    with pytest.raises(ValueError):
        apply_decisions(three, "run1", {"W1": "maybe"})
    with pytest.raises(ValueError):
        apply_decisions(three, "run1", {"W99": "accept"})
