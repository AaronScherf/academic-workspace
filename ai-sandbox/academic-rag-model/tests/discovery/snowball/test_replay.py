import pytest
import requests

from discovery.discover_journal_articles.candidate import Candidate
from discovery.snowball.replay import FixtureGraph, RecordingGraph, replay
from discovery.snowball.stopping import RuleResult


class _Inner:
    name = "inner"
    has_citation_graph = True
    calls = 0

    def references(self, paper_id, limit):
        self.calls += 1
        return iter([Candidate(title=f"ref {i} of {paper_id}", openalex_id=f"W{i}", source="inner") for i in range(5)])

    def citations(self, paper_id, limit):
        return iter([Candidate(title=f"cite of {paper_id}", doi="10.1/c", source="inner")])


def test_fixture_graph_round_trips_a_recording_graph_with_a_fake_inner(tmp_path):
    path = tmp_path / "answers.json"
    recording = RecordingGraph(_Inner(), path)
    live = list(recording.references("W1", 5))
    list(recording.citations("W1", 5))
    fixture = FixtureGraph(path)
    again = list(fixture.references("W1", 5))
    assert [c.title for c in again] == [c.title for c in live]
    assert [c.openalex_id for c in fixture.references("W1", 2)] == ["W0", "W1"]  # limit respected
    assert [c.doi for c in fixture.citations("W1", 5)] == ["10.1/c"]
    assert fixture.name == "fixture" and fixture.has_citation_graph is True


def test_fixture_graph_unrecorded_id_raises(tmp_path):
    path = tmp_path / "answers.json"
    list(RecordingGraph(_Inner(), path).references("W1", 5))
    with pytest.raises(KeyError):
        list(FixtureGraph(path).references("W404", 5))
    with pytest.raises(KeyError):
        list(FixtureGraph(path).citations("W1", 5))


def _records():
    def batch(index, rnd, ids):
        return {"kind": "batch", "run_id": "r", "round": rnd, "index": index, "examined": 10,
                "new_included": len(ids), "included_ids": ids}

    return [batch(0, 1, ["a", "b"]), batch(1, 2, ["c"]), batch(2, 3, ["d", "e"]), {"kind": "round", "run_id": "r"}]


KNOWN = {"a", "b", "c", "d", "e", "f"}
REACHABLE = {"a", "b", "c", "d", "e"}


def test_replay_reports_recall_given_up_against_both_denominators():
    stop_at_two = lambda log: RuleResult("stop_at_two", log[0].round == 2, "r", {})  # noqa: E731
    (row,) = replay(_records(), KNOWN, REACHABLE, {"stop_at_two": stop_at_two})
    assert row["rule"] == "stop_at_two" and row["stop_round"] == 2
    assert row["recall_at_stop_vs_known"] == pytest.approx(3 / 6)
    assert row["recall_at_stop_vs_reachable"] == pytest.approx(3 / 5)
    assert row["recall_full_depth_vs_known"] == pytest.approx(5 / 6)
    assert row["recall_full_depth_vs_reachable"] == pytest.approx(1.0)
    assert row["recall_given_up"] == pytest.approx(2 / 6)


def test_replay_rule_that_never_stops_reports_full_depth():
    never = lambda log: RuleResult("never", False, "r", {})  # noqa: E731
    (row,) = replay(_records(), KNOWN, REACHABLE, {"never": never})
    assert row["stop_round"] is None
    assert row["recall_at_stop_vs_known"] == row["recall_full_depth_vs_known"]
    assert row["recall_given_up"] == 0


def test_replay_ignores_refused_rules():
    refuses = lambda log: RuleResult("refuses", True, "r", {}, refused=True)  # noqa: E731
    (row,) = replay(_records(), KNOWN, REACHABLE, {"refuses": refuses})
    assert row["stop_round"] is None


def test_replay_makes_no_network_call(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network call during replay")

    monkeypatch.setattr(requests, "request", refuse)
    monkeypatch.setattr(requests.Session, "request", refuse)
    path = tmp_path / "answers.json"
    list(RecordingGraph(_Inner(), path).references("W1", 5))
    list(FixtureGraph(path).references("W1", 5))
    never = lambda log: RuleResult("never", False, "r", {})  # noqa: E731
    replay(_records(), KNOWN, REACHABLE, {"never": never})


def test_a_saved_answer_is_served_without_asking_the_source_again(tmp_path):
    path = tmp_path / "answers.jsonl"
    first = list(RecordingGraph(_Inner(), path).references("W1", 5))
    inner = _Inner()
    again = list(RecordingGraph(inner, path).references("W1", 5))
    assert inner.calls == 0
    assert [c.title for c in again] == [c.title for c in first]


def test_an_empty_answer_is_asked_again(tmp_path):
    class Flaky(_Inner):
        def references(self, paper_id, limit):
            self.calls += 1
            return iter([] if self.calls == 1 else [Candidate(title="late", openalex_id="W9")])

    inner, path = Flaky(), tmp_path / "answers.jsonl"
    recording = RecordingGraph(inner, path)
    assert list(recording.references("W1", 5)) == []
    assert [c.title for c in recording.references("W1", 5)] == ["late"]
    assert [c.title for c in FixtureGraph(path).references("W1", 5)] == ["late"]


def test_saving_an_answer_appends_and_leaves_earlier_ones_untouched(tmp_path):
    path = tmp_path / "answers.jsonl"
    recording = RecordingGraph(_Inner(), path)
    list(recording.references("W1", 5))
    before = path.read_bytes()
    list(recording.references("W2", 5))
    assert path.read_bytes().startswith(before) and len(path.read_bytes()) > len(before)
