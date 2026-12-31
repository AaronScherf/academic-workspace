import json

import pytest

from discovery.discover_journal_articles import identity
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.funnel import Funnel
from discovery.discover_journal_articles.http_utils import FetchError
from discovery.discover_journal_articles.relevance import ScoredCandidate
from discovery.snowball.chase import Chaser, ChaseConfig, accept_above, load_state
from discovery.snowball.roundlog import load_records
from discovery.snowball.stopping import RuleResult


def _c(n, title=None):
    return Candidate(title=title or f"good paper {n}", openalex_id=f"W{n}", source="fake")


class FakeGraph:
    name = "fake"
    has_citation_graph = True

    def __init__(self, refs=None, cites=None, fail=(), quota_on=None):
        self.refs, self.cites, self.fail, self.quota_on = refs or {}, cites or {}, set(fail), quota_on
        self.asked = []
        self.calls = 0

    def _serve(self, table, pid):
        self.asked.append(pid)
        self.calls += 1
        if pid in self.fail:
            raise RuntimeError(f"graph exploded for {pid} at https://x.org/?mailto=me@example.org")
        if pid == self.quota_on:
            raise FetchError("too many requests", status_code=429)
        return iter(table.get(pid, []))

    def references(self, paper_id, limit):
        return self._serve(self.refs, paper_id)

    def citations(self, paper_id, limit):
        return self._serve(self.cites, paper_id)


def _score(candidates):
    for cand in candidates:
        good = cand.title.startswith("good")
        yield ScoredCandidate(cand, 0.9 if good else 0.1, "title" if "titleonly" in cand.title else "abstract")


def _chaser(tmp_path, graph, direction="backward", manifest=None, run_id="run1", funnel=None, **config):
    pairs = [(graph, "references")] if direction == "backward" else (
        [(graph, "citations")] if direction == "forward" else [(graph, "references"), (graph, "citations")])
    cfg = ChaseConfig(direction=direction, review_first_round=False, **config)
    return Chaser(pairs, _score, cfg, tmp_path, manifest if manifest is not None else {}, run_id, funnel=funnel)


def _titles(result):
    return sorted(s.candidate.title for s in result.scored)


def test_round_scores_only_unseen_candidates(tmp_path):
    manifest = {}
    identity.record_relevant(manifest, _c(2), 0.9, "abstract")
    graph = FakeGraph(refs={"W1": [_c(2), _c(3)]})
    chaser = _chaser(tmp_path, graph, manifest=manifest)
    result = chaser.run_round([_c(1)], 1, accept_above(0.5))
    assert _titles(result) == ["good paper 3"]
    assert result.already_seen == 1


def test_candidate_from_two_seeds_and_two_directions_is_scored_once(tmp_path):
    graph = FakeGraph(refs={"W1": [_c(9)], "W2": [_c(9)]}, cites={"W1": [_c(9)]})
    chaser = _chaser(tmp_path, graph, direction="both")
    result = chaser.run_round([_c(1), _c(2)], 1, accept_above(0.5))
    assert _titles(result) == ["good paper 9"]
    assert sorted(result.found_by["W9"]) == ["citations:W1", "references:W1", "references:W2"]
    batches = [r for r in load_records(tmp_path) if r["kind"] == "batch"]
    assert sum(b["new_included"] for b in batches) == 1


def test_next_round_seeds_are_only_last_rounds_accepted(tmp_path):
    graph = FakeGraph(refs={"W1": [_c(2), _c(3, "bad paper 3")], "W2": [_c(4)]})
    chaser = _chaser(tmp_path, graph, max_rounds=2)
    assert chaser.run([_c(1)]) == "max_rounds"
    assert graph.asked == ["W1", "W2"]  # round 2 asked only about the accepted paper, not the rejected one


def test_first_round_awaits_review_and_nothing_is_accepted_automatically(tmp_path):
    manifest = {}
    graph = FakeGraph(refs={"W1": [_c(2), _c(3)], "W2": [_c(4)]})
    chaser = Chaser([(graph, "references")], _score, ChaseConfig(direction="backward", max_rounds=2),
                    tmp_path, manifest, "run1")
    assert chaser.run([_c(1)]) == "awaiting_review"
    assert not [e for e in manifest.values() if e.get("status") == "relevant"]
    state = load_state(tmp_path, "run1")
    assert sorted(item["key"] for item in state["pending"]) == ["W2", "W3"]
    resumed = Chaser([(graph, "references")], _score, ChaseConfig(direction="backward", max_rounds=2),
                     tmp_path, manifest, "run1")
    assert resumed.resume(["W2"]) == "max_rounds"
    relevant = sorted(k for k, e in manifest.items() if e.get("status") == "relevant")
    assert relevant == ["W2", "W4"]  # W2 by hand, then W4 (a reference of W2) automatically in round 2
    assert graph.asked == ["W1", "W2"]


def test_round_with_nothing_new_stops_exhausted(tmp_path):
    graph = FakeGraph(refs={})
    chaser = _chaser(tmp_path, graph, max_rounds=5)
    assert chaser.run([_c(1)]) == "exhausted"
    rounds = [r for r in load_records(tmp_path) if r["kind"] == "round"]
    assert len(rounds) == 1 and rounds[0]["stop_reason"] == "exhausted"


def test_seed_without_an_identifier_is_skipped_not_fatal(tmp_path):
    graph = FakeGraph(refs={"W2": [_c(5)]})
    chaser = _chaser(tmp_path, graph)
    result = chaser.run_round([Candidate(title="no id"), _c(2)], 1, accept_above(0.5))
    assert _titles(result) == ["good paper 5"]


def test_graph_error_for_one_seed_is_logged_and_round_continues(tmp_path):
    graph = FakeGraph(refs={"W2": [_c(5)]}, fail={"W1"})
    funnel = Funnel("run1", None)
    chaser = _chaser(tmp_path, graph, funnel=funnel)
    result = chaser.run_round([_c(1), _c(2)], 1, accept_above(0.5))
    assert _titles(result) == ["good paper 5"]
    (failure,) = funnel.record()["failures"]
    assert failure["source"] == "fake" and "me@example.org" not in failure["reason"]


def test_quota_error_mid_round_logs_partial_round_and_rerun_does_not_double_count(tmp_path):
    manifest = {}
    graph = FakeGraph(refs={"W1": [_c(11)], "W2": [_c(12)], "W3": [_c(13)]}, quota_on="W3")
    chaser = _chaser(tmp_path, graph, manifest=manifest)
    result = chaser.run_round([_c(1), _c(2), _c(3)], 1, accept_above(0.5))
    assert result.stop_reason == "quota"
    assert _titles(result) == ["good paper 11", "good paper 12"]
    rounds = [r for r in load_records(tmp_path) if r["kind"] == "round"]
    assert rounds[0]["stop_reason"] == "quota"
    rerun = _chaser(tmp_path, FakeGraph(refs={"W1": [_c(11)], "W2": [_c(12)], "W3": [_c(13)]}), manifest=manifest,
                    run_id="run2")
    again = rerun.run_round([_c(1), _c(2), _c(3)], 1, accept_above(0.5))
    assert _titles(again) == ["good paper 13"]
    assert again.already_seen == 2
    assert sum(1 for e in manifest.values() if e.get("status") == "relevant") == 3


def test_caps_stop_run_and_log_reason(tmp_path):
    graph = FakeGraph(refs={"W1": [_c(2)], "W2": [_c(3)], "W3": [_c(4)]})
    chaser = _chaser(tmp_path, graph, max_rounds=1)
    assert chaser.run([_c(1)]) == "max_rounds"
    assert graph.asked == ["W1"]


def test_rules_advisory_by_default_and_halt_when_configured(tmp_path):
    def always_stop(log):
        return RuleResult("always", True, "test rule", {})

    def chain():
        return FakeGraph(refs={"W1": [_c(2)], "W2": [_c(3)], "W3": [_c(4)]})

    advisory = _chaser(tmp_path, chain(), max_rounds=3, rules=[always_stop])
    assert advisory.run([_c(1)]) == "max_rounds"
    decisions = [r for r in load_records(tmp_path) if r["kind"] == "decision"]
    assert len(decisions) == 3 and all(d["stop"] and not d["halted"] for d in decisions)

    halting_dir = tmp_path / "halt"
    halting = _chaser(halting_dir, chain(), max_rounds=3, rules=[always_stop], halt_on_stop=True)
    assert halting.run([_c(1)]) == "rule: always"
    assert [r["halted"] for r in load_records(halting_dir) if r["kind"] == "decision"] == [True]


def test_titles_only_share_is_recorded_per_round(tmp_path):
    graph = FakeGraph(refs={"W1": [_c(2, "good titleonly 2"), _c(3), _c(4, "good titleonly 4")]})
    chaser = _chaser(tmp_path, graph, max_rounds=1)
    chaser.run([_c(1)])
    (record,) = [r for r in load_records(tmp_path) if r["kind"] == "round"]
    assert record["titles_only"] == 2 and record["examined"] == 3


def test_accepted_entries_carry_seed_and_direction(tmp_path):
    manifest = {}
    graph = FakeGraph(refs={"W1": [_c(2)]})
    chaser = _chaser(tmp_path, graph, manifest=manifest)
    chaser.run_round([_c(1)], 1, accept_above(0.5))
    entry = manifest["W2"]
    assert entry["cites_seed"] == ["W1"] and entry["chase_direction"] == "backward"
    assert entry["status"] == "relevant"


def test_batches_split_by_batch_size(tmp_path):
    graph = FakeGraph(refs={"W1": [_c(n) for n in range(10, 17)]})
    chaser = _chaser(tmp_path, graph, batch_size=3, max_rounds=1)
    chaser.run([_c(1)])
    batches = [r for r in load_records(tmp_path) if r["kind"] == "batch"]
    assert [b["examined"] for b in batches] == [3, 3, 1]
    assert [b["index"] for b in batches] == [0, 1, 2]


def test_round_writes_a_sample_of_accepted_and_just_below_threshold(tmp_path):
    refs = [_c(n) for n in range(10, 15)] + [_c(n, f"bad paper {n}") for n in range(20, 25)]
    chaser = _chaser(tmp_path, FakeGraph(refs={"W1": refs}), sample_size=2, max_rounds=1)
    chaser.run([_c(1)])
    sample = json.loads((tmp_path / ".discovery" / "snowball" / "run1" / "round-1-sample.json").read_text())
    assert len(sample["accepted"]) == 2 and len(sample["just_below"]) == 2
    assert all(i["score"] >= 0.5 for i in sample["accepted"])
    assert all(i["score"] < 0.5 for i in sample["just_below"])
    assert {"key", "title", "score", "scored_from"} <= set(sample["accepted"][0])


def test_max_calls_stops_mid_round_and_keeps_the_unasked_seeds(tmp_path):
    graph = FakeGraph(refs={"W1": [_c(11)], "W2": [_c(12)], "W3": [_c(13)]})
    chaser = _chaser(tmp_path, graph, max_calls=2)
    assert chaser.run([_c(1), _c(2), _c(3)]) == "max_calls"
    assert graph.asked == ["W1", "W2"]
    state = load_state(tmp_path, "run1")
    assert state["phase"] == "ready" and state["next_round"] == 1
    assert [c["openalex_id"] for c in state["next_seeds"]] == ["W3"]


def test_continue_after_quota_asks_the_unasked_seeds_and_carries_the_accepted(tmp_path):
    manifest = {}
    first = FakeGraph(refs={"W1": [_c(11)], "W2": [_c(12)], "W3": [_c(13)]}, quota_on="W3")
    assert _chaser(tmp_path, first, manifest=manifest, max_rounds=2).run([_c(1), _c(2), _c(3)]) == "quota"
    second = FakeGraph(refs={"W3": [_c(13)], "W11": [_c(21)], "W12": [_c(22)], "W13": [_c(23)]})
    again = _chaser(tmp_path, second, manifest=manifest, max_rounds=2)
    assert again.continue_run() == "max_rounds"
    assert second.asked == ["W3", "W11", "W12", "W13"]  # the unasked seed, then every accepted paper so far
    relevant = sorted(k for k, e in manifest.items() if e.get("status") == "relevant")
    assert relevant == ["W11", "W12", "W13", "W21", "W22", "W23"]


def test_a_second_resume_is_refused_and_repeats_nothing(tmp_path):
    manifest, graph = {}, FakeGraph(refs={"W1": [_c(2), _c(3)], "W2": [_c(4)]})

    def make():
        return Chaser([(graph, "references")], _score, ChaseConfig(direction="backward", max_rounds=2),
                      tmp_path, manifest, "run1")

    assert make().run([_c(1)]) == "awaiting_review"
    assert make().resume(["W2"]) == "max_rounds"
    before = len(load_records(tmp_path))
    with pytest.raises(ValueError):
        make().resume(["W2", "W3"])
    assert len(load_records(tmp_path)) == before


def test_continue_needs_a_ready_state(tmp_path):
    graph = FakeGraph(refs={"W1": [_c(2)]})
    chaser = Chaser([(graph, "references")], _score, ChaseConfig(direction="backward"), tmp_path, {}, "run1")
    assert chaser.run([_c(1)]) == "awaiting_review"
    with pytest.raises(ValueError):
        chaser.continue_run()


def test_batch_index_continues_across_a_restart(tmp_path):
    manifest, graph = {}, FakeGraph(refs={"W1": [_c(2)], "W2": [_c(4)]})

    def make():
        return Chaser([(graph, "references")], _score, ChaseConfig(direction="backward", max_rounds=2),
                      tmp_path, manifest, "run1")

    make().run([_c(1)])
    make().resume(["W2"])
    indexes = [r["index"] for r in load_records(tmp_path) if r["kind"] == "batch"]
    assert indexes == sorted(set(indexes)) and len(indexes) == 2


def test_batch_records_keep_below_threshold_candidates_with_their_scores(tmp_path):
    graph = FakeGraph(refs={"W1": [_c(2), _c(3, "bad paper 3")]})
    _chaser(tmp_path, graph, max_rounds=1).run([_c(1)])
    (batch,) = [r for r in load_records(tmp_path) if r["kind"] == "batch"]
    scored = {s["key"]: s for s in batch["scored"]}
    assert scored["W3"]["score"] == 0.1 and scored["W3"]["found_by"] == ["references:W1"]
    assert scored["W2"]["score"] == 0.9
    assert batch["included_ids"] == ["W2"]


def test_a_legacy_string_cites_seed_is_kept_whole(tmp_path):
    manifest = {}
    chaser = _chaser(tmp_path, FakeGraph(refs={"W1": [_c(7)]}), manifest=manifest)
    result = chaser._score_round([_c(1)], 1)
    identity.record_relevant(manifest, _c(7), 0.9, "abstract")  # recorded meanwhile, e.g. by the older snowball propose
    manifest["W7"]["cites_seed"] = "10.1/legacy"
    chaser._finish_round(result, result.scored, "auto")
    assert manifest["W7"]["cites_seed"] == ["10.1/legacy", "W1"]


def test_warnings_are_ascii_safe(tmp_path, capsys):
    chaser = _chaser(tmp_path, FakeGraph())
    chaser._failure("snowball", "seed 'Caf\u00e9 \u6f22\u5b57' had no identifier")
    out = capsys.readouterr().out
    assert out.isascii() and "Caf" in out
