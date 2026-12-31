import json

import pytest

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.manifest import load_manifest, manifest_path, save_manifest
from discovery.discover_journal_articles.relevance import ScoredCandidate
from discovery.discover_journal_articles.worklist import write_snowball_candidates_worklist
from discovery.snowball import cli, roundlog
from discovery.snowball.stopping import Batch


def _parse(*argv):
    return cli.build_parser().parse_args(["run", "--relevance-prompt", "x", *argv])


def test_run_parses_direction_rounds_and_rules():
    args = _parse("--direction", "backward", "--rounds", "2", "--stop-rule", "no_new", "--stop-rule", "round_yield",
                  "--halt-on-stop", "--seed-doi", "10.1/a")
    config = cli.config_from_args(args)
    assert (config.direction, config.max_rounds, config.halt_on_stop) == ("backward", 2, True)
    log = [Batch(index=0, examined=50, new_included=0), Batch(index=1, examined=50, new_included=0)]
    assert [rule(log).rule for rule in config.rules] == ["no_new_in_k_batches", "round_yield_below"]
    assert all(rule(log).numbers["defaults"] == "UNTESTED_DRAFT" for rule in config.rules)
    assert config.review_first_round is True


def test_run_refuses_to_start_without_a_relevance_prompt():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["run", "--direction", "both"])


def test_unknown_stop_rule_is_refused():
    with pytest.raises(SystemExit):
        _parse("--stop-rule", "vibes")


def _manifest(n=10):
    return {f"10.1/p{i}": {"status": "fetched", "title": f"Paper {i}"} for i in range(n)} | {
        "10.1/other": {"status": "proposed", "title": "Not a seed"}}


def test_seed_sample_is_reproducible_for_a_random_seed():
    first = cli.select_seeds(_manifest(), [], 3, 7)
    again = cli.select_seeds(_manifest(), [], 3, 7)
    assert [c.doi for c in first] == [c.doi for c in again] and len(first) == 3
    assert "10.1/other" not in {c.doi for c in cli.select_seeds(_manifest(), [], None, None)}
    assert len(cli.select_seeds(_manifest(), [], 50, 1)) == 10
    assert [c.doi for c in cli.select_seeds(_manifest(), ["10.1/z"], None, None)] == ["10.1/z"]
    assert {c.doi for c in cli.select_seeds(_manifest(), [], 3, 7)} != {c.doi for c in cli.select_seeds(_manifest(), [], 3, 8)}


def test_report_lists_per_seed_yield_and_each_rules_numbers(tmp_path):
    roundlog.append_record(tmp_path, {"kind": "round", "run_id": "r", "round": 1, "direction": "both",
                                      "seeds": ["W1", "W2"], "examined": 40, "new": 40, "already_seen": 5,
                                      "accepted": 6, "accepted_by": "hand", "titles_only": 10,
                                      "per_seed_accepted": {"W1": 5, "W2": 1}, "stop_reason": None})
    roundlog.append_record(tmp_path, {"kind": "decision", "run_id": "r", "round": 1, "stop": False, "advisory": True,
                                      "halted": False, "results": [{"rule": "round_yield_below", "stop": False,
                                      "reason": "yield 0.150", "refused": False, "numbers": {"yield": 0.15}}]})
    text = cli.format_report(tmp_path, "r")
    assert "W1: 5" in text and "W2: 1" in text
    assert "round_yield_below" in text and "yield 0.150" in text
    assert "already known: 5" in text


def test_cites_seed_is_a_list_and_old_string_entries_still_read(tmp_path):
    manifest = {
        "10.1/new": {"status": "proposed", "title": "New", "doi_url": "https://doi.org/10.1/new",
                     "cites_seed": ["W1", "W2"], "relevance_score": 0.7},
        "10.1/old": {"status": "proposed", "title": "Old", "doi_url": "https://doi.org/10.1/old",
                     "cites_seed": "10.1/seed", "relevance_score": 0.6},
    }
    text = write_snowball_candidates_worklist(manifest, tmp_path).read_text(encoding="utf-8")
    assert "Cites: W1, W2" in text and "Cites: 10.1/seed" in text


def test_run_then_resume_end_to_end_with_a_fake_graph(tmp_path, monkeypatch, capsys):
    seed = {"10.1/seed": {"status": "fetched", "title": "Seed", "doi_url": "https://doi.org/10.1/seed"}}
    save_manifest(manifest_path(tmp_path), seed)

    class Graph:
        name = "fake"
        has_citation_graph = True
        calls = 0

        def references(self, paper_id, limit):
            return iter([Candidate(title="good A", openalex_id="W10", source="fake"),
                         Candidate(title="good B", openalex_id="W11", source="fake")])

    monkeypatch.setattr(cli, "_make_graphs", lambda args: [Graph()])
    monkeypatch.setattr(cli, "_make_score_fn", lambda args: (lambda cands: (ScoredCandidate(c, 0.9, "abstract") for c in cands)))
    code = cli.main(["run", "--articles-dir", str(tmp_path), "--relevance-prompt", "x", "--direction", "backward",
                     "--rounds", "1", "--run-id", "r1"])
    assert code == 0
    assert "awaiting_review" in capsys.readouterr().out
    assert (tmp_path / ".discovery" / "snowball" / "r1" / "review.json").exists()
    assert not [e for e in load_manifest(manifest_path(tmp_path)).values() if e.get("status") == "relevant"]

    decisions = tmp_path / "decisions.json"
    decisions.write_text(json.dumps({"W10": "accept", "W11": "offtopic"}), encoding="utf-8")
    assert cli.main(["resume", "--articles-dir", str(tmp_path), "--run-id", "r1", "--decisions-file", str(decisions)]) == 0
    manifest = load_manifest(manifest_path(tmp_path))
    assert [k for k, e in manifest.items() if e.get("status") == "relevant"] == ["W10"]
    assert (tmp_path / ".discovery" / "snowball" / "r1" / "labels.jsonl").exists()


def _fakes(monkeypatch, graph):
    monkeypatch.setattr(cli, "_make_graphs", lambda args: [graph])
    monkeypatch.setattr(cli, "_make_score_fn",
                        lambda args: (lambda cands: (ScoredCandidate(c, 0.9, "abstract") for c in cands)))


class _Quota:
    name = "fake"
    has_citation_graph = True
    calls = 0

    def references(self, paper_id, limit):
        from discovery.discover_journal_articles.http_utils import FetchError

        raise FetchError("slow down", status_code=429)


class _Fine(_Quota):
    def references(self, paper_id, limit):
        return iter([Candidate(title="good A", openalex_id="W10", source="fake")])


def test_the_state_file_never_holds_the_mailto_address(tmp_path, monkeypatch):
    save_manifest(manifest_path(tmp_path), {"10.1/seed": {"status": "fetched", "title": "Seed"}})
    _fakes(monkeypatch, _Fine())
    cli.main(["run", "--articles-dir", str(tmp_path), "--relevance-prompt", "x", "--direction", "backward",
              "--mailto", "someone@example.org", "--run-id", "r1"])
    state_text = (tmp_path / ".discovery" / "snowball" / "r1.json").read_text(encoding="ascii")
    assert "someone@example.org" not in state_text and '"args"' in state_text


def test_skip_review_is_not_offered():
    with pytest.raises(SystemExit):
        _parse("--skip-review")


def test_a_quota_stop_can_be_continued_from_the_command_line(tmp_path, monkeypatch, capsys):
    save_manifest(manifest_path(tmp_path), {"10.1/seed": {"status": "fetched", "title": "Seed"}})
    _fakes(monkeypatch, _Quota())
    assert cli.main(["run", "--articles-dir", str(tmp_path), "--relevance-prompt", "x", "--direction", "backward",
                     "--run-id", "r1"]) == 0
    assert "quota" in capsys.readouterr().out
    _fakes(monkeypatch, _Fine())
    assert cli.main(["continue", "--articles-dir", str(tmp_path), "--run-id", "r1"]) == 0
    assert "awaiting_review" in capsys.readouterr().out


def test_a_decisions_file_saved_with_a_bom_is_read(tmp_path, monkeypatch):
    save_manifest(manifest_path(tmp_path), {"10.1/seed": {"status": "fetched", "title": "Seed"}})
    _fakes(monkeypatch, _Fine())
    cli.main(["run", "--articles-dir", str(tmp_path), "--relevance-prompt", "x", "--direction", "backward",
              "--rounds", "1", "--run-id", "r1"])
    answers = tmp_path / "answers.json"
    answers.write_bytes(b"\xef\xbb\xbf" + json.dumps({"W10": "accept"}).encode("ascii"))
    assert cli.main(["resume", "--articles-dir", str(tmp_path), "--run-id", "r1", "--decisions-file", str(answers)]) == 0
