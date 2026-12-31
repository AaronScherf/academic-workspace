import unittest
import argparse
from unittest.mock import MagicMock, patch

import pytest

from discovery.discover_journal_articles.access import AccessResult
from discovery.discover_journal_articles.discover import run
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles import funnel
from discovery.discover_journal_articles.funnel import STAGES, Funnel, format_report, load_runs
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.relevance import ScoredCandidate, select_relevant_works

D = "discovery.discover_journal_articles.discover"


def _funnel(run_id="r1"):
    return Funnel(run_id, Query(topics=["cash"], relevance_prompt="savings"), model="m", threshold=0.5)


def _record(**counts_by_source):
    funnel = _funnel()
    for source, counts in counts_by_source.items():
        for stage, n in counts.items():
            funnel.count(source, stage, n)
    return funnel.record()


def test_count_accumulates_per_source_and_stage():
    funnel = _funnel()
    funnel.count("openalex", "found")
    funnel.count("openalex", "found", 2)
    funnel.count("openalex", "new")
    funnel.count("file", "found", 5)
    assert funnel.record()["counts"] == {"openalex": {"found": 3, "new": 1}, "file": {"found": 5}}


def test_unknown_stage_raises():
    with pytest.raises(ValueError):
        _funnel().count("openalex", "downloaded")
    assert "fetched" in STAGES


def test_write_appends_one_line_and_load_runs_reads_all(tmp_path):
    first = _funnel("r1")
    first.count("openalex", "found", 2)
    first.skipped("openalex", "seed")
    first.failure("file", "OSError: gone")
    path = first.write(tmp_path)
    assert path == tmp_path / ".discovery" / "runs.jsonl"
    before = path.read_bytes()
    _funnel("r2").write(tmp_path)

    assert path.read_bytes().startswith(before)
    assert path.read_bytes().count(b"\n") == 2
    runs = load_runs(tmp_path)
    assert [r["run_id"] for r in runs] == ["r1", "r2"]
    assert runs[0]["query"]["topics"] == ["cash"]
    assert (runs[0]["model"], runs[0]["threshold"]) == ("m", 0.5)
    assert runs[0]["date"]
    assert runs[0]["skipped"] == [{"source": "openalex", "part": "seed"}]
    assert runs[0]["failures"] == [{"source": "file", "reason": "OSError: gone"}]


def test_load_runs_skips_a_cut_off_line_and_the_next_append_survives_it(tmp_path, capsys):
    path = _funnel("r1").write(tmp_path)
    with path.open("ab") as f:
        f.write(b'{"run_id": "cut \xc3')  # a write that died part way, no newline
    _funnel("r2").write(tmp_path)

    assert [r["run_id"] for r in load_runs(tmp_path)] == ["r1", "r2"]
    assert "WARNING" in capsys.readouterr().out


def test_load_runs_without_a_log_is_empty(tmp_path):
    assert load_runs(tmp_path) == []


def test_report_without_acquire_stages_omits_those_columns():
    report = format_report([_record(openalex={"found": 10, "new": 8, "scored": 8, "relevant": 2})])
    for stage in ("found", "new", "scored", "relevant"):
        assert stage in report
    for stage in ("fetch_attempted", "fetched", "needs_manual", "failed", "identity"):
        assert stage not in report
    assert "8 (80%)" in report and "2 (25%)" in report
    assert "FLAG" not in report


def test_report_flags_source_with_low_fetch_share():
    report = format_report([_record(
        weak={"relevant": 4, "fetched": 1, "needs_manual": 3},
        half={"relevant": 4, "fetched": 2, "needs_manual": 2},
        none={"relevant": 2, "needs_manual": 2},
    )])
    flags = [line for line in report.splitlines() if line.startswith("FLAG")]
    assert [line.split()[1] for line in flags] == ["weak:", "none:"]
    # needs_manual is an outcome beside fetched, so both are shares of relevant
    assert "1 (25%)" in report and "3 (75%)" in report


def test_report_lists_skipped_parts_and_failures():
    funnel = _funnel()
    funnel.skipped("file", "author")
    funnel.failure("openalex", "HTTPError: 500")
    report = format_report([funnel.record()])
    assert "file" in report and "author" in report and "HTTPError: 500" in report


def test_below_threshold_candidates_are_recorded_with_scores(tmp_path):
    funnel = _funnel()
    funnel.below_threshold("openalex", "10.1/a", "Low", 0.2)
    funnel.below_threshold("openalex", "W2", "Unscorable", None)
    funnel.write(tmp_path)
    assert load_runs(tmp_path)[0]["below_threshold"] == [
        {"source": "openalex", "key": "10.1/a", "title": "Low", "score": 0.2},
        {"source": "openalex", "key": "W2", "title": "Unscorable", "score": None},
    ]


def _work(idx, title):
    return Work(openalex_id=f"W{idx}", doi=f"10.1/{idx}", title=title, authors=[], year=2024, abstract=None)


def test_select_relevant_works_records_rejected_works_in_the_funnel():
    funnel = _funnel()
    with patch("discovery.discover_journal_articles.relevance.embed_text", return_value=[1.0]), \
         patch("discovery.discover_journal_articles.relevance.score_work",
               side_effect=[(0.9, "title"), (0.1, "title"), (None, None)]):
        select_relevant_works(
            [_work(1, "a"), _work(2, "b"), _work(3, "c")], MagicMock(), "p", 0.5, 100, 100, funnel=funnel,
        )
    assert [(b["source"], b["key"], b["score"]) for b in funnel.record()["below_threshold"]] == [
        ("openalex", "10.1/2", 0.1), ("openalex", "10.1/3", None),
    ]


def _fake_model(on_topic):
    model = MagicMock()

    def encode(text, normalize_embeddings=True):
        encoded = MagicMock()
        encoded.tolist.return_value = [1.0, 0.0] if text in on_topic else [0.0, 1.0]
        return encoded

    model.encode.side_effect = encode
    return model


def test_run_appends_its_funnel_to_the_log(tmp_path):
    works = [_work(1, "Kept"), _work(2, "Dropped"), _work(3, "Manual")]

    args = argparse.Namespace(
        faculty=[], topic=["cash"], relevance_prompt="savings", relevance_threshold=0.5, batch_size=25,
        max_results=100, max_examined=300, zotero=False, time_budget_seconds=None,
        articles_dir=str(tmp_path), mailto="me@example.com",
    )
    with patch(f"{D}.load_relevance_model", return_value=_fake_model({"savings", "Kept", "Manual"})), \
         patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter(works)), \
         patch("discovery.discover_journal_articles.acquire.load_topic_index", side_effect=OSError("offline")), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text", side_effect=[
             AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access"),
             AccessResult(status="needs_manual"),
         ]):
        counts = run(args)

    assert set(counts) == {"retrieved", "examined", "accepted", "already_seen", "fetched", "needs_manual",
                           "stopped_reason", "fetched_paths", "carried_over"}
    [record] = load_runs(tmp_path)
    assert record["counts"] == {"openalex": {
        "found": 3, "new": 3, "scored": 3, "relevant": 2, "identity_unchecked": 2,
        "fetch_attempted": 2, "fetched": 1, "needs_manual": 1,
    }}
    assert record["query"]["topics"] == ["cash"] and record["query"]["relevance_prompt"] == "savings"
    assert record["model"] == "all-MiniLM-L6-v2" and record["threshold"] == 0.5
    assert record["below_threshold"] == [
        {"source": "openalex", "key": "10.1/2", "title": "Dropped", "score": 0.0},
    ]


def test_report_marks_a_stopped_run_as_partial_and_does_not_flag_it():
    stopped = _funnel("r1")
    stopped.count("openalex", "relevant", 10)
    stopped.count("openalex", "fetched", 1)
    stopped.stopped_reason = "time_budget_exhausted"
    record = stopped.record()
    assert record["stopped_reason"] == "time_budget_exhausted"

    report = format_report([record])
    assert "time_budget_exhausted" in report and "partial" in report
    assert "FLAG" not in report

    # A complete run beside it is still judged, on its own counts.
    complete = _record(openalex={"relevant": 4, "fetched": 1})
    assert "FLAG openalex: fetched 1 of 4 relevant (25%)" in format_report([record, complete])


def test_report_prints_zero_for_a_stage_another_source_reached():
    report = format_report([_record(a={"relevant": 2, "fetched": 2}, b={"relevant": 2, "needs_manual": 2})])
    rows = {line.split()[0]: line for line in report.splitlines()}
    assert "-" not in rows["a"] + rows["b"]
    assert "0 (0%)" in rows["a"] and "0 (0%)" in rows["b"]


def _args(tmp_path, **overrides):
    values = dict(
        faculty=[], topic=["cash"], relevance_prompt="savings", relevance_threshold=0.5, batch_size=25,
        max_results=100, max_examined=300, zotero=False, time_budget_seconds=None,
        articles_dir=str(tmp_path), mailto="me@example.com",
    )
    values.update(overrides)
    return argparse.Namespace(**values)


def test_run_logs_why_it_stopped_early(tmp_path):
    with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
         patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([])), \
         patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=_work(1, "a"), score=0.9)], 0)), \
         patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]):
        run(_args(tmp_path, time_budget_seconds=1))

    [record] = load_runs(tmp_path)
    assert record["stopped_reason"] == "time_budget_exhausted"


def test_run_counts_works_the_reference_gate_holds(tmp_path):
    held = MagicMock(fetch=False, outcome="reference_defect")
    with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
         patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([])), \
         patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=_work(1, "a"), score=0.9)], 0)), \
         patch(f"{D}.make_client", return_value=MagicMock()), \
         patch("discovery.discover_journal_articles.identity.decide", return_value=held):
        run(_args(tmp_path, check_references=True))

    [record] = load_runs(tmp_path)
    assert record["counts"]["openalex"]["identity_held"] == 1
    assert record["stopped_reason"] is None


def test_a_ceiling_and_duplicates_are_reported_and_do_not_hide_a_low_fetch_share():
    funnel = _funnel()
    funnel.count("weak", "relevant", 4)
    funnel.count("weak", "fetched", 1)
    funnel.ceiling_reached = "max_results"
    funnel.duplicate("weak", "10.1/b", "A title", "10.1/a")
    report = format_report([funnel.record()])
    assert "max_results" in report and "FLAG weak" in report and "Stopped early" not in report
    assert "Duplicates dropped: 1" in report


def test_old_records_without_the_new_fields_still_report():
    record = _funnel().record()
    del record["ceiling_reached"], record["duplicates"]
    assert "Duplicates" not in format_report([record])


class TestScrubAppname(unittest.TestCase):
    def test_redacts_the_appname_in_a_connection_error(self):
        text = "Max retries exceeded with url: /v2/reports?appname=my-app-x7 (Caused by NewConnectionError)"
        self.assertEqual(funnel.scrub(text),
                         "Max retries exceeded with url: /v2/reports?appname=REDACTED (Caused by NewConnectionError)")
