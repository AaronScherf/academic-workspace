import argparse
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from discovery.discover_journal_articles.access import AccessResult
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.relevance import ScoredWork
from discovery.discover_journal_articles.snowball import (
    confirm, confirm_summary, iter_seed_openalex_ids, iter_snowball_candidates, propose,
)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fails any test that tries to reach the network, even where the code swallows the error."""
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield
    assert not attempts, f"live network call attempted: {attempts}"


def _work(idx, doi=None, openalex_id=None):
    return Work(
        openalex_id=openalex_id or f"https://openalex.org/W{idx}", doi=doi, title=f"Paper {idx}",
        authors=[], year=2024, abstract="x",
    )


class TestIterSeedOpenalexIds(unittest.TestCase):
    @patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
    def test_yields_pairs_for_fetched_and_downloaded_entries(self, mock_resolve):
        manifest = {
            "10.1/fetched": {"status": "fetched"},
            "10.1/downloaded": {"status": "downloaded"},
            "10.1/manual": {"status": "needs_manual"},
        }
        mock_resolve.side_effect = lambda doi, mailto: _work(1, doi=doi, openalex_id=f"https://openalex.org/{doi}")

        pairs = list(iter_seed_openalex_ids(manifest, "me@example.com"))

        self.assertEqual(
            sorted(pairs),
            sorted([
                ("10.1/fetched", "https://openalex.org/10.1/fetched"),
                ("10.1/downloaded", "https://openalex.org/10.1/downloaded"),
            ]),
        )

    @patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
    def test_skips_seed_that_fails_to_resolve(self, mock_resolve):
        manifest = {"10.1/broken": {"status": "fetched"}}
        mock_resolve.return_value = None

        pairs = list(iter_seed_openalex_ids(manifest, "me@example.com"))

        self.assertEqual(pairs, [])

    @patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
    def test_seed_doi_override_bypasses_manifest_scan(self, mock_resolve):
        manifest = {"10.1/ignored": {"status": "fetched"}}
        mock_resolve.return_value = _work(1, doi="10.1/explicit", openalex_id="https://openalex.org/W1")

        pairs = list(iter_seed_openalex_ids(manifest, "me@example.com", seed_dois=["10.1/explicit"]))

        self.assertEqual(pairs, [("10.1/explicit", "https://openalex.org/W1")])

    def test_non_doi_manifest_key_used_directly_as_openalex_id(self):
        manifest = {"https://openalex.org/W9": {"status": "fetched"}}
        pairs = list(iter_seed_openalex_ids(manifest, "me@example.com"))
        self.assertEqual(pairs, [("https://openalex.org/W9", "https://openalex.org/W9")])


class TestIterSnowballCandidates(unittest.TestCase):
    @patch("discovery.discover_journal_articles.discovery.iter_citing_works")
    @patch("discovery.discover_journal_articles.snowball.iter_seed_openalex_ids")
    def test_chains_seeds_and_populates_seed_map(self, mock_seeds, mock_citing):
        mock_seeds.return_value = iter([("10.1/seed-a", "W1"), ("10.1/seed-b", "W2")])
        mock_citing.side_effect = lambda openalex_id, mailto, batch_size: iter(
            [_work(1, doi="10.1/citer-a")] if openalex_id == "W1" else [_work(2, doi="10.1/citer-b")]
        )
        manifest = {}
        counts = {"already_seen": 0}
        seed_map = {}

        candidates = list(iter_snowball_candidates(manifest, "me@example.com", 25, counts, seed_map))

        self.assertEqual(sorted(w.doi for w in candidates), ["10.1/citer-a", "10.1/citer-b"])
        self.assertEqual(seed_map["10.1/citer-a"], "10.1/seed-a")
        self.assertEqual(seed_map["10.1/citer-b"], "10.1/seed-b")

    @patch("discovery.discover_journal_articles.discovery.iter_citing_works")
    @patch("discovery.discover_journal_articles.snowball.iter_seed_openalex_ids")
    def test_already_seen_candidates_filtered_and_counted(self, mock_seeds, mock_citing):
        mock_seeds.return_value = iter([("10.1/seed-a", "W1")])
        mock_citing.return_value = iter([_work(1, doi="10.1/already-seen")])
        manifest = {"10.1/already-seen": {"status": "fetched"}}
        counts = {"already_seen": 0}
        seed_map = {}

        candidates = list(iter_snowball_candidates(manifest, "me@example.com", 25, counts, seed_map))

        self.assertEqual(candidates, [])
        self.assertEqual(counts["already_seen"], 1)
        self.assertNotIn("10.1/already-seen", seed_map)


def _propose_args(**overrides):
    defaults = dict(
        relevance_prompt="climate", relevance_threshold=0.5, batch_size=25,
        max_results=50, max_examined=200, seed_doi=[],
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestPropose(unittest.TestCase):
    @patch("discovery.discover_journal_articles.snowball.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.snowball.iter_snowball_candidates")
    @patch("discovery.discover_journal_articles.snowball.select_relevant_works")
    def test_records_scored_candidates_as_proposed(self, mock_select, mock_candidates, mock_load_model):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(1, doi="10.1/citer")
            mock_candidates.return_value = iter([work])
            mock_select.return_value = ([ScoredWork(work=work, score=0.75)], 1)

            counts = propose(_propose_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["proposed"], 1)

            from discovery.discover_journal_articles.manifest import load_manifest, manifest_path
            manifest = load_manifest(manifest_path(tmp))
            entry = manifest["10.1/citer"]
            self.assertEqual(entry["status"], "proposed")
            self.assertEqual(entry["relevance_score"], 0.75)
            self.assertEqual(entry["scored_from"], "abstract")
            self.assertEqual(entry["title"], "Paper 1")
            self.assertIn("folder", entry)

    @patch("discovery.discover_journal_articles.snowball.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.snowball.iter_snowball_candidates")
    @patch("discovery.discover_journal_articles.snowball.select_relevant_works")
    def test_writes_worklist(self, mock_select, mock_candidates, mock_load_model):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(1, doi="10.1/citer")
            mock_candidates.return_value = iter([work])
            mock_select.return_value = ([ScoredWork(work=work, score=0.75)], 1)

            propose(_propose_args(articles_dir=tmp, mailto="me@example.com"))

            worklist = Path(tmp) / "snowball_candidates.md"
            self.assertTrue(worklist.exists())
            self.assertIn("Paper 1", worklist.read_text(encoding="utf-8"))

    @patch("discovery.discover_journal_articles.snowball.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.snowball.iter_snowball_candidates")
    @patch("discovery.discover_journal_articles.snowball.select_relevant_works")
    def test_records_cites_seed_from_seed_map(self, mock_select, mock_candidates, mock_load_model):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(1, doi="10.1/citer")

            def fake_candidates(manifest, mailto, batch_size, counts, seed_map, seed_dois=None):
                # Not a generator: a generator's body wouldn't run until
                # something iterates it, and the mocked select_relevant_works
                # below never does that (it returns a canned result without
                # touching its argument) -- so the seed_map write has to
                # happen eagerly, on call, to be visible to the assertion.
                seed_map["10.1/citer"] = "10.1/seed-paper"
                return iter([work])

            mock_candidates.side_effect = fake_candidates
            mock_select.return_value = ([ScoredWork(work=work, score=0.75)], 1)

            propose(_propose_args(articles_dir=tmp, mailto="me@example.com"))

            from discovery.discover_journal_articles.manifest import load_manifest, manifest_path
            manifest = load_manifest(manifest_path(tmp))
            self.assertEqual(manifest["10.1/citer"]["cites_seed"], "10.1/seed-paper")


class TestProposeCountsWithRealSelectRelevantWorks(unittest.TestCase):
    @patch("discovery.discover_journal_articles.snowball.load_relevance_model")
    @patch("discovery.discover_journal_articles.snowball.iter_snowball_candidates")
    def test_examined_and_accepted_reported_without_mocking_select_relevant_works(self, mock_candidates, mock_load_model):
        # Confirmed real (code review finding, 2026-10-15): select_relevant_works
        # has returned (scored, examined) since Task 4, but propose() still
        # did `scored = select_relevant_works(...)` and crashed with
        # AttributeError: 'list' object has no attribute 'work' on every
        # real run -- every existing propose() test mocked
        # select_relevant_works directly, so the mismatch was invisible to
        # the suite. This test runs the real function so a future
        # signature drift can't hide again.
        def encode(text, normalize_embeddings=True):
            encoded = MagicMock()
            vectors = {"climate": [1.0, 0.0], "on topic": [1.0, 0.0], "off topic": [0.0, 1.0]}
            encoded.tolist.return_value = vectors.get(text, [0.0, 0.0])
            return encoded

        model = MagicMock()
        model.encode.side_effect = encode
        mock_load_model.return_value = model

        on_topic_work = _work(1, doi="10.1/on-topic")
        on_topic_work.abstract = "on topic"
        off_topic_work = _work(2, doi="10.1/off-topic")
        off_topic_work.abstract = "off topic"
        mock_candidates.return_value = iter([on_topic_work, off_topic_work])

        with tempfile.TemporaryDirectory() as tmp:
            counts = propose(_propose_args(articles_dir=tmp, mailto="me@example.com", relevance_prompt="climate"))

        self.assertEqual(counts["examined"], 2)
        self.assertEqual(counts["accepted"], 1)
        self.assertEqual(counts["proposed"], 1)


def _confirm_args(**overrides):
    defaults = dict(core_api_key=None)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


class TestConfirm(unittest.TestCase):
    @patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_fetches_checked_proposed_entry(self, mock_resolve_full_text, mock_resolve_by_doi):
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, load_manifest, save_manifest, record_outcome
            from discovery.discover_journal_articles.worklist import write_snowball_candidates_worklist

            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/citer", "proposed", folder="business", metadata={
                "title": "A Candidate", "doi_url": "https://doi.org/10.1/citer", "relevance_score": 0.7,
            })
            save_manifest(path, manifest)
            worklist_path = write_snowball_candidates_worklist(manifest, tmp)
            worklist_path.write_text(
                worklist_path.read_text(encoding="utf-8").replace("- [ ] [A Candidate]", "- [x] [A Candidate]"),
                encoding="utf-8",
            )

            mock_resolve_by_doi.return_value = _work(1, doi="10.1/citer")
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")

            counts = confirm(_confirm_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["confirmed"], 1)
            self.assertEqual(counts["fetched"], 1)

            manifest = load_manifest(path)
            self.assertEqual(manifest["10.1/citer"]["status"], "fetched")
            pdfs = list((Path(tmp) / "business").glob("*.pdf"))
            self.assertEqual(len(pdfs), 1)

    @patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_unchecked_proposed_entry_left_untouched(self, mock_resolve_full_text, mock_resolve_by_doi):
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, load_manifest, save_manifest, record_outcome
            from discovery.discover_journal_articles.worklist import write_snowball_candidates_worklist

            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/citer", "proposed", folder="business", metadata={
                "title": "A Candidate", "doi_url": "https://doi.org/10.1/citer",
            })
            save_manifest(path, manifest)
            write_snowball_candidates_worklist(manifest, tmp)  # left unchecked

            counts = confirm(_confirm_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["confirmed"], 0)
            mock_resolve_full_text.assert_not_called()
            manifest = load_manifest(path)
            self.assertEqual(manifest["10.1/citer"]["status"], "proposed")

    @patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_confirmed_but_unfetchable_lands_in_needs_manual_worklist(self, mock_resolve_full_text, mock_resolve_by_doi):
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, load_manifest, save_manifest, record_outcome
            from discovery.discover_journal_articles.worklist import write_snowball_candidates_worklist

            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/citer", "proposed", folder="business", metadata={
                "title": "A Candidate", "doi_url": "https://doi.org/10.1/citer",
            })
            save_manifest(path, manifest)
            worklist_path = write_snowball_candidates_worklist(manifest, tmp)
            worklist_path.write_text(
                worklist_path.read_text(encoding="utf-8").replace("- [ ] [A Candidate]", "- [x] [A Candidate]"),
                encoding="utf-8",
            )

            mock_resolve_by_doi.return_value = _work(1, doi="10.1/citer")
            mock_resolve_full_text.return_value = AccessResult(status="needs_manual")

            counts = confirm(_confirm_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["needs_manual"], 1)
            needs_manual_content = (Path(tmp) / "needs_manual_downloads.md").read_text(encoding="utf-8")
            self.assertIn("A Candidate", needs_manual_content)


if __name__ == "__main__":
    unittest.main()


# --- --check-references -----------------------------------------------------------------------------------------

from tests.discovery.discover_journal_articles.test_reference_gate import RecordedRegistry


def _ticked_proposal(tmp, doi):
    from discovery.discover_journal_articles.manifest import manifest_path, load_manifest, save_manifest, record_outcome
    from discovery.discover_journal_articles.worklist import write_snowball_candidates_worklist
    path = manifest_path(tmp)
    manifest = load_manifest(path)
    record_outcome(manifest, doi, "proposed", folder="business", metadata={
        "title": "A Candidate", "doi_url": f"https://doi.org/{doi}", "relevance_score": 0.7})
    save_manifest(path, manifest)
    worklist = write_snowball_candidates_worklist(manifest, tmp)
    worklist.write_text(worklist.read_text(encoding="utf-8").replace("- [ ] [A Candidate]", "- [x] [A Candidate]"),
                        encoding="utf-8")
    return path


@patch("discovery.discover_journal_articles.snowball.make_client", return_value=RecordedRegistry())
@patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
@patch("discovery.discover_journal_articles.acquire.resolve_full_text")
def test_confirm_checks_the_doi_before_fetching(mock_access, mock_by_doi, _client, tmp_path):
    from discovery.discover_journal_articles.manifest import load_manifest
    path = _ticked_proposal(str(tmp_path), "10.1234/b")
    work = _work(1, doi="10.1234/b")
    work.title, work.authors, work.year = "Mobile money and household savings in Kenya", ["Ada Smith"], 2020
    mock_by_doi.return_value = work
    counts = confirm(_confirm_args(articles_dir=str(tmp_path), mailto="me@example.com", check_references=True))
    assert counts["fetched"] == 0 and counts["reference_defect"] == 1 and mock_access.call_count == 0
    assert load_manifest(path)["10.1234/b"]["status"] == "proposed"  # still proposed: checked again next time
    assert "https://doi.org/10.1234/b" in (tmp_path / ".discovery" / "reference_check.md").read_text(encoding="utf-8")


@patch("discovery.discover_journal_articles.snowball.make_client", return_value=RecordedRegistry())
@patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
@patch("discovery.discover_journal_articles.acquire.resolve_full_text")
def test_confirm_fetches_a_confirmed_candidate(mock_access, mock_by_doi, _client, tmp_path):
    _ticked_proposal(str(tmp_path), "10.1234/a")
    work = _work(1, doi="10.1234/a")
    work.title, work.authors, work.year = "Mobile money and household savings in Kenya", ["Ada Smith"], 2020
    mock_by_doi.return_value = work
    mock_access.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")
    counts = confirm(_confirm_args(articles_dir=str(tmp_path), mailto="me@example.com", check_references=True))
    assert counts["fetched"] == 1 and counts["reference_held"] == 0 and counts["reference_defect"] == 0


def test_confirm_summary_reports_the_reference_check_and_where_the_held_list_is(tmp_path):
    counts = {"confirmed": 5, "fetched": 2, "needs_manual": 1, "reference_held": 1, "reference_defect": 1}
    text = confirm_summary(counts, str(tmp_path))
    assert "Reference check: 1 defective and 1 held (not fetched)." in text
    assert str(tmp_path / ".discovery" / "reference_check.md") in text
    assert "Confirmed: 5" in text and "Fetched: 2" in text and "Needs manual download: 1" in text


def test_confirm_summary_without_holds_does_not_point_at_a_held_list(tmp_path):
    counts = {"confirmed": 3, "fetched": 3, "needs_manual": 0, "reference_held": 0, "reference_defect": 0}
    text = confirm_summary(counts, str(tmp_path))
    assert "Reference check: 0 defective and 0 held (not fetched)." in text
    assert "reference_check.md" not in text


def test_confirm_summary_without_the_flag_has_no_reference_line(tmp_path):
    text = confirm_summary({"confirmed": 1, "fetched": 1, "needs_manual": 0}, str(tmp_path))
    assert "Reference check" not in text


@patch("discovery.discover_journal_articles.snowball.make_client")
@patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
@patch("discovery.discover_journal_articles.acquire.resolve_full_text")
@pytest.mark.parametrize("status,content", [("needs_manual", None), ("fetched", b"%PDF-1.4")])
def test_confirm_keeps_the_caveat_on_the_manifest_entry(mock_access, mock_by_doi, mock_client, status, content, tmp_path):
    from discovery.discover_journal_articles.manifest import load_manifest
    from tests.discovery.discover_journal_articles.test_reference_gate import NoYearRegistry
    mock_client.return_value = NoYearRegistry()
    path = _ticked_proposal(str(tmp_path), "10.1234/a")
    work = _work(1, doi="10.1234/a")
    work.title, work.authors, work.year = "Mobile money and household savings in Kenya", ["Ada Smith"], 2020
    mock_by_doi.return_value = work
    mock_access.return_value = AccessResult(status=status, content=content, tier="open_access")
    confirm(_confirm_args(articles_dir=str(tmp_path), mailto="me@example.com", check_references=True))
    entry = load_manifest(path)["10.1234/a"]
    assert entry["status"] == status and "no publication year" in entry["reference_check_note"]


# --- confirm goes through acquire -------------------------------------------------------------------------------


@patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
@patch("discovery.discover_journal_articles.acquire.resolve_full_text")
def test_snowball_confirm_uses_acquire_and_records_failure_reason(mock_access, mock_by_doi, tmp_path):
    from discovery.discover_journal_articles.manifest import load_manifest, save_manifest
    path = _ticked_proposal(str(tmp_path), "10.1234/a")
    manifest = load_manifest(path)
    manifest["10.1234/a"].update(folder="reviewed-folder", authors=["Ada Smith"], year=2020, cites_seed="10.1/seed",
                                 scored_from="abstract")
    save_manifest(path, manifest)
    work = _work(1, doi="10.1234/a")
    work.title, work.concepts = "A different title on re-resolve", ["Other"]
    mock_by_doi.return_value = work
    mock_access.return_value = AccessResult(status="needs_manual", reason="http_403")

    counts = confirm(_confirm_args(articles_dir=str(tmp_path), mailto="me@example.com"))

    assert counts == {"confirmed": 1, "fetched": 0, "needs_manual": 1}
    entry = load_manifest(path)["10.1234/a"]
    assert entry["status"] == "needs_manual" and entry["failure_reason"] == "http_403"
    assert entry["folder"] == "reviewed-folder"
    assert (entry["title"], entry["authors"], entry["year"]) == ("A Candidate", ["Ada Smith"], 2020)
    assert entry["doi_url"] == "https://doi.org/10.1234/a"
    assert (entry["relevance_score"], entry["cites_seed"]) == (0.7, "10.1/seed")
    assert entry["candidate"]["title"] == "A Candidate"


@patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
@patch("discovery.discover_journal_articles.acquire.resolve_full_text", side_effect=RuntimeError("boom"))
def test_confirm_saves_the_manifest_when_acquire_raises(_access, mock_by_doi, tmp_path):
    from discovery.discover_journal_articles.manifest import load_manifest
    path = _ticked_proposal(str(tmp_path), "10.1234/a")
    mock_by_doi.return_value = _work(1, doi="10.1234/a")
    with pytest.raises(RuntimeError):
        confirm(_confirm_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    entry = load_manifest(path)["10.1234/a"]
    assert entry["status"] == "relevant" and entry["folder"] == "business" and entry["title"] == "A Candidate"


@patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi")
@patch("discovery.discover_journal_articles.acquire.resolve_full_text", return_value=AccessResult(status="needs_manual"))
def test_confirm_keeps_the_propose_time_doi_url(_access, mock_by_doi, tmp_path):
    from discovery.discover_journal_articles.manifest import load_manifest
    path = _ticked_proposal(str(tmp_path), "10.1234/A")
    mock_by_doi.return_value = _work(1, doi="10.1234/a")
    confirm(_confirm_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    assert load_manifest(path)["10.1234/A"]["doi_url"] == "https://doi.org/10.1234/A"


def test_only_dois_and_openalex_ids_seed_a_citation_search():
    manifest = {k: {"status": "fetched"} for k in ("wb:pad1", "https://gao.gov/a", "title:" + "a" * 40,
                                                   "https://openalex.org/W9")}
    with patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi") as by_doi:
        assert list(iter_seed_openalex_ids(manifest, "me@example.com")) == [("https://openalex.org/W9",) * 2]
    by_doi.assert_not_called()
