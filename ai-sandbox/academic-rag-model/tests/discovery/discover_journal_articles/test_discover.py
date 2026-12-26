import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from discovery.discover_journal_articles.access import AccessResult
from discovery.discover_journal_articles.discover import run
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.relevance import ScoredCandidate


def _args(**overrides):
    defaults = dict(
        faculty=["Jane Doe"], topic=[], relevance_prompt="climate", relevance_threshold=0.5,
        batch_size=25, max_results=100, max_examined=300, zotero=False,
        time_budget_seconds=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _work(idx, doi="10.1/abc"):
    return Work(
        openalex_id=f"W{idx}", doi=doi, title=f"Paper {idx}", authors=[], year=2024,
        abstract="x", concepts=["Climate change"],
    )


class TestRun(unittest.TestCase):
    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_fetched_work_writes_pdf_and_sidecar_and_updates_manifest(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(1)
            mock_select.return_value = ([ScoredCandidate(candidate=work, score=0.9)], 1)
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")

            counts = run(_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["fetched"], 1)
            self.assertEqual(counts["needs_manual"], 0)
            self.assertEqual(counts["already_seen"], 0)

            climate_dir = Path(tmp) / "climate-change"
            pdfs = list(climate_dir.glob("*.pdf"))
            self.assertEqual(len(pdfs), 1)
            self.assertTrue(pdfs[0].with_suffix(".meta.json").exists())

            manifest = (Path(tmp) / ".discovery" / "seen.json")
            self.assertTrue(manifest.exists())

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_needs_manual_work_recorded_without_pdf(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(2)
            mock_select.return_value = ([ScoredCandidate(candidate=work, score=0.9)], 1)
            mock_resolve_full_text.return_value = AccessResult(status="needs_manual")

            counts = run(_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["needs_manual"], 1)
            self.assertEqual(counts["fetched"], 0)
            self.assertEqual(list(Path(tmp).rglob("*.pdf")), [])

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_needs_manual_work_still_gets_a_folder_and_link(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        # Per user request 2026-09-02: even without a PDF, a needs_manual
        # entry should record enough (folder, doi_url, title) to build a
        # click-through worklist -- the folder is also pre-created so
        # the user has somewhere obvious to drop the file by hand.
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(2)
            mock_select.return_value = ([ScoredCandidate(candidate=work, score=0.9)], 1)
            mock_resolve_full_text.return_value = AccessResult(status="needs_manual")

            run(_args(articles_dir=tmp, mailto="me@example.com"))

            from discovery.discover_journal_articles.manifest import load_manifest, manifest_path
            manifest = load_manifest(manifest_path(tmp))
            entry = manifest["10.1/abc"]
            self.assertEqual(entry["folder"], "climate-change")
            self.assertEqual(entry["doi_url"], "https://doi.org/10.1/abc")
            self.assertEqual(entry["title"], "Paper 2")
            self.assertTrue((Path(tmp) / "climate-change").is_dir())

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_run_writes_needs_manual_worklist(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(2)
            mock_select.return_value = ([ScoredCandidate(candidate=work, score=0.9)], 1)
            mock_resolve_full_text.return_value = AccessResult(status="needs_manual")

            run(_args(articles_dir=tmp, mailto="me@example.com"))

            worklist = Path(tmp) / "needs_manual_downloads.md"
            self.assertTrue(worklist.exists())
            content = worklist.read_text(encoding="utf-8")
            self.assertIn("[Paper 2](https://doi.org/10.1/abc)", content)
            self.assertIn("research/journal-articles/climate-change/", content)

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works")
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_already_seen_work_is_filtered_before_relevance_scoring(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        # Confirmed real 2026-09-02: filtering already-seen candidates
        # AFTER select_relevant (the old design) wastes a
        # --max-results slot re-selecting the same already-seen DOI on
        # every rerun of the same author/topic query, before any new
        # candidate is even considered. select_relevant must never
        # see an already-seen work at all -- forward whatever it's given
        # so this test proves the filtering happened upstream of it, not
        # inside it.
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(3)  # doi="10.1/abc"
            mock_resolve_works.return_value = iter([work])
            def _select_side_effect(works, *a, **kw):
                # works may be a one-shot generator -- materialize once,
                # not twice, or the second pass sees an exhausted iterator.
                materialized = list(works)
                return materialized, len(materialized)

            mock_select.side_effect = _select_side_effect

            from discovery.discover_journal_articles.manifest import manifest_path, record_outcome, save_manifest, load_manifest
            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/abc", "fetched", folder="climate-change")
            save_manifest(path, manifest)

            counts = run(_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["already_seen"], 1)
            self.assertEqual(counts["examined"], 0)
            mock_resolve_full_text.assert_not_called()

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    @patch("discovery.discover_journal_articles.discover.sync_to_zotero")
    def test_zotero_sync_called_only_when_flag_set_and_configured(
        self, mock_sync, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(4)
            mock_select.return_value = ([ScoredCandidate(candidate=work, score=0.9)], 1)
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")

            run(_args(
                articles_dir=tmp, mailto="me@example.com", zotero=True,
                zotero_library_id="12345", zotero_api_key="apikey",
            ))

            mock_sync.assert_called_once()

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    @patch("discovery.discover_journal_articles.discover.sync_to_zotero")
    def test_zotero_sync_skipped_without_flag(
        self, mock_sync, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(5)
            mock_select.return_value = ([ScoredCandidate(candidate=work, score=0.9)], 1)
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")

            run(_args(articles_dir=tmp, mailto="me@example.com", zotero=False))

            mock_sync.assert_not_called()

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_examined_and_accepted_are_reported_separately(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(6)
            mock_select.return_value = ([ScoredCandidate(candidate=work, score=0.9)], 5)
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")

            counts = run(_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["examined"], 5)
            self.assertEqual(counts["accepted"], 1)

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works")
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_retrieved_counts_every_candidate_before_dedup(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        # Spec A.3: the final summary prints retrieved, deduplicated
        # (already_seen), examined, accepted, and fetched as five
        # distinct counts. "retrieved" is everything resolve_works
        # yielded, before skip_already_seen filters it -- so it must
        # stay >= already_seen + examined even when some candidates are
        # filtered as already-seen before relevance scoring ever runs.
        with tempfile.TemporaryDirectory() as tmp:
            seen_work = _work(7, doi="10.1/seen")
            new_work = _work(8, doi="10.1/new")
            mock_resolve_works.return_value = iter([seen_work, new_work])

            def _select_side_effect(works, *a, **kw):
                materialized = list(works)
                return materialized, len(materialized)

            mock_select.side_effect = _select_side_effect
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")

            from discovery.discover_journal_articles.manifest import manifest_path, record_outcome, save_manifest, load_manifest
            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/seen", "fetched", folder="climate-change")
            save_manifest(path, manifest)

            counts = run(_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertEqual(counts["retrieved"], 2)
            self.assertEqual(counts["already_seen"], 1)
            self.assertEqual(counts["examined"], 1)

    @patch("discovery.discover_journal_articles.discover.time.monotonic")
    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_stops_cleanly_when_time_budget_is_exhausted(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model, mock_monotonic
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work_a, work_b = _work(7), _work(8, doi="10.1/def")
            mock_select.return_value = ([ScoredCandidate(candidate=work_a, score=0.9), ScoredCandidate(candidate=work_b, score=0.9)], 2)
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")
            # Deadline check happens once before the loop (sets the
            # deadline) and once per iteration: 0.0 establishes the
            # deadline, 100.0 is already past a 1-second budget on the
            # first per-item check.
            mock_monotonic.side_effect = [0.0, 100.0, 100.0]

            counts = run(_args(articles_dir=tmp, mailto="me@example.com", time_budget_seconds=1.0))

            self.assertEqual(counts["stopped_reason"], "time_budget_exhausted")
            mock_resolve_full_text.assert_not_called()

    @patch("discovery.discover_journal_articles.discover.load_relevance_model", return_value=MagicMock())
    @patch("discovery.discover_journal_articles.discover.resolve_works", return_value=iter([]))
    @patch("discovery.discover_journal_articles.discover.select_relevant")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_no_time_budget_means_stopped_reason_is_none(
        self, mock_resolve_full_text, mock_select, mock_resolve_works, mock_load_model
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work = _work(9)
            mock_select.return_value = ([ScoredCandidate(candidate=work, score=0.9)], 1)
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")

            counts = run(_args(articles_dir=tmp, mailto="me@example.com"))

            self.assertIsNone(counts["stopped_reason"])
            mock_resolve_full_text.assert_called_once()

    @patch("discovery.discover_journal_articles.discover.load_relevance_model")
    @patch("discovery.discover_journal_articles.discover.resolve_works")
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    def test_rerun_does_not_spend_ceiling_on_known_papers(
        self, mock_resolve_full_text, mock_resolve_works, mock_load_model
    ):
        # Fake embedder: everything is on topic, so only the ceilings and the known filter decide.
        model = MagicMock()
        model.encode.return_value.tolist.return_value = [1.0, 0.0]
        mock_load_model.return_value = model
        mock_resolve_works.return_value = iter([_work(i, doi=f"10.1/{i}") for i in range(1, 6)])
        mock_resolve_full_text.return_value = AccessResult(status="needs_manual")
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import (
                load_manifest, manifest_path, record_outcome, save_manifest)
            manifest = {}
            for i in (1, 2, 4):
                record_outcome(manifest, f"10.1/{i}", "fetched", folder="climate-change")
            save_manifest(manifest_path(tmp), manifest)

            counts = run(_args(articles_dir=tmp, mailto="me@example.com", max_results=2, max_examined=2))

            self.assertEqual((counts["already_seen"], counts["examined"], counts["accepted"]), (3, 2, 2))
            after = load_manifest(manifest_path(tmp))
            self.assertEqual(after["10.1/3"]["status"], "needs_manual")
            self.assertEqual(after["10.1/5"]["status"], "needs_manual")


class TestDefaultTimeBudget(unittest.TestCase):
    @patch("discovery.discover_journal_articles.discover.load_dotenv_override")
    @patch("discovery.discover_journal_articles.discover.run")
    def test_default_time_budget_is_fifteen_minutes(self, mock_run, mock_load_dotenv):
        # Confirmed real (code review finding, 2026-10-15): A.5's spec
        # suggested a generous default (~15 min) so a run that hits
        # sustained 429/504s stops and reports partial results instead
        # of running unbounded by default. The CLI shipped with no
        # default at all (None -- unlimited).
        import os
        from unittest.mock import patch as _patch

        mock_run.return_value = {
            "retrieved": 0, "examined": 0, "accepted": 0, "already_seen": 0,
            "fetched": 0, "needs_manual": 0, "stopped_reason": None,
        }

        with _patch("sys.argv", ["discover.py", "--faculty", "Jane Doe", "--relevance-prompt", "x"]), \
             _patch.dict(os.environ, {"OPENALEX_CONTACT_EMAIL": "me@example.com"}):
            from discovery.discover_journal_articles.discover import main
            main()

        passed_args = mock_run.call_args[0][0]
        self.assertEqual(passed_args.time_budget_seconds, 900.0)


class TestMainRetryFlagInteraction(unittest.TestCase):
    @patch("discovery.discover_journal_articles.discover.load_dotenv_override")
    @patch("discovery.discover_journal_articles.discover.retry_needs_manual")
    def test_retry_with_faculty_topic_or_zotero_warns_they_are_ignored(
        self, mock_retry, mock_load_dotenv
    ):
        # Confirmed real (code review finding, 2026-10-15): --retry's
        # dispatch branch in main() never touches --faculty/--topic/
        # --zotero, but argparse happily accepts them alongside
        # --retry and main() said nothing -- a user combining flags from
        # a normal run with --retry got no feedback that three of them
        # did nothing.
        import contextlib
        import io
        import os
        from unittest.mock import patch as _patch

        mock_retry.return_value = {"fetched": 0, "needs_manual": 1, "not_found": 0}

        buf = io.StringIO()
        with _patch("sys.argv", ["discover.py", "--retry", "10.1/abc", "--faculty", "Jane Doe", "--zotero"]), \
             _patch.dict(os.environ, {"OPENALEX_CONTACT_EMAIL": "me@example.com"}), \
             contextlib.redirect_stdout(buf):
            from discovery.discover_journal_articles.discover import main
            main()

        self.assertIn("--faculty", buf.getvalue())
        self.assertIn("--zotero", buf.getvalue())
        self.assertIn("ignores", buf.getvalue().lower())

    @patch("discovery.discover_journal_articles.discover.load_dotenv_override")
    @patch("discovery.discover_journal_articles.discover.retry_needs_manual")
    def test_retry_alone_prints_no_ignored_flag_warning(self, mock_retry, mock_load_dotenv):
        import contextlib
        import io
        import os
        from unittest.mock import patch as _patch

        mock_retry.return_value = {"fetched": 0, "needs_manual": 1, "not_found": 0}

        buf = io.StringIO()
        with _patch("sys.argv", ["discover.py", "--retry", "10.1/abc"]), \
             _patch.dict(os.environ, {"OPENALEX_CONTACT_EMAIL": "me@example.com"}), \
             contextlib.redirect_stdout(buf):
            from discovery.discover_journal_articles.discover import main
            main()

        self.assertNotIn("ignores", buf.getvalue().lower())


class TestRetryNeedsManual(unittest.TestCase):
    @patch("discovery.discover_journal_articles.discover.resolve_work_by_doi")
    @patch("discovery.discover_journal_articles.discover.resolve_full_text")
    def test_retries_a_named_needs_manual_entry_and_records_success(self, mock_resolve_full_text, mock_resolve_by_doi):
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, record_outcome, save_manifest, load_manifest
            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/abc", "needs_manual", folder="climate-change",
                            metadata={"title": "Paper 1", "authors": [], "year": 2024, "doi_url": "https://doi.org/10.1/abc",
                                      "relevance_score": 0.8, "projects": ["p"]})
            save_manifest(path, manifest)

            mock_resolve_by_doi.return_value = _work(1, doi="10.1/abc")
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="unpaywall")

            from discovery.discover_journal_articles.discover import retry_needs_manual
            args = _args(articles_dir=tmp, mailto="me@example.com", retry=["10.1/abc"])
            counts = retry_needs_manual(args)

            self.assertEqual(counts["fetched"], 1)
            manifest = load_manifest(path)
            entry = manifest["10.1/abc"]
            self.assertEqual(entry["status"], "fetched")
            self.assertEqual((entry["relevance_score"], entry["projects"]), (0.8, ["p"]))
            self.assertIn("entry_id", entry)

    @patch("discovery.discover_journal_articles.discover.resolve_work_by_doi")
    @patch("discovery.discover_journal_articles.discover.resolve_full_text")
    def test_retry_success_removes_entry_from_needs_manual_worklist(self, mock_resolve_full_text, mock_resolve_by_doi):
        # Confirmed real (code review finding, 2026-10-15): run() rewrites
        # needs_manual_downloads.md but retry_needs_manual() never did, so
        # a paper successfully retried still appeared on the manual-
        # download list -- a user could waste time re-downloading it by
        # hand.
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, record_outcome, save_manifest, load_manifest
            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/abc", "needs_manual", folder="climate-change",
                            metadata={"title": "Paper 1", "authors": [], "year": 2024, "doi_url": "https://doi.org/10.1/abc"})
            save_manifest(path, manifest)

            from discovery.discover_journal_articles.worklist import write_needs_manual_worklist
            write_needs_manual_worklist(load_manifest(path), tmp)
            worklist_path = Path(tmp) / "needs_manual_downloads.md"
            self.assertIn("Paper 1", worklist_path.read_text(encoding="utf-8"))

            mock_resolve_by_doi.return_value = _work(1, doi="10.1/abc")
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="unpaywall")

            from discovery.discover_journal_articles.discover import retry_needs_manual
            args = _args(articles_dir=tmp, mailto="me@example.com", retry=["10.1/abc"])
            retry_needs_manual(args)

            self.assertNotIn("Paper 1", worklist_path.read_text(encoding="utf-8"))

    @patch("discovery.discover_journal_articles.discover.resolve_work_by_doi")
    @patch("discovery.discover_journal_articles.discover.resolve_full_text")
    def test_retry_failure_leaves_entry_needs_manual(self, mock_resolve_full_text, mock_resolve_by_doi):
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, record_outcome, save_manifest, load_manifest
            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/abc", "needs_manual", folder="climate-change")
            save_manifest(path, manifest)

            mock_resolve_by_doi.return_value = _work(1, doi="10.1/abc")
            mock_resolve_full_text.return_value = AccessResult(status="needs_manual")

            from discovery.discover_journal_articles.discover import retry_needs_manual
            args = _args(articles_dir=tmp, mailto="me@example.com", retry=["10.1/abc"])
            counts = retry_needs_manual(args)

            self.assertEqual(counts["needs_manual"], 1)

    def test_retry_only_touches_named_ids_not_the_rest_of_the_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, record_outcome, save_manifest, load_manifest
            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "10.1/other", "fetched", folder="misc")
            save_manifest(path, manifest)

            from discovery.discover_journal_articles.discover import retry_needs_manual
            args = _args(articles_dir=tmp, mailto="me@example.com", retry=["10.1/not-in-manifest"])
            counts = retry_needs_manual(args)

            self.assertEqual(counts["not_found"], 1)
            manifest = load_manifest(path)
            self.assertEqual(manifest["10.1/other"]["status"], "fetched")

    @patch("discovery.discover_journal_articles.discover.resolve_work_by_openalex_id")
    @patch("discovery.discover_journal_articles.discover.resolve_full_text")
    def test_retry_resolves_an_openalex_id_only_entry_by_direct_lookup(
        self, mock_resolve_full_text, mock_resolve_by_id
    ):
        # Confirmed real (code review finding, 2026-10-15): a manifest
        # key built from an OpenAlex ID (no bare DOI to query by) was
        # reported as not_found unconditionally, even though OpenAlex's
        # GET /works/{id} resolves that exact ID directly.
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, record_outcome, save_manifest, load_manifest
            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "https://openalex.org/W123", "needs_manual", folder="misc")
            save_manifest(path, manifest)

            mock_resolve_by_id.return_value = _work(123, doi=None)
            mock_resolve_full_text.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="unpaywall")

            from discovery.discover_journal_articles.discover import retry_needs_manual
            args = _args(articles_dir=tmp, mailto="me@example.com", retry=["https://openalex.org/W123"])
            counts = retry_needs_manual(args)

            self.assertEqual(counts["fetched"], 1)
            mock_resolve_by_id.assert_called_once_with("https://openalex.org/W123", "me@example.com")

    @patch("discovery.discover_journal_articles.discover.resolve_work_by_openalex_id")
    def test_retry_reports_not_found_when_openalex_id_lookup_fails(self, mock_resolve_by_id):
        with tempfile.TemporaryDirectory() as tmp:
            from discovery.discover_journal_articles.manifest import manifest_path, record_outcome, save_manifest, load_manifest
            path = manifest_path(tmp)
            manifest = load_manifest(path)
            record_outcome(manifest, "https://openalex.org/W999", "needs_manual", folder="misc")
            save_manifest(path, manifest)

            mock_resolve_by_id.return_value = None

            from discovery.discover_journal_articles.discover import retry_needs_manual
            args = _args(articles_dir=tmp, mailto="me@example.com", retry=["https://openalex.org/W999"])
            counts = retry_needs_manual(args)

            self.assertEqual(counts["not_found"], 1)


if __name__ == "__main__":
    unittest.main()


# --- --check-references -----------------------------------------------------------------------------------------

import pytest

from tests.discovery.discover_journal_articles.test_reference_gate import RecordedRegistry
from discovery.discover_journal_articles.manifest import load_manifest, manifest_path

D = "discovery.discover_journal_articles.discover"
RIGHT_TITLE = "Mobile money and household savings in Kenya"


def _real_work(idx, doi, title=RIGHT_TITLE, authors=("Ada Smith",), year=2020):
    return Work(openalex_id=f"W{idx}", doi=doi, title=title, authors=list(authors), year=year,
                abstract="x", concepts=["Economics"])


def _run_checked(tmp_path, works, **overrides):
    with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
         patch(f"{D}.resolve_works", return_value=iter([])), \
         patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=w, score=0.9) for w in works], len(works))), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text",
               return_value=AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")) as access, \
         patch(f"{D}.make_client", return_value=RecordedRegistry()):
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com", **overrides))
    return counts, access


def test_check_references_fetches_a_work_its_registry_confirms(tmp_path):
    counts, access = _run_checked(tmp_path, [_real_work(1, "10.1234/a")], check_references=True)
    assert counts["fetched"] == 1 and counts["reference_held"] == 0 and counts["reference_defect"] == 0
    assert access.call_count == 1
    assert not (tmp_path / ".discovery" / "reference_check.md").exists()


def test_check_references_blocks_a_work_whose_doi_belongs_to_another_paper(tmp_path):
    # OpenAlex says this work is the Kenya paper, but 10.1234/b is registered to a different title.
    counts, access = _run_checked(tmp_path, [_real_work(1, "10.1234/b")], check_references=True)
    assert counts["fetched"] == 0 and counts["reference_defect"] == 1 and access.call_count == 0
    assert not (tmp_path / ".discovery" / "seen.json").exists() or "10.1234/b" not in (
        tmp_path / ".discovery" / "seen.json").read_text(encoding="utf-8")
    listed = (tmp_path / ".discovery" / "reference_check.md").read_text(encoding="utf-8")
    assert "https://doi.org/10.1234/b" in listed


def test_check_references_fetches_a_work_with_no_doi_and_counts_it(tmp_path):
    work = _real_work(1, None)
    work.oa_url = "https://example.org/a.pdf"  # with nothing to try, no download is attempted
    counts, access = _run_checked(tmp_path, [work], check_references=True)
    assert counts["fetched"] == 1 and counts["no_doi_unchecked"] == 1 and access.call_count == 1


def test_flag_off_adds_no_reference_counts_and_never_builds_a_client(tmp_path):
    with patch(f"{D}.make_client") as make:
        with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
             patch(f"{D}.resolve_works", return_value=iter([])), \
             patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=_real_work(1, "10.1234/b"), score=0.9)], 1)), \
             patch("discovery.discover_journal_articles.acquire.resolve_full_text",
                   return_value=AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")):
            counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    assert counts["fetched"] == 1
    assert not any(key.startswith("reference_") or key == "no_doi_unchecked" for key in counts)
    make.assert_not_called()


def test_check_references_writes_the_caveat_into_the_sidecar(tmp_path):
    import json
    from tests.discovery.discover_journal_articles.test_reference_gate import NoYearRegistry
    with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
         patch(f"{D}.resolve_works", return_value=iter([])), \
         patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=_real_work(1, "10.1234/a"), score=0.9)], 1)), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text",
               return_value=AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")), \
         patch(f"{D}.make_client", return_value=NoYearRegistry()):
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com", check_references=True))
    assert counts["fetched"] == 1 and counts["reference_held"] == 0
    sidecars = list(tmp_path.rglob("*.meta.json"))
    assert len(sidecars) == 1
    assert "no publication year" in json.loads(sidecars[0].read_text(encoding="utf-8"))["reference_check_note"]


def _run_no_year(tmp_path, access):
    from tests.discovery.discover_journal_articles.test_reference_gate import NoYearRegistry
    with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
         patch(f"{D}.resolve_works", return_value=iter([])), \
         patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=_real_work(1, "10.1234/a"), score=0.9)], 1)), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text", return_value=access), \
         patch(f"{D}.make_client", return_value=NoYearRegistry()):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", check_references=True))
    from discovery.discover_journal_articles.manifest import load_manifest, manifest_path
    return load_manifest(manifest_path(tmp_path))["10.1234/a"]


def test_the_caveat_stays_on_the_manifest_entry_of_a_work_that_goes_to_manual_download(tmp_path):
    entry = _run_no_year(tmp_path, AccessResult(status="needs_manual"))
    assert entry["status"] == "needs_manual"
    assert "no publication year" in entry["reference_check_note"]


def test_the_caveat_stays_on_the_manifest_entry_of_a_fetched_work(tmp_path):
    entry = _run_no_year(tmp_path, AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access"))
    assert entry["status"] == "fetched"
    assert "no publication year" in entry["reference_check_note"]


def test_a_confirmed_work_has_no_note_on_its_manifest_entry(tmp_path):
    counts, _ = _run_checked(tmp_path, [_real_work(1, "10.1234/a")], check_references=True)
    from discovery.discover_journal_articles.manifest import load_manifest, manifest_path
    assert "reference_check_note" not in load_manifest(manifest_path(tmp_path))["10.1234/a"]


def test_a_time_budget_stop_leaves_unattempted_papers_recorded_as_relevant(tmp_path, capsys):
    with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
         patch(f"{D}.resolve_works", return_value=iter([])), \
         patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=_work(1), score=0.9)], 1)), \
         patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text") as access:
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com", time_budget_seconds=1))
    assert access.call_count == 0 and counts["stopped_reason"] == "time_budget_exhausted"
    assert load_manifest(manifest_path(tmp_path))["10.1/abc"]["status"] == "relevant"
    assert "recorded as relevant" in capsys.readouterr().out


def test_a_repeat_of_one_doi_in_a_run_is_fetched_once(tmp_path):
    counts, access = _run_checked(tmp_path, [_real_work(1, "10.1234/a"), _real_work(2, "10.1234/a")])
    assert access.call_count == 1 and counts["fetched"] == 1


def test_fetched_papers_stay_recorded_when_acquire_raises(tmp_path):
    works = [_work(1), _work(2, doi="10.1/def")]
    with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
         patch(f"{D}.resolve_works", return_value=iter([])), \
         patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=w, score=0.9) for w in works], 2)), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text",
               side_effect=[AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access"),
                            RuntimeError("boom")]):
        with pytest.raises(RuntimeError):
            run(_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    manifest = load_manifest(manifest_path(tmp_path))
    assert [manifest[k]["status"] for k in ("10.1/abc", "10.1/def")] == ["fetched", "relevant"]
