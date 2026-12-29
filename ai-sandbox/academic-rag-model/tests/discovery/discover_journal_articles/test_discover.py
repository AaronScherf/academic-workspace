import argparse
import tempfile
import unittest
import urllib.error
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works")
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works")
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([]))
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
    @patch("discovery.discover_journal_articles.discovery.resolve_works")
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
from discovery.discover_journal_articles.manifest import load_manifest, manifest_path, save_manifest

D = "discovery.discover_journal_articles.discover"
RIGHT_TITLE = "Mobile money and household savings in Kenya"


def _real_work(idx, doi, title=RIGHT_TITLE, authors=("Ada Smith",), year=2020):
    return Work(openalex_id=f"W{idx}", doi=doi, title=title, authors=list(authors), year=year,
                abstract="x", concepts=["Economics"])


def _run_checked(tmp_path, works, **overrides):
    with patch(f"{D}.load_relevance_model", return_value=MagicMock()), \
         patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([])), \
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
             patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([])), \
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
         patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([])), \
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
         patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([])), \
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
         patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([])), \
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
         patch("discovery.discover_journal_articles.discovery.resolve_works", return_value=iter([])), \
         patch(f"{D}.select_relevant", return_value=([ScoredCandidate(candidate=w, score=0.9) for w in works], 2)), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text",
               side_effect=[AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access"),
                            RuntimeError("boom")]):
        with pytest.raises(RuntimeError):
            run(_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    manifest = load_manifest(manifest_path(tmp_path))
    assert [manifest[k]["status"] for k in ("10.1/abc", "10.1/def")] == ["fetched", "relevant"]


# --- identify/acquire split, --no-fetch, --import-file, --query-file, --acquire-relevant --------------------------

import contextlib
import io
import os

from discovery.discover_journal_articles.discover import identify, main, retry_needs_manual
from discovery.discover_journal_articles.funnel import Funnel, load_runs
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources.openalex import OpenAlexAdapter

OA = "discovery.discover_journal_articles.discovery"
RESOLVE = "discovery.discover_journal_articles.acquire.resolve_full_text"
ENV = {"OPENALEX_CONTACT_EMAIL": "me@example.com"}
OTHER_TITLE = "Cash transfers and school attendance"


def _fake_model():
    """Everything is on topic except an abstract of "off"."""
    model = MagicMock()
    model.encode.side_effect = lambda text, **kw: MagicMock(
        tolist=lambda: [0.0, 1.0] if text == "off" else [1.0, 0.0])
    return model


def _oa(idx, abstract="x", **fields):
    values = dict(openalex_id=f"W{idx}", doi=f"10.1/{idx}", title=f"Paper {idx}", authors=[], year=2024,
                  abstract=abstract, concepts=["Climate change"])
    values.update(fields)
    return Work(**values)


@contextlib.contextmanager
def _fake_openalex(author_works=(), topic_works=()):
    with patch(f"{D}.load_relevance_model", return_value=_fake_model()), \
         patch(f"{OA}.resolve_author_id", return_value="A1"), \
         patch(f"{OA}.iter_author_works", side_effect=lambda *a: iter(list(author_works))), \
         patch(f"{OA}.iter_topic_works", side_effect=lambda *a: iter(list(topic_works))):
        yield


def _main(*argv):
    out = io.StringIO()
    with patch(f"{D}.load_dotenv_override"), patch.dict(os.environ, ENV), \
         patch("sys.argv", ["discover.py", *argv]), contextlib.redirect_stdout(out):
        main()
    return out.getvalue()


def _fetch_ok(*a, **kw):
    return AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")


def _statuses(tmp_path):
    return {k: v["status"] for k, v in load_manifest(manifest_path(tmp_path)).items()}


def test_run_with_default_flags_matches_recorded_counts_from_before_the_refactor(tmp_path):
    # Recorded from the code before identify/acquire were split, with the same fake OpenAlex answers.
    from discovery.discover_journal_articles.manifest import record_outcome, save_manifest
    manifest = {}
    record_outcome(manifest, "10.1/4", "fetched", folder="climate-change")
    save_manifest(manifest_path(tmp_path), manifest)
    with _fake_openalex([_oa(1), _oa(2)], [_oa(3, "off"), _oa(4)]), \
         patch(RESOLVE, side_effect=[_fetch_ok(), AccessResult(status="needs_manual")]):
        out = _main("--faculty", "Jane", "--topic", "climate", "--relevance-prompt", "p",
                    "--articles-dir", str(tmp_path))
    for line in ("Retrieved: 4", "Examined and scored: 3", "Already seen (skipped): 1",
                 "Accepted (passed relevance threshold): 2", "Fetched: 1", "Needs manual download: 1"):
        assert line in out.splitlines()
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()) == [
        ".discovery/runs.jsonl", ".discovery/seen.json", "climate-change/10-1-1.meta.json",
        "climate-change/10-1-1.pdf", "needs_manual_downloads.md"]
    counts = load_runs(tmp_path)[0]["counts"]["openalex"]
    assert counts["identity_unchecked"] == 2
    assert {k: counts[k] for k in ("found", "new", "scored", "relevant", "fetch_attempted", "fetched")} == {
        "found": 4, "new": 3, "scored": 3, "relevant": 2, "fetch_attempted": 2, "fetched": 1}


def test_no_fetch_leaves_relevant_entries_and_writes_funnel(tmp_path, capsys):
    with _fake_openalex([_oa(1), _oa(2)]), patch(RESOLVE) as access:
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com", no_fetch=True))
    access.assert_not_called()
    assert (counts["accepted"], counts["fetched"], counts["needs_manual"], counts["fetched_paths"]) == (2, 0, 0, [])
    assert _statuses(tmp_path) == {"10.1/1": "relevant", "10.1/2": "relevant"}
    [record] = load_runs(tmp_path)
    assert record["counts"]["openalex"]["relevant"] == 2
    assert "fetch_attempted" not in record["counts"]["openalex"]
    assert "--acquire-relevant" in capsys.readouterr().out


def test_no_fetch_still_runs_the_reference_check(tmp_path):
    works = [_real_work(1, "10.1234/a"), _real_work(2, "10.1234/b", title=OTHER_TITLE), _real_work(3, None, title="Other", authors=())]
    with _fake_openalex(works), patch(RESOLVE) as access, patch(f"{D}.make_client", return_value=RecordedRegistry()):
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com", no_fetch=True, check_references=True))
    access.assert_not_called()
    assert (counts["reference_defect"], counts["no_doi_unchecked"]) == (1, 1)
    assert "10.1234/b" not in _statuses(tmp_path)
    assert (tmp_path / ".discovery" / "reference_check.md").exists()


def test_held_reference_items_are_counted_not_recorded(tmp_path):
    with _fake_openalex([_real_work(1, "10.1234/a"), _real_work(2, "10.1234/b", title=OTHER_TITLE)]), \
         patch(RESOLVE, side_effect=_fetch_ok), patch(f"{D}.make_client", return_value=RecordedRegistry()):
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com", check_references=True))
    assert counts["reference_defect"] == 1
    assert _statuses(tmp_path) == {"10.1234/a": "fetched"}
    stages = load_runs(tmp_path)[0]["counts"]["openalex"]
    assert (stages["identity_confirmed"], stages["identity_held"]) == (1, 1)
    assert "identity_unchecked" not in stages


def test_identify_saves_the_manifest_after_recording(tmp_path):
    args = _args(articles_dir=str(tmp_path), mailto="me@example.com")
    query = Query(authors=["Jane"], relevance_prompt="climate")
    manifest = {}
    with _fake_openalex([_oa(1)]):
        keys = identify(args, query, [OpenAlexAdapter("me@example.com")], manifest, Funnel("r", query))
    assert keys == ["10.1/1"]
    assert _statuses(tmp_path) == {"10.1/1": "relevant"}


def test_a_failing_source_lands_in_the_funnel(tmp_path, capsys):
    with _fake_openalex(), patch(f"{OA}.resolve_author_id", side_effect=RuntimeError("503")):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    assert load_runs(tmp_path)[0]["failures"] == [{"source": "openalex", "reason": "RuntimeError: 503"}]


def test_funnel_is_written_even_if_acquire_raises(tmp_path):
    with _fake_openalex([_oa(1)]), patch(RESOLVE, side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError):
            run(_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    [record] = load_runs(tmp_path)
    assert record["counts"]["openalex"]["relevant"] == 1
    assert record["stopped_reason"] == "error"


def test_acquire_relevant_fetches_them_later(tmp_path):
    with _fake_openalex([_oa(1), _oa(2)]):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", no_fetch=True))
    with patch(RESOLVE, side_effect=[_fetch_ok(), AccessResult(status="needs_manual")]), \
         patch(f"{D}.load_relevance_model") as model, patch(f"{OA}.resolve_works") as search, \
         patch(f"{D}.sync_to_zotero") as sync:
        out = _main("--acquire-relevant", "--articles-dir", str(tmp_path), "--zotero")
    model.assert_not_called()
    search.assert_not_called()
    assert _statuses(tmp_path) == {"10.1/1": "fetched", "10.1/2": "needs_manual"}
    assert "Fetched: 1" in out and "Needs manual download: 1" in out
    assert (tmp_path / "needs_manual_downloads.md").exists()
    record = load_runs(tmp_path)[-1]
    assert record["query"] is None
    assert record["counts"]["openalex"] == {"fetch_attempted": 2, "fetched": 1, "needs_manual": 1}


def test_acquire_relevant_honours_the_time_budget(tmp_path):
    with _fake_openalex([_oa(1)]):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", no_fetch=True))
    with patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]), patch(RESOLVE) as access:
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com", acquire_relevant=True,
                           time_budget_seconds=1))
    access.assert_not_called()
    assert counts["stopped_reason"] == "time_budget_exhausted"
    assert _statuses(tmp_path) == {"10.1/1": "relevant"}


def test_time_budget_warning_names_acquire_relevant(tmp_path, capsys):
    with _fake_openalex([_oa(1)]), patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", time_budget_seconds=1))
    assert "--acquire-relevant" in capsys.readouterr().out


def test_query_file_roundtrip_reproduces_run(tmp_path, capsys):
    query_file = tmp_path / "queries" / "q.json"
    first, second = tmp_path / "a", tmp_path / "b"
    with _fake_openalex([_oa(1)], [_oa(2)]):
        saved = run(_args(articles_dir=str(first), mailto="me@example.com", topic=["climate"],
                          query_file=str(query_file), no_fetch=True))
    assert Query.load(query_file) == Query(topics=["climate"], authors=["Jane Doe"], relevance_prompt="climate",
                                           label="climate")
    capsys.readouterr()
    with _fake_openalex([_oa(1)], [_oa(2)]):
        loaded = run(_args(articles_dir=str(second), mailto="me@example.com", faculty=["Someone Else"],
                           relevance_prompt="other", query_file=str(query_file), no_fetch=True))
    assert loaded == saved
    assert _statuses(first) == _statuses(second)
    assert load_runs(second)[0]["query"] == load_runs(first)[0]["query"]
    assert "--faculty, --relevance-prompt" in capsys.readouterr().out


def test_query_file_runs_from_the_command_line_without_a_topic(tmp_path):
    query_file = tmp_path / "q.json"
    Query(authors=["Jane"], relevance_prompt="climate").save(query_file)
    with _fake_openalex([_oa(1)]):
        out = _main("--query-file", str(query_file), "--no-fetch", "--articles-dir", str(tmp_path))
    assert "Accepted (passed relevance threshold): 1" in out
    assert "ignored" not in out


def test_import_file_runs_without_topic_or_faculty(tmp_path):
    export = tmp_path / "list.csv"
    export.write_text("Title,DOI,Abstract,URL\nImported one,10.9/a,x,\nNameless,,x,\n", encoding="utf-8")
    with _fake_openalex(), patch(f"{OA}.resolve_work_by_title", return_value=None), \
         patch(f"{OA}.resolve_work_by_title_crossref", return_value=None), patch(f"{OA}.resolve_works") as search:
        out = _main("--import-file", str(export), "--import-label", "econlit", "--relevance-prompt", "climate",
                    "--no-fetch", "--articles-dir", str(tmp_path))
    search.assert_not_called()
    statuses = _statuses(tmp_path)
    assert statuses.pop("10.9/a") == "relevant"
    [(key, status)] = statuses.items()
    assert key.startswith("title:") and status == "relevant"
    [record] = load_runs(tmp_path)
    assert record["counts"]["file:econlit"]["found"] == 2 and record["failures"] == []
    assert "Accepted (passed relevance threshold): 2" in out


@pytest.mark.parametrize("argv, expected", [
    ([], ["--topic", "--faculty", "--import-file", "--query-file", "--acquire-relevant"]),
    (["--relevance-prompt", "x"], ["--topic", "--faculty", "--import-file", "--query-file", "--acquire-relevant"]),
    (["--topic", "x"], ["--relevance-prompt", "--query-file", "--retry", "--acquire-relevant"]),
    (["--import-file", "a.ris", "--relevance-prompt", "x"], ["--import-label"]),
    (["--acquire-relevant", "--no-fetch"], ["--no-fetch"]),
])
def test_main_error_messages_list_the_ways_to_run(tmp_path, capsys, argv, expected):
    with pytest.raises(SystemExit):
        _main(*argv, "--articles-dir", str(tmp_path))
    message = capsys.readouterr().err.split("error:", 1)[1]
    for flag in expected:
        assert flag in message


def test_an_unreadable_query_file_is_a_usage_error(tmp_path, capsys):
    query_file = tmp_path / "q.json"
    query_file.write_text("{nope", encoding="utf-8")
    with pytest.raises(SystemExit):
        _main("--query-file", str(query_file), "--articles-dir", str(tmp_path))
    assert "--query-file" in capsys.readouterr().err.split("error:", 1)[1]


# --- review and security fixes ----------------------------------------------------------------------------------

LEAKY = ("GET https://api.openalex.org/authors?mailto=leaky.owner%40example.org&api_key=s3cret failed: "
         "url: /v2/x?email=leaky.owner@example.org (Caused by X)")


def test_source_failures_never_carry_addresses_or_keys(tmp_path, capsys):
    with _fake_openalex(), patch(f"{OA}.resolve_author_id", side_effect=RuntimeError(LEAKY)):
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    written = (tmp_path / ".discovery" / "runs.jsonl").read_text(encoding="utf-8")
    for text in (written, capsys.readouterr().out):
        assert "leaky.owner" not in text and "s3cret" not in text
        assert "mailto=REDACTED" in text and "Caused by X" in text
    assert counts["failed_sources"] == ["openalex"]


def test_funnel_failure_scrubs_its_reason():
    funnel = Funnel("r", None)
    funnel.failure("x", "u?a=1&apiKey=abc&access_token=def done")
    assert funnel.record()["failures"][0]["reason"] == "u?a=1&apiKey=REDACTED&access_token=REDACTED done"


def test_import_lookup_warnings_are_scrubbed(tmp_path, capsys):
    export = tmp_path / "list.csv"
    export.write_text("Title\nSomething\n", encoding="utf-8")
    boom = RuntimeError(LEAKY)
    with _fake_openalex(), patch(f"{OA}.resolve_work_by_title", side_effect=boom), \
         patch(f"{OA}.resolve_work_by_title_crossref", side_effect=boom):
        _main("--import-file", str(export), "--import-label", "l", "--relevance-prompt", "p", "--no-fetch",
              "--articles-dir", str(tmp_path))
    assert "leaky.owner" not in capsys.readouterr().out


def test_acquire_relevant_honours_check_references(tmp_path):
    works = [_real_work(1, "10.1234/a"), _real_work(2, "10.1234/b", title=OTHER_TITLE)]
    with _fake_openalex(works):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", no_fetch=True))
    with patch(RESOLVE, side_effect=_fetch_ok) as access, patch(f"{D}.make_client", return_value=RecordedRegistry()):
        out = _main("--acquire-relevant", "--check-references", "--articles-dir", str(tmp_path))
    assert access.call_count == 1
    assert _statuses(tmp_path) == {"10.1234/a": "fetched", "10.1234/b": "relevant"}
    assert "10.1234/b" in (tmp_path / ".discovery" / "reference_check.md").read_text(encoding="utf-8")
    assert "Reference check: 1 defective and 0 held" in out
    stages = load_runs(tmp_path)[-1]["counts"]["openalex"]
    assert (stages["identity_confirmed"], stages["identity_held"], stages["fetched"]) == (1, 1, 1)


def test_a_failed_source_exits_nonzero_after_the_summary(tmp_path, capsys):
    export = tmp_path / "list.csv"
    export.write_text("Title,DOI,Abstract\nImported one,10.9/a,x\n", encoding="utf-8")
    with _fake_openalex(), patch(f"{OA}.resolve_author_id", side_effect=RuntimeError("503")), \
         pytest.raises(SystemExit) as exit_info:
        with patch(f"{D}.load_dotenv_override"), patch.dict(os.environ, ENV), \
             patch("sys.argv", ["discover.py", "--faculty", "J", "--import-file", str(export), "--import-label",
                                "l", "--relevance-prompt", "p", "--no-fetch", "--articles-dir", str(tmp_path)]):
            main()
    assert exit_info.value.code == 1
    out = capsys.readouterr().out
    assert "Accepted (passed relevance threshold): 1" in out and "openalex" in out.split("Retrieved")[1]
    assert _statuses(tmp_path) == {"10.9/a": "relevant"}


@pytest.mark.parametrize("name, content", [("missing.ris", None), ("notes.txt", "x")])
def test_a_bad_import_file_is_a_usage_error_before_the_model_loads(tmp_path, capsys, name, content):
    path = tmp_path / name
    if content is not None:
        path.write_text(content, encoding="utf-8")
    with patch(f"{D}.load_relevance_model") as model, pytest.raises(SystemExit) as exit_info:
        _main("--import-file", str(path), "--import-label", "l", "--relevance-prompt", "p",
              "--articles-dir", str(tmp_path))
    assert exit_info.value.code == 2
    assert name in capsys.readouterr().err
    model.assert_not_called()


def test_the_imported_file_is_read_before_the_topics_fill_the_ceiling(tmp_path):
    export = tmp_path / "list.csv"
    export.write_text("Title,DOI,Abstract\nImported one,10.9/a,x\n", encoding="utf-8")
    with _fake_openalex(topic_works=[_oa(1)]):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", faculty=[], topic=["t"], max_results=1,
                  import_file=str(export), import_label="l", no_fetch=True))
    assert list(_statuses(tmp_path)) == ["10.9/a"]


def test_a_record_with_no_identifier_is_recorded_once_and_goes_to_manual_download(tmp_path):
    export = tmp_path / "list.csv"
    export.write_text("Title,Year,Authors,Abstract,URL\nNameless,2020,Jane Doe,x,http://[oops\n", encoding="utf-8")
    args = dict(articles_dir=str(tmp_path), mailto="me@example.com", faculty=[], import_file=str(export),
                import_label="l", no_fetch=True)
    with _fake_openalex(), patch(f"{OA}.resolve_work_by_title", return_value=None), \
         patch(f"{OA}.resolve_work_by_title_crossref", return_value=None):
        run(_args(**args))
        again = run(_args(**args))
    assert (again["already_seen"], again["examined"]) == (1, 0)
    [key] = _statuses(tmp_path)
    assert key.startswith("title:")
    assert load_manifest(manifest_path(tmp_path))[key]["identifiers"] == [key]
    with patch(RESOLVE) as access, patch("discovery.discover_journal_articles.acquire.load_topic_index",
                                          side_effect=OSError("offline")):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", acquire_relevant=True))
    access.assert_not_called()
    entry = load_manifest(manifest_path(tmp_path))[key]
    assert (entry["status"], entry["failure_reason"]) == ("needs_manual", "no_file_offered")
    assert "Nameless" in (tmp_path / "needs_manual_downloads.md").read_text(encoding="utf-8")


def test_title_keys_are_not_looked_up_as_dois(tmp_path):
    from discovery.discover_journal_articles.discover import retry_needs_manual
    from discovery.discover_journal_articles.manifest import record_outcome, save_manifest
    from discovery.discover_journal_articles.snowball import iter_seed_openalex_ids
    key = "title:" + "a" * 40
    manifest = {}
    record_outcome(manifest, key, "needs_manual", folder="misc")
    save_manifest(manifest_path(tmp_path), manifest)
    with patch(f"{D}.resolve_work_by_doi") as lookup:
        counts = retry_needs_manual(_args(articles_dir=str(tmp_path), mailto="me@example.com", retry=[key]))
    assert counts["not_found"] == 1
    lookup.assert_not_called()
    manifest[key]["status"] = "downloaded"
    with patch("discovery.discover_journal_articles.snowball.resolve_work_by_doi") as lookup:
        assert list(iter_seed_openalex_ids(manifest, "me@example.com", None)) == []
    lookup.assert_not_called()


def test_a_missing_query_file_is_named_in_the_usage_error(tmp_path, capsys):
    with pytest.raises(SystemExit):
        _main("--query-file", str(tmp_path / "nope.json"), "--articles-dir", str(tmp_path))
    assert "nope.json does not exist" in capsys.readouterr().err


def test_query_file_use_is_reported_and_unapplied_fields_warned(tmp_path, capsys):
    query_file = tmp_path / "q.json"
    with _fake_openalex():
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", query_file=str(query_file), no_fetch=True))
    assert f"Saved this run's query to {query_file}" in capsys.readouterr().out
    Query(authors=["J"], relevance_prompt="p", year_from=2000, kinds=["report"]).save(query_file)
    with _fake_openalex():
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", query_file=str(query_file), no_fetch=True))
    out = capsys.readouterr().out
    assert f"Loaded query from {query_file}" in out
    assert "year_from, kinds" in out and "not applied yet" in out


def test_time_budget_warning_says_which_papers_need_a_rerun(tmp_path, capsys):
    with _fake_openalex([_real_work(1, "10.1234/a")]), patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]), \
         patch(f"{D}.make_client", return_value=RecordedRegistry()):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", time_budget_seconds=1,
                  check_references=True))
    assert "rerun the search" in capsys.readouterr().out
    with _fake_openalex([_oa(1)]), patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", time_budget_seconds=1))
    assert "rerun the search" not in capsys.readouterr().out


def test_no_fetch_message_names_the_module_to_run(tmp_path, capsys):
    with _fake_openalex([_oa(1)]):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", no_fetch=True))
    assert "discovery.discover_journal_articles.discover --acquire-relevant" in capsys.readouterr().out


def test_one_record_that_cannot_be_keyed_does_not_stop_the_run(tmp_path, capsys):
    works = [_oa(1, title="", doi=None, openalex_id=""), _oa(2)]
    with _fake_openalex(works):
        counts = run(_args(articles_dir=str(tmp_path), mailto="me@example.com", no_fetch=True))
    assert _statuses(tmp_path) == {"10.1/2": "relevant"}
    assert "not recorded" in capsys.readouterr().out
    assert counts["failed_sources"] == ["openalex"]
    assert "not recorded" in load_runs(tmp_path)[0]["failures"][0]["reason"]


def test_a_paper_merged_within_a_run_is_logged(tmp_path):
    # Two titles, one DOI: the title check does not catch it, the manifest does.
    works = [_real_work(1, "10.1234/a"), _real_work(2, "10.1234/A", title="Mobile money, revised")]
    _run_checked(tmp_path, works)
    assert load_runs(tmp_path)[0]["duplicates"] == [
        {"source": "openalex", "key": "10.1234/A", "title": "Mobile money, revised", "kept": "10.1234/a"}]


def test_retry_looks_up_dois_and_openalex_ids_only(tmp_path):
    keys = ["10.1234/a", "https://openalex.org/W5", "wb:pad1", "https://gao.gov/a", "title:" + "a" * 40]
    save_manifest(manifest_path(tmp_path), {k: {"status": "needs_manual", "title": k} for k in keys})
    with patch(f"{D}.resolve_work_by_doi", return_value=_real_work(1, "10.1234/a")) as by_doi, \
         patch(f"{D}.resolve_work_by_openalex_id", return_value=_real_work(5, "10.1234/five")) as by_id, \
         patch(f"{D}.resolve_full_text",
               return_value=AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")):
        counts = retry_needs_manual(_args(articles_dir=str(tmp_path), mailto="me@example.com", retry=keys))
    assert [c.args[0] for c in by_doi.call_args_list] == ["10.1234/a"]
    assert [c.args[0] for c in by_id.call_args_list] == ["https://openalex.org/W5"]
    assert counts == {"fetched": 2, "needs_manual": 0, "not_found": 3}
    entry = load_manifest(manifest_path(tmp_path))["https://openalex.org/W5"]
    assert (tmp_path / entry["folder"] / entry["pdf_name"]).exists()


def _cut_off_run(tmp_path, works, **overrides):
    """A run whose time budget is gone before the first paper is tried."""
    with _fake_openalex(works), patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]), patch(RESOLVE):
        return run(_args(articles_dir=str(tmp_path), mailto="me@example.com", time_budget_seconds=1, **overrides))


def _search_run(tmp_path, works=(), **overrides):
    with _fake_openalex(works), patch(RESOLVE, side_effect=_fetch_ok):
        return run(_args(articles_dir=str(tmp_path), mailto="me@example.com", **overrides))


def test_the_next_search_run_fetches_what_the_time_budget_left(tmp_path, capsys):
    _cut_off_run(tmp_path, [_oa(1)])
    counts = _search_run(tmp_path, [_oa(2)])
    assert _statuses(tmp_path) == {"10.1/1": "fetched", "10.1/2": "fetched"}
    assert (counts["carried_over"], counts["fetched"], counts["accepted"]) == (1, 2, 1)
    assert "earlier run" in capsys.readouterr().out
    stages = load_runs(tmp_path)[-1]["counts"]
    assert stages["openalex (carried over)"] == {"fetch_attempted": 1, "fetched": 1}
    assert stages["openalex"]["fetched"] == 1
    assert "fetch_pending" not in load_manifest(manifest_path(tmp_path))["10.1/1"]


def test_papers_deferred_with_no_fetch_are_not_carried_over(tmp_path):
    _search_run(tmp_path, [_oa(1)], no_fetch=True)
    counts = _search_run(tmp_path, [_oa(2)])
    assert _statuses(tmp_path) == {"10.1/1": "relevant", "10.1/2": "fetched"}
    assert counts["carried_over"] == 0


def test_a_no_fetch_run_leaves_leftovers_alone(tmp_path):
    _cut_off_run(tmp_path, [_oa(1)])
    _search_run(tmp_path, [], no_fetch=True)
    assert _statuses(tmp_path) == {"10.1/1": "relevant"}
    _search_run(tmp_path)
    assert _statuses(tmp_path) == {"10.1/1": "fetched"}


def test_carried_over_papers_get_the_reference_check_and_a_held_one_is_dropped_from_the_queue(tmp_path):
    works = [_real_work(1, "10.1234/a"), _real_work(2, "10.1234/b", title=OTHER_TITLE)]
    _cut_off_run(tmp_path, works)
    with patch(f"{D}.make_client", return_value=RecordedRegistry()):
        counts = _search_run(tmp_path, check_references=True)
    assert _statuses(tmp_path) == {"10.1234/a": "fetched", "10.1234/b": "relevant"}
    assert counts["reference_defect"] == 1
    assert "10.1234/b" in (tmp_path / ".discovery" / "reference_check.md").read_text(encoding="utf-8")
    _search_run(tmp_path)  # without the check: the held paper must not slip through
    assert _statuses(tmp_path)["10.1234/b"] == "relevant"


def test_a_reference_check_cut_off_queues_nothing_new(tmp_path, capsys):
    _search_run(tmp_path, [_oa(1)], no_fetch=True)
    with patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]), patch(f"{D}.make_client"), patch(RESOLVE):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", acquire_relevant=True,
                  check_references=True, time_budget_seconds=1))
    _search_run(tmp_path)  # no check asked for: an unchecked, deferred paper stays put
    assert _statuses(tmp_path) == {"10.1/1": "relevant"}


def test_a_held_paper_is_not_queued_again_by_a_repeat_check(tmp_path):
    works = [_real_work(2, "10.1234/b", title=OTHER_TITLE)]
    _search_run(tmp_path, works, no_fetch=True)
    with patch(f"{D}.make_client", return_value=RecordedRegistry()), patch(RESOLVE):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", acquire_relevant=True, check_references=True))
    with patch(f"{D}.time.monotonic", side_effect=[0.0, 100.0]), patch(f"{D}.make_client"), patch(RESOLVE):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com", acquire_relevant=True,
                  check_references=True, time_budget_seconds=1))
    _search_run(tmp_path)
    assert _statuses(tmp_path) == {"10.1234/b": "relevant"}


def test_a_paper_is_queued_on_disk_before_fetching_starts(tmp_path):
    seen = {}

    def peek(*a, **kw):
        seen.update(load_manifest(manifest_path(tmp_path))["10.1/1"])
        return _fetch_ok()

    with _fake_openalex([_oa(1)]), patch(RESOLVE, side_effect=peek):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    assert seen["fetch_pending"] is True


def test_a_download_that_raises_does_not_block_the_queue(tmp_path, capsys):
    with _fake_openalex([_oa(1), _oa(2)]), patch(RESOLVE, side_effect=[ValueError("bad page"), _fetch_ok()]):
        run(_args(articles_dir=str(tmp_path), mailto="me@example.com"))
    assert _statuses(tmp_path) == {"10.1/1": "needs_manual", "10.1/2": "fetched"}
    assert "bad page" in capsys.readouterr().out


def test_a_registry_outage_keeps_a_leftover_queued(tmp_path):
    _cut_off_run(tmp_path, [_real_work(1, "10.1234/a")])
    with patch(f"{D}.make_client"), \
         patch("discovery.discover_journal_articles.reference_gate.check", side_effect=RuntimeError("503")):
        _search_run(tmp_path, check_references=True)
    assert load_manifest(manifest_path(tmp_path))["10.1234/a"]["fetch_pending"] is True
    with patch(f"{D}.make_client", return_value=RecordedRegistry()):
        _search_run(tmp_path, check_references=True)
    assert _statuses(tmp_path) == {"10.1234/a": "fetched"}


def test_an_unreachable_registry_keeps_a_leftover_queued(tmp_path):
    class Unreachable:
        def get(self, url):
            raise urllib.error.URLError("outage")

    _cut_off_run(tmp_path, [_real_work(1, "10.1234/a")])
    with patch(f"{D}.make_client", return_value=Unreachable()):
        _search_run(tmp_path, check_references=True)
    entry = load_manifest(manifest_path(tmp_path))["10.1234/a"]
    assert (entry["status"], entry.get("fetch_pending")) == ("relevant", True)


def _quota(remaining):
    return {"daily_budget_usd": 1, "daily_remaining_usd": remaining, "resets_at": "2026-12-29T07:05:00.000Z"}


def test_a_search_run_reports_the_openalex_budget_and_warns_when_low(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "k")
    with patch(f"{D}.openalex_quota", side_effect=[_quota(0.15), _quota(0.12)]):
        _search_run(tmp_path, [_oa(1)])
    out = capsys.readouterr().out
    assert out.count("WARNING: OpenAlex budget is below") == 2  # before the search and after it
    assert "$0.120 of $1.00 left" in out


def test_without_a_key_a_run_makes_no_budget_request(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    with patch(f"{D}.openalex_quota", side_effect=AssertionError("asked")):
        _search_run(tmp_path, [_oa(1)])
