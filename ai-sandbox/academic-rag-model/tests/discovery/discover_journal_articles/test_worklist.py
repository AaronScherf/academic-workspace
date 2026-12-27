import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from discovery.discover_journal_articles.worklist import (
    read_marks,
    write_metadata_audit_flags_worklist,
    write_needs_manual_worklist,
    write_snowball_candidates_worklist,
)


class TestTickedKeyAsDoi(unittest.TestCase):
    def test_only_a_doi_key_is_searched_for_as_a_doi(self):
        keys = {"10.1/abc": "10.1/abc", "wb:pad1": None, "https://e.org/r": None}
        for key, expected in keys.items():
            manifest = {key: {"status": "needs_manual", "title": "T", "doi_url": "https://e.org/link"}}
            with tempfile.TemporaryDirectory() as tmp:
                (Path(tmp) / "needs_manual_downloads.md").write_text("- [x] [T](https://e.org/link)\n", encoding="utf-8")
                with patch("discovery.discover_journal_articles.worklist.is_confirmed_downloaded",
                           return_value=None) as confirm:
                    write_needs_manual_worklist(manifest, tmp)
            self.assertEqual(confirm.call_args.args[0], expected, key)


class TestWriteNeedsManualWorklist(unittest.TestCase):
    def test_writes_titled_links_with_target_folder(self):
        manifest = {
            "10.1/abc": {
                "status": "needs_manual", "title": "A Paper", "folder": "mobile-money",
                "doi_url": "https://doi.org/10.1/abc",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)

            self.assertEqual(path, Path(tmp) / "needs_manual_downloads.md")
            content = path.read_text(encoding="utf-8")
            self.assertIn("[A Paper](https://doi.org/10.1/abc)", content)
            self.assertIn("research/journal-articles/mobile-money/", content)

    def test_excludes_fetched_entries(self):
        manifest = {
            "10.1/fetched": {"status": "fetched", "title": "Already Got This", "folder": "x"},
            "10.1/manual": {"status": "needs_manual", "title": "Still Need This", "folder": "x"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("Already Got This", content)
            self.assertIn("Still Need This", content)

    def test_falls_back_to_doi_link_without_stored_metadata(self):
        # Entries recorded before metadata capture existed -- no title,
        # no doi_url, no folder stored. Must still produce a usable link.
        manifest = {"10.1/bare": {"status": "needs_manual"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("[10.1/bare](https://doi.org/10.1/bare)", content)

    def test_falls_back_to_openalex_link_for_non_doi_key(self):
        manifest = {"https://openalex.org/W1": {"status": "needs_manual"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("[https://openalex.org/W1](https://openalex.org/W1)", content)

    def test_no_folder_recorded_shows_placeholder(self):
        manifest = {"10.1/abc": {"status": "needs_manual", "title": "A Paper"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("no folder recorded yet", content)

    def test_excludes_stale_dataset_type_entries(self):
        # Entries recorded before the discovery.py dataset-type filter
        # existed (RCT registrations, replication-data records) may still
        # carry a backfilled work_type -- these were never real papers
        # and shouldn't clutter a click-through worklist.
        manifest = {
            "10.1/rct": {"status": "needs_manual", "title": "A Trial Registration", "work_type": "dataset"},
            "10.1/real": {"status": "needs_manual", "title": "A Real Paper", "work_type": "article"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("A Trial Registration", content)
            self.assertIn("A Real Paper", content)

    def test_empty_manifest_still_writes_a_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist({}, tmp)
            self.assertTrue(path.exists())

    def test_writes_unchecked_checkbox_by_default(self):
        manifest = {"10.1/abc": {"status": "needs_manual", "title": "A Paper", "doi_url": "https://doi.org/10.1/abc"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("- [ ] [A Paper](https://doi.org/10.1/abc)", content)

    def test_preserves_checked_state_across_regeneration(self):
        # Per user request 2026-09-02: the worklist is regenerated on
        # every discover run, so a user manually checking a box (to track
        # "I've downloaded this one" before conversion confirms it) must
        # survive the next regeneration, not get silently wiped.
        manifest = {"10.1/abc": {"status": "needs_manual", "title": "A Paper", "doi_url": "https://doi.org/10.1/abc"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            checked_content = path.read_text(encoding="utf-8").replace(
                "- [ ] [A Paper]", "- [x] [A Paper]"
            )
            path.write_text(checked_content, encoding="utf-8")

            write_needs_manual_worklist(manifest, tmp)

            self.assertIn("- [x] [A Paper](https://doi.org/10.1/abc)", path.read_text(encoding="utf-8"))

    def test_new_entry_defaults_unchecked_even_when_others_are_checked(self):
        manifest = {"10.1/abc": {"status": "needs_manual", "title": "A Paper", "doi_url": "https://doi.org/10.1/abc"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            path.write_text(
                path.read_text(encoding="utf-8").replace("- [ ] [A Paper]", "- [x] [A Paper]"),
                encoding="utf-8",
            )

            manifest["10.1/new"] = {"status": "needs_manual", "title": "New Paper", "doi_url": "https://doi.org/10.1/new"}
            write_needs_manual_worklist(manifest, tmp)

            content = path.read_text(encoding="utf-8")
            self.assertIn("- [x] [A Paper](https://doi.org/10.1/abc)", content)
            self.assertIn("- [ ] [New Paper](https://doi.org/10.1/new)", content)


class TestWriteSnowballCandidatesWorklist(unittest.TestCase):
    def test_writes_titled_links_with_target_folder(self):
        manifest = {
            "10.1/abc": {
                "status": "proposed", "title": "A Candidate", "folder": "business",
                "doi_url": "https://doi.org/10.1/abc",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_snowball_candidates_worklist(manifest, tmp)

            self.assertEqual(path, Path(tmp) / "snowball_candidates.md")
            content = path.read_text(encoding="utf-8")
            self.assertIn("- [ ] [A Candidate](https://doi.org/10.1/abc)", content)
            self.assertIn("research/journal-articles/business/", content)

    def test_flags_title_only_scores_as_weaker_signal(self):
        manifest = {
            "10.1/abc": {
                "status": "proposed", "title": "A Candidate", "folder": "business",
                "doi_url": "https://doi.org/10.1/abc", "relevance_score": 0.55, "scored_from": "title",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_snowball_candidates_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("0.55 (scored from title only, no abstract)", content)

    def test_handles_none_relevance_score_gracefully(self):
        # Confirmed live 2026-09-02: select_relevant_works() can hand back
        # a ScoredWork with score=None (a filler candidate with no
        # abstract to score), and propose() records that None straight
        # into relevance_score -- formatting it as a float must not crash.
        manifest = {
            "10.1/abc": {
                "status": "proposed", "title": "A Candidate", "folder": "business",
                "doi_url": "https://doi.org/10.1/abc", "relevance_score": None,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_snowball_candidates_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("A Candidate", content)
            self.assertNotIn("Relevance score: None", content)

    def test_shows_relevance_score_and_cited_seed_when_present(self):
        manifest = {
            "10.1/abc": {
                "status": "proposed", "title": "A Candidate", "folder": "business",
                "doi_url": "https://doi.org/10.1/abc", "relevance_score": 0.62,
                "cites_seed": "10.1/seed-paper",
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_snowball_candidates_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("0.62", content)
            self.assertIn("10.1/seed-paper", content)

    def test_excludes_needs_manual_entries(self):
        manifest = {
            "10.1/manual": {"status": "needs_manual", "title": "Not This One"},
            "10.1/proposed": {"status": "proposed", "title": "This One"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_snowball_candidates_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("Not This One", content)
            self.assertIn("This One", content)

    def test_preserves_checked_state_across_regeneration(self):
        manifest = {
            "10.1/abc": {"status": "proposed", "title": "A Candidate", "doi_url": "https://doi.org/10.1/abc"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_snowball_candidates_worklist(manifest, tmp)
            path.write_text(
                path.read_text(encoding="utf-8").replace("- [ ] [A Candidate]", "- [x] [A Candidate]"),
                encoding="utf-8",
            )

            write_snowball_candidates_worklist(manifest, tmp)

            self.assertIn("- [x] [A Candidate](https://doi.org/10.1/abc)", path.read_text(encoding="utf-8"))

    def test_needs_manual_and_snowball_worklists_track_checks_independently(self):
        manifest = {
            "10.1/manual": {"status": "needs_manual", "title": "Manual One", "doi_url": "https://doi.org/10.1/manual"},
            "10.1/proposed": {"status": "proposed", "title": "Proposed One", "doi_url": "https://doi.org/10.1/proposed"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            manual_path = write_needs_manual_worklist(manifest, tmp)
            snowball_path = write_snowball_candidates_worklist(manifest, tmp)

            manual_path.write_text(
                manual_path.read_text(encoding="utf-8").replace("- [ ] [Manual One]", "- [x] [Manual One]"),
                encoding="utf-8",
            )

            write_needs_manual_worklist(manifest, tmp)
            write_snowball_candidates_worklist(manifest, tmp)

            self.assertIn("- [x] [Manual One]", manual_path.read_text(encoding="utf-8"))
            self.assertIn("- [ ] [Proposed One]", snowball_path.read_text(encoding="utf-8"))


class TestWriteMetadataAuditFlagsWorklist(unittest.TestCase):
    def test_only_entries_with_flags_appear(self):
        manifest = {
            "10.1/flagged": {
                "status": "fetched", "title": "Flagged Paper", "doi_url": "https://doi.org/10.1/flagged",
                "audit_flags": [{"type": "title_mismatch", "detail": "stored title not found in text"}],
            },
            "10.1/clean": {"status": "fetched", "title": "Clean Paper", "audited_at": "2026-09-03T00:00:00+00:00"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_metadata_audit_flags_worklist(manifest, tmp)
            self.assertEqual(path, Path(tmp) / "metadata_audit_flags.md")
            content = path.read_text(encoding="utf-8")
            self.assertIn("Flagged Paper", content)
            self.assertNotIn("Clean Paper", content)

    def test_shows_flag_detail(self):
        manifest = {
            "10.1/flagged": {
                "status": "fetched", "title": "Flagged Paper", "doi_url": "https://doi.org/10.1/flagged",
                "audit_flags": [{"type": "author_mismatch", "detail": "none of ['A. Nobody'] found in text"}],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_metadata_audit_flags_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("author_mismatch", content)
            self.assertIn("none of ['A. Nobody'] found in text", content)

    def test_preserves_checked_state_across_regeneration(self):
        manifest = {
            "10.1/flagged": {
                "status": "fetched", "title": "Flagged Paper", "doi_url": "https://doi.org/10.1/flagged",
                "audit_flags": [{"type": "doi_mismatch", "detail": "..."}],
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = write_metadata_audit_flags_worklist(manifest, tmp)
            path.write_text(
                path.read_text(encoding="utf-8").replace("- [ ] [Flagged Paper]", "- [x] [Flagged Paper]"),
                encoding="utf-8",
            )
            write_metadata_audit_flags_worklist(manifest, tmp)
            self.assertIn("- [x] [Flagged Paper]", path.read_text(encoding="utf-8"))

    def test_empty_manifest_still_writes_a_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_metadata_audit_flags_worklist({}, tmp)
            self.assertTrue(path.exists())



class SafeRowTest(unittest.TestCase):
    def test_a_key_that_is_not_a_doi_gets_no_doi_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {k: {"status": "needs_manual", "title": k} for k in ("wb:pad1", "world bank:pad 2")}
            text = write_needs_manual_worklist(manifest, tmp).read_text(encoding="utf-8")
            self.assertNotIn("doi.org", text)
            self.assertEqual(text.count("No link recorded"), 2)
            path = Path(tmp) / "needs_manual_downloads.md"
            path.write_text(text.replace("- [ ]", "- [u]"), encoding="utf-8")
            self.assertEqual(read_marks(manifest, path), {"wb:pad1": "u", "world bank:pad 2": "u"})

    def test_a_newline_in_a_title_cannot_forge_a_checked_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {"10.1/a": {"status": "needs_manual", "title": "A\n- [u] [B](https://doi.org/10.1/b)"},
                        "10.1/b": {"status": "needs_manual", "title": "B", "cites_seed": "s\n- [x] [c](https://x.org)"}}
            path = write_needs_manual_worklist(manifest, tmp)
            self.assertEqual(read_marks(manifest, path), {})
            self.assertNotIn("\n- [x]", path.read_text(encoding="utf-8"))

    def test_a_mark_survives_a_row_link_going_back_to_plain(self):
        url = "https://example.org/reports"
        manifest = {k: {"status": "needs_manual", "title": k, "doi_url": url} for k in ("a", "b")}
        with tempfile.TemporaryDirectory() as tmp:
            path = write_needs_manual_worklist(manifest, tmp)
            path.write_text(path.read_text(encoding="utf-8").replace("- [ ] [a]", "- [x] [a]"), encoding="utf-8")
            del manifest["b"]
            self.assertEqual(read_marks(manifest, path), {"a": "x"})


if __name__ == "__main__":
    unittest.main()


class TestWorklistMarks(unittest.TestCase):
    """[x] (downloaded) and [u] (decided not relevant) rows leave the list on regeneration."""

    ENTRY = {"status": "needs_manual", "title": "A Paper", "folder": "mobile-money",
             "doi_url": "https://doi.org/10.1/abc"}

    def _marked(self, tmp, mark):
        from discovery.discover_journal_articles.manifest import load_manifest, manifest_path, save_manifest
        manifest = {"10.1/abc": dict(self.ENTRY), "10.1/other": dict(self.ENTRY, title="Other Paper",
                                                                        doi_url="https://doi.org/10.1/other")}
        path = write_needs_manual_worklist(manifest, tmp)
        save_manifest(manifest_path(tmp), manifest)
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace("- [ ] [A Paper]", f"- [{mark}] [A Paper]"), encoding="utf-8")
        return manifest, path

    def _converted(self, tmp, body):
        md = Path(tmp) / "mobile-money" / "processed_outputs" / "got.md"
        md.parent.mkdir(parents=True)
        md.write_text(body, encoding="utf-8")

    def _reload(self, tmp):
        from discovery.discover_journal_articles.manifest import load_manifest, manifest_path
        return load_manifest(manifest_path(tmp))

    def test_ticked_confirmed_paper_is_dropped_and_saved(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, path = self._marked(tmp, "x")
            self._converted(tmp, "Real text of the paper. doi: 10.1/abc")
            write_needs_manual_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("A Paper", content)
            self.assertIn("Other Paper", content)
            self.assertEqual(self._reload(tmp)["10.1/abc"]["status"], "downloaded")

    def test_ticked_unconfirmed_paper_stays_with_a_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, path = self._marked(tmp, "x")
            self._converted(tmp, "A different paper entirely.")
            write_needs_manual_worklist(manifest, tmp)
            content = path.read_text(encoding="utf-8")
            self.assertIn("- [x] [A Paper]", content)
            self.assertIn("Ticked, but not found in converted papers yet", content)
            self.assertEqual(self._reload(tmp)["10.1/abc"]["status"], "needs_manual")

    def test_u_row_is_dropped_and_marked_skipped_across_regenerations(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, path = self._marked(tmp, "u")
            write_needs_manual_worklist(manifest, tmp)
            self.assertNotIn("A Paper", path.read_text(encoding="utf-8"))
            self.assertEqual(self._reload(tmp)["10.1/abc"]["status"], "skipped_irrelevant")
            write_needs_manual_worklist(self._reload(tmp), tmp)
            self.assertNotIn("A Paper", path.read_text(encoding="utf-8"))

    def test_skipped_paper_is_not_rediscovered(self):
        from discovery.discover_journal_articles.discovery import Work
        from discovery.discover_journal_articles.manifest import skip_already_seen
        with tempfile.TemporaryDirectory() as tmp:
            manifest, _ = self._marked(tmp, "u")
            write_needs_manual_worklist(manifest, tmp)
            work = Work(openalex_id="W1", doi="10.1/abc", title="A Paper", authors=[], year=2020, abstract=None)
            counts = {"already_seen": 0}
            self.assertEqual(list(skip_already_seen([work], self._reload(tmp), counts)), [])
            self.assertEqual(counts["already_seen"], 1)

    def test_unmarked_rows_are_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest, path = self._marked(tmp, " ")
            write_needs_manual_worklist(manifest, tmp)
            self.assertIn("A Paper", path.read_text(encoding="utf-8"))
            self.assertEqual(self._reload(tmp)["10.1/abc"]["status"], "needs_manual")


class TestTitleKeyRows(unittest.TestCase):
    KEY = "title:" + "a" * 40

    def _manifest(self):
        return {self.KEY: {"status": "needs_manual", "title": "Nameless report", "kind": "report",
                           "folder": "misc"}}

    def test_row_makes_no_doi_link_and_a_u_mark_is_applied(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self._manifest()
            path = write_needs_manual_worklist(manifest, tmp)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("doi.org", text)
            self.assertIn(f"- [ ] [Nameless report]({self.KEY})", text)
            self.assertIn("No DOI", text)
            self.assertIn("search for the title", text)
            path.write_text(text.replace("- [ ]", "- [u]"), encoding="utf-8")
            write_needs_manual_worklist(manifest, tmp)
            self.assertEqual(manifest[self.KEY]["status"], "skipped_irrelevant")

    def test_the_key_is_never_used_as_a_doi(self):
        from discovery.discover_journal_articles.manual_identity import _doi_of
        self.assertIsNone(_doi_of(self.KEY, self._manifest()[self.KEY]))


class TestSharedLinks(unittest.TestCase):
    PAGE = "https://repo.org/search"

    def _manifest(self, *titles):
        return {f"{self.PAGE}#{i}" if i else self.PAGE: {"status": "needs_manual", "title": t, "doi_url": self.PAGE}
                for i, t in enumerate(titles)}

    def _mark(self, path, title, mark):
        text = path.read_text(encoding="utf-8")
        self.assertIn(f"- [ ] [{title}]", text)
        path.write_text(text.replace(f"- [ ] [{title}]", f"- [{mark}] [{title}]"), encoding="utf-8")

    def test_a_mark_applies_to_its_own_row_only(self):
        for titles in (("Water", "Roads"), ("Same", "Same")):
            with tempfile.TemporaryDirectory() as tmp:
                manifest = self._manifest(*titles)
                path = write_needs_manual_worklist(manifest, tmp)
                rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("- [")]
                self.assertEqual(len({r.rsplit("(", 1)[1] for r in rows}), 2)
                path.write_text(path.read_text(encoding="utf-8").replace("- [ ]", "- [u]", 1), encoding="utf-8")
                write_needs_manual_worklist(manifest, tmp)
                self.assertEqual(sorted(e["status"] for e in manifest.values()), ["needs_manual", "skipped_irrelevant"])
                text = path.read_text(encoding="utf-8")
                self.assertEqual((text.count("- [ ] ["), text.count("- [x] [")), (1, 0))

    def test_a_tick_survives_its_neighbour_leaving_the_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self._manifest("Water", "Roads")
            path = write_needs_manual_worklist(manifest, tmp)
            self._mark(path, "Water", "u")
            self._mark(path, "Roads", "x")
            for _ in range(2):
                write_needs_manual_worklist(manifest, tmp)
                self.assertIn("- [x] [Roads]", path.read_text(encoding="utf-8"))

    def test_an_older_file_with_shared_plain_links_is_matched_by_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self._manifest("Water", "Roads")
            (Path(tmp) / "needs_manual_downloads.md").write_text(
                f"- [u] [Water]({self.PAGE})\n- [ ] [Roads]({self.PAGE})\n", encoding="utf-8")
            write_needs_manual_worklist(manifest, tmp)
            self.assertEqual([e["status"] for e in manifest.values()], ["skipped_irrelevant", "needs_manual"])

    def test_a_mark_made_before_a_second_document_arrived_is_not_shared(self):
        for titles in (("Water", "Roads"), ("Same", "Same")):
            with tempfile.TemporaryDirectory() as tmp:
                manifest = self._manifest(*titles)
                (Path(tmp) / "needs_manual_downloads.md").write_text(
                    f"- [u] [Water]({self.PAGE})\n- [u] [Same]({self.PAGE})\n", encoding="utf-8")
                write_needs_manual_worklist(manifest, tmp)
                self.assertEqual(list(manifest.values())[1]["status"], "needs_manual")

    def test_a_unique_link_is_plain_and_its_mark_survives_a_new_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self._manifest("New title")
            path = Path(tmp) / "needs_manual_downloads.md"
            path.write_text(f"- [x] [Old title]({self.PAGE})\n", encoding="utf-8")
            write_needs_manual_worklist(manifest, tmp)
            self.assertIn(f"- [x] [New title]({self.PAGE})", path.read_text(encoding="utf-8"))
