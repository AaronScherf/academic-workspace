import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from tools.audit_metadata import check_authors, check_title, resolve_paper_paths, select_audit_targets


class TestSelectAuditTargets(unittest.TestCase):
    def test_includes_fetched_and_downloaded_without_audited_at(self):
        manifest = {
            "10.1/a": {"status": "fetched"},
            "10.1/b": {"status": "downloaded"},
        }
        targets = select_audit_targets(manifest, recheck_all=False)
        self.assertEqual({k for k, _ in targets}, {"10.1/a", "10.1/b"})

    def test_excludes_needs_manual_and_proposed(self):
        manifest = {
            "10.1/a": {"status": "needs_manual"},
            "10.1/b": {"status": "proposed"},
        }
        targets = select_audit_targets(manifest, recheck_all=False)
        self.assertEqual(targets, [])

    def test_skips_already_audited_by_default(self):
        manifest = {
            "10.1/a": {"status": "fetched", "audited_at": "2026-09-01T00:00:00+00:00"},
            "10.1/b": {"status": "fetched"},
        }
        targets = select_audit_targets(manifest, recheck_all=False)
        self.assertEqual([k for k, _ in targets], ["10.1/b"])

    def test_recheck_all_includes_already_audited(self):
        manifest = {"10.1/a": {"status": "fetched", "audited_at": "2026-09-01T00:00:00+00:00"}}
        targets = select_audit_targets(manifest, recheck_all=True)
        self.assertEqual([k for k, _ in targets], ["10.1/a"])


class TestResolvePaperPaths(unittest.TestCase):
    def test_fetched_entry_derives_deterministic_paths(self):
        entry = {"status": "fetched", "folder": "business"}
        pdf_path, md_path = resolve_paper_paths("/articles", "10.1/some-paper", entry)
        self.assertEqual(pdf_path, Path("/articles/business/10-1-some-paper.pdf"))
        self.assertEqual(md_path, Path("/articles/business/processed_outputs/10-1-some-paper.md"))

    def test_fetched_entry_without_folder_returns_none_none(self):
        entry = {"status": "fetched"}
        self.assertEqual(resolve_paper_paths("/articles", "10.1/x", entry), (None, None))

    def test_downloaded_entry_uses_matched_md_path(self):
        entry = {"status": "downloaded", "matched_md_path": "/articles/physics/processed_outputs/weird-name.md"}
        pdf_path, md_path = resolve_paper_paths("/articles", "10.1/x", entry)
        self.assertEqual(md_path, Path("/articles/physics/processed_outputs/weird-name.md"))
        self.assertEqual(pdf_path, Path("/articles/physics/weird-name.pdf"))

    def test_downloaded_entry_without_matched_md_path_returns_none_none(self):
        entry = {"status": "downloaded"}
        self.assertEqual(resolve_paper_paths("/articles", "10.1/x", entry), (None, None))


class TestCheckTitle(unittest.TestCase):
    def test_none_when_title_found_in_text(self):
        entry = {"title": "Causal Inference from Hypothetical Evaluations"}
        text = "CAUSAL INFERENCE, FROM Hypothetical-Evaluations!! An abstract follows."
        self.assertIsNone(check_title(entry, text))

    def test_flags_when_title_not_found(self):
        entry = {"title": "A Title That Was Never Printed"}
        text = "This paper is actually about something completely different."
        flag = check_title(entry, text)
        self.assertEqual(flag["type"], "title_mismatch")
        self.assertIn("A Title That Was Never Printed", flag["detail"])

    def test_none_when_no_title_stored(self):
        self.assertIsNone(check_title({}, "any text"))


class TestCheckAuthors(unittest.TestCase):
    def test_none_when_an_author_surname_found(self):
        entry = {"authors": ["Daniel Bjorkegren", "Jane Smith"]}
        text = "This paper, by Bjorkegren and coauthors, studies mobile money."
        self.assertIsNone(check_authors(entry, text))

    def test_flags_when_no_author_found_at_all(self):
        entry = {"authors": ["A. Nobody", "B. Nobody"]}
        text = "This paper was actually written by someone else entirely."
        flag = check_authors(entry, text)
        self.assertEqual(flag["type"], "author_mismatch")

    def test_none_when_no_authors_stored(self):
        self.assertIsNone(check_authors({}, "any text"))


from unittest.mock import patch

from core.indexer.index_card import compute_file_id, load_courses, load_shard, save_shard
from tools.audit_metadata import apply_folder_correction, check_folder, find_loose_papers


def _fake_work(concepts):
    from discovery.discover_journal_articles.discovery import Work
    return Work(openalex_id="https://openalex.org/W1", doi="10.1/abc", title="T",
                authors=[], year=2024, abstract=None, concepts=concepts)


class TestCheckFolder(unittest.TestCase):
    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_no_mismatch_when_folder_already_matches(self, mock_resolve):
        mock_resolve.return_value = _fake_work(["Business"])
        result = check_folder("10.1/abc", {"folder": "business"}, "me@example.com")
        self.assertFalse(result["mismatch"])
        self.assertEqual(result["new_folder"], "business")

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_mismatch_when_concept_now_differs(self, mock_resolve):
        mock_resolve.return_value = _fake_work(["Sociology"])
        result = check_folder("10.1/abc", {"folder": "grasp"}, "me@example.com")
        self.assertTrue(result["mismatch"])
        self.assertEqual(result["new_folder"], "sociology")

    def test_skipped_for_non_doi_key(self):
        result = check_folder("https://openalex.org/W1", {"folder": "misc"}, "me@example.com")
        self.assertFalse(result["mismatch"])
        self.assertIsNotNone(result["error"])

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_error_when_lookup_fails(self, mock_resolve):
        mock_resolve.return_value = None
        result = check_folder("10.1/abc", {"folder": "misc"}, "me@example.com")
        self.assertFalse(result["mismatch"])
        self.assertIsNotNone(result["error"])


class TestApplyFolderCorrection(unittest.TestCase):
    def test_moves_files_and_updates_index_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "misc" / "paper.pdf"
            pdf_path.parent.mkdir(parents=True)
            pdf_path.write_bytes(b"%PDF-1.4 fake")
            meta_path = pdf_path.with_suffix(".meta.json")
            meta_path.write_text("{}", encoding="utf-8")
            md_path = tmp / "misc" / "processed_outputs" / "paper.md"
            md_path.parent.mkdir(parents=True)
            md_path.write_text("content", encoding="utf-8")

            file_id = compute_file_id(str(pdf_path))
            save_shard(str(tmp), "misc", [{"file_id": file_id, "path": "misc/processed_outputs/paper.md",
                                            "source_pdf_path": "misc/paper.pdf", "course": "misc",
                                            "embedding": [1.0], "tags": []}])

            entry = {"folder": "misc"}
            new_pdf, new_md = apply_folder_correction(tmp, str(tmp), entry, pdf_path, md_path, "business")

            self.assertTrue(new_pdf.exists())
            self.assertTrue(new_md.exists())
            self.assertFalse(pdf_path.exists())
            self.assertTrue((tmp / "business" / "paper.meta.json").exists())
            self.assertEqual(entry["folder"], "business")
            self.assertEqual(load_shard(str(tmp), "business")[0]["course"], "business")
            self.assertEqual(load_courses(str(tmp))["business"]["file_count"], 1)

    def test_moves_without_meta_json_for_manually_downloaded_papers(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "misc" / "weird-name.pdf"
            pdf_path.parent.mkdir(parents=True)
            pdf_path.write_bytes(b"%PDF-1.4 fake")
            md_path = tmp / "misc" / "processed_outputs" / "weird-name.md"
            md_path.parent.mkdir(parents=True)
            md_path.write_text("content", encoding="utf-8")

            entry = {"folder": "misc"}
            new_pdf, new_md = apply_folder_correction(tmp, str(tmp), entry, pdf_path, md_path, "sociology")

            self.assertTrue(new_pdf.exists())
            self.assertTrue(new_md.exists())


from tools.audit_metadata import apply_tag_sync, check_tag_sync


class TestCheckTagSync(unittest.TestCase):
    def test_no_mismatch_when_frontmatter_already_matches_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "a.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")
            md_path = tmp / "a.md"
            md_path.write_text("---\ntags: [economics, mobile-money]\n---\n\nBody text.", encoding="utf-8")

            file_id = compute_file_id(str(pdf_path))
            save_shard(str(tmp), "misc", [{"file_id": file_id, "tags": ["economics", "mobile-money"]}])

            result = check_tag_sync(str(tmp), pdf_path, md_path)
            self.assertFalse(result["mismatch"])
            self.assertTrue(result["found_card"])

    def test_mismatch_when_frontmatter_out_of_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "a.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")
            md_path = tmp / "a.md"
            md_path.write_text("---\ntags: []\n---\n\nBody text.", encoding="utf-8")

            file_id = compute_file_id(str(pdf_path))
            save_shard(str(tmp), "misc", [{"file_id": file_id, "tags": ["real-tag"]}])

            result = check_tag_sync(str(tmp), pdf_path, md_path)
            self.assertTrue(result["mismatch"])
            self.assertEqual(result["index_tags"], ["real-tag"])

    def test_no_card_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "a.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")
            md_path = tmp / "a.md"
            md_path.write_text("---\ntags: []\n---\n\nBody text.", encoding="utf-8")

            result = check_tag_sync(str(tmp), pdf_path, md_path)
            self.assertFalse(result["found_card"])
            self.assertFalse(result["mismatch"])

    def test_no_frontmatter_tags_line_skips_gracefully(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf_path = tmp / "a.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 fake")
            md_path = tmp / "a.md"
            md_path.write_text("no frontmatter at all here", encoding="utf-8")

            file_id = compute_file_id(str(pdf_path))
            save_shard(str(tmp), "misc", [{"file_id": file_id, "tags": ["real-tag"]}])

            result = check_tag_sync(str(tmp), pdf_path, md_path)
            self.assertFalse(result["mismatch"])


class TestApplyTagSync(unittest.TestCase):
    def test_rewrites_frontmatter_tags_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            md_path = Path(tmp) / "a.md"
            md_path.write_text("---\nsource_pdf: a.pdf\ntags: []\n---\n\nBody text.", encoding="utf-8")
            apply_tag_sync(md_path, ["economics", "mobile-money"])
            content = md_path.read_text(encoding="utf-8")
            self.assertIn("tags: [economics, mobile-money]", content)
            self.assertIn("Body text.", content)
            self.assertIn("source_pdf: a.pdf", content)


from discovery.discover_journal_articles.manifest import load_manifest, manifest_path, record_outcome, save_manifest
from tools.audit_metadata import audit


def _write_pdf_and_md(folder: Path, stem: str, md_text: str) -> tuple[Path, Path]:
    pdf_path = folder / f"{stem}.pdf"
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(b"%PDF-1.4 fake")
    md_path = folder / "processed_outputs" / f"{stem}.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")
    return pdf_path, md_path


class TestAudit(unittest.TestCase):
    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_clean_paper_gets_audited_with_no_flags(self, mock_resolve):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = "10-1-abc"
            _write_pdf_and_md(
                tmp / "business", stem,
                "---\ntags: []\n---\n\nA Real Paper. DOI: 10.1/abc. By Jane Doe.",
            )
            manifest_file = manifest_path(tmp)
            manifest = load_manifest(manifest_file)
            record_outcome(manifest, "10.1/abc", "fetched", folder="business",
                            metadata={"title": "A Real Paper", "authors": ["Jane Doe"]})
            save_manifest(manifest_file, manifest)

            from discovery.discover_journal_articles.discovery import Work
            mock_resolve.return_value = Work(openalex_id="https://openalex.org/W1", doi="10.1/abc",
                                              title="A Real Paper", authors=[], year=2024, abstract=None,
                                              concepts=["Business"])

            result = audit(tmp, str(tmp), "me@example.com", recheck_all=False)

            self.assertEqual(result["audited"], 1)
            self.assertEqual(result["flagged"], 0)
            updated = load_manifest(manifest_file)
            self.assertIn("audited_at", updated["10.1/abc"])
            self.assertNotIn("audit_flags", updated["10.1/abc"])

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_title_mismatch_gets_flagged_and_written_to_worklist(self, mock_resolve):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = "10-1-abc"
            _write_pdf_and_md(
                tmp / "business", stem,
                "---\ntags: []\n---\n\nCompletely different content. DOI: 10.1/abc.",
            )
            manifest_file = manifest_path(tmp)
            manifest = load_manifest(manifest_file)
            record_outcome(manifest, "10.1/abc", "fetched", folder="business",
                            metadata={"title": "A Title Never Printed", "doi_url": "https://doi.org/10.1/abc"})
            save_manifest(manifest_file, manifest)

            from discovery.discover_journal_articles.discovery import Work
            mock_resolve.return_value = Work(openalex_id="https://openalex.org/W1", doi="10.1/abc",
                                              title="A Title Never Printed", authors=[], year=2024,
                                              abstract=None, concepts=["Business"])

            result = audit(tmp, str(tmp), "me@example.com", recheck_all=False)

            self.assertEqual(result["flagged"], 1)
            updated = load_manifest(manifest_file)
            self.assertEqual(updated["10.1/abc"]["audit_flags"][0]["type"], "title_mismatch")
            worklist = (tmp / "metadata_audit_flags.md").read_text(encoding="utf-8")
            self.assertIn("A Title Never Printed", worklist)

    def test_already_audited_paper_skipped_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            manifest_file = manifest_path(tmp)
            manifest = load_manifest(manifest_file)
            record_outcome(manifest, "10.1/abc", "fetched", folder="business",
                            metadata={"title": "X", "audited_at": "2026-09-01T00:00:00+00:00"})
            save_manifest(manifest_file, manifest)

            result = audit(tmp, str(tmp), "me@example.com", recheck_all=False)
            self.assertEqual(result["audited"], 0)

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_topic_policy_moves_files_and_counts_correction(self, mock_resolve):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = "10-1-abc"
            _write_pdf_and_md(tmp / "grasp", stem, "---\ntags: []\n---\n\nA Real Paper. DOI: 10.1/abc.")
            manifest_file = manifest_path(tmp)
            manifest = load_manifest(manifest_file)
            record_outcome(manifest, "10.1/abc", "fetched", folder="grasp", metadata={"title": "A Real Paper"})
            save_manifest(manifest_file, manifest)

            from discovery.discover_journal_articles.discovery import Work
            mock_resolve.return_value = Work(openalex_id="https://openalex.org/W1", doi="10.1/abc",
                                              title="A Real Paper", authors=[], year=2024, abstract=None,
                                              concepts=["Sociology"])

            result = audit(tmp, str(tmp), "me@example.com", recheck_all=False, folder_policy="topic")

            self.assertEqual(result["folder_corrections"], 1)
            self.assertTrue((tmp / "sociology" / f"{stem}.pdf").exists())
            updated = load_manifest(manifest_file)
            self.assertEqual(updated["10.1/abc"]["folder"], "sociology")


class TestMixedFolderPolicy(unittest.TestCase):
    """The corpus mixes topic folders and project folders; the audit must not force papers into either."""

    def _paper(self, tmp, folder, doi="10.1/abc", **meta):
        stem = doi.replace("/", "-").replace(".", "-")
        _write_pdf_and_md(tmp / folder, stem, "---\ntags: []\n---\n\nA Real Paper. DOI: " + doi + ".")
        manifest = load_manifest(manifest_path(tmp))
        record_outcome(manifest, doi, "fetched", folder=folder, metadata={"title": "A Real Paper", **meta})
        save_manifest(manifest_path(tmp), manifest)
        return stem

    def _resolve(self, mock_resolve, concept="Sociology"):
        from discovery.discover_journal_articles.discovery import Work
        mock_resolve.return_value = Work(openalex_id="https://openalex.org/W1", doi="10.1/abc", title="A Real Paper",
                                         authors=[], year=2024, abstract=None, concepts=[concept])

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_default_audit_suggests_but_moves_nothing(self, mock_resolve):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = self._paper(tmp, "grasp")
            self._resolve(mock_resolve)
            result = audit(tmp, str(tmp), "me@example.com")
            self.assertEqual(result["folder_corrections"], 0)
            self.assertEqual(result["folder_suggestions"], 1)
            self.assertTrue((tmp / "grasp" / f"{stem}.pdf").exists())
            entry = load_manifest(manifest_path(tmp))["10.1/abc"]
            self.assertEqual(entry["folder"], "grasp")
            self.assertEqual(entry["folder_suggestion"], "sociology")

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_project_folder_paper_stays_even_under_the_topic_policy(self, mock_resolve):
        for how in ("list", "entry"):
            with self.subTest(how=how), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                stem = self._paper(tmp, "abca-benefit-cost", **({"folder_kind": "project"} if how == "entry" else {}))
                if how == "list":
                    (tmp / ".discovery").mkdir(exist_ok=True)
                    (tmp / ".discovery" / "project_folders.json").write_text('["abca-benefit-cost"]', encoding="utf-8")
                self._resolve(mock_resolve)
                result = audit(tmp, str(tmp), "me@example.com", folder_policy="topic")
                self.assertEqual((result["folder_corrections"], result["folder_suggestions"]), (0, 0))
                self.assertTrue((tmp / "abca-benefit-cost" / f"{stem}.pdf").exists())
                self.assertNotIn("folder_suggestion", load_manifest(manifest_path(tmp))["10.1/abc"])

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_move_paper_moves_one_paper_into_a_chosen_folder(self, mock_resolve):
        from tools.audit_metadata import move_paper
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = self._paper(tmp, "economics")
            move_paper(tmp, str(tmp), "10.1/abc", "ABCA Benefit Cost", project="abca")
            self.assertTrue((tmp / "abca-benefit-cost" / f"{stem}.pdf").exists())
            self.assertFalse((tmp / "economics" / f"{stem}.pdf").exists())
            self.assertEqual(load_manifest(manifest_path(tmp))["10.1/abc"]["folder"], "abca-benefit-cost")
            self.assertEqual(load_manifest(manifest_path(tmp))["10.1/abc"]["projects"], ["abca"])
            self.assertEqual(json.loads((tmp / ".discovery" / "project_folders.json").read_text()), ["abca-benefit-cost"])

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_a_paper_loose_in_the_root_is_filed_even_under_the_default_policy(self, mock_resolve):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = "10-1-abc"
            _write_pdf_and_md(tmp, stem, "---\ntags: []\n---\n\nA Real Paper. DOI: 10.1/abc.")
            manifest = load_manifest(manifest_path(tmp))
            record_outcome(manifest, "10.1/abc", "downloaded", folder="economics", metadata={
                "title": "A Real Paper", "matched_md_path": str(tmp / "processed_outputs" / f"{stem}.md")})
            save_manifest(manifest_path(tmp), manifest)
            self._resolve(mock_resolve, "Sociology")
            result = audit(tmp, str(tmp), "me@example.com")
            self.assertEqual(result["folder_corrections"], 1)
            self.assertTrue((tmp / "sociology" / f"{stem}.pdf").exists())
            self.assertFalse((tmp / f"{stem}.pdf").exists())

    def test_a_loose_paper_with_no_topic_goes_to_misc(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = "report"
            _write_pdf_and_md(tmp, stem, "---\ntags: []\n---\n\nA Report.")
            manifest = load_manifest(manifest_path(tmp))
            record_outcome(manifest, "https://gao.gov/r", "downloaded", metadata={
                "title": "A Report", "matched_md_path": str(tmp / "processed_outputs" / f"{stem}.md")})
            save_manifest(manifest_path(tmp), manifest)
            audit(tmp, str(tmp), "me@example.com")
            self.assertTrue((tmp / "misc" / f"{stem}.pdf").exists())

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_a_stale_manifest_folder_does_not_hide_a_project_folder(self, mock_resolve):
        # A hand-downloaded paper: the manifest still says the topic folder, the file sits in the project folder.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stem = "10-1-abc"
            _write_pdf_and_md(tmp / "abca-benefit-cost", stem, "---\ntags: []\n---\n\nA Real Paper. DOI: 10.1/abc.")
            manifest = load_manifest(manifest_path(tmp))
            record_outcome(manifest, "10.1/abc", "downloaded", folder="economics", metadata={
                "title": "A Real Paper", "matched_md_path": str(tmp / "abca-benefit-cost" / "processed_outputs" / f"{stem}.md")})
            save_manifest(manifest_path(tmp), manifest)
            (tmp / ".discovery" / "project_folders.json").write_text('["abca-benefit-cost"]', encoding="utf-8")
            self._resolve(mock_resolve)
            result = audit(tmp, str(tmp), "me@example.com", folder_policy="topic")
            self.assertEqual((result["folder_corrections"], result["folder_suggestions"]), (0, 0))
            self.assertTrue((tmp / "abca-benefit-cost" / f"{stem}.pdf").exists())


class TestProjectTag(unittest.TestCase):
    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_a_card_tagged_by_the_literature_profile_is_pinned(self, mock_resolve):
        from core.indexer.index_card import compute_file_id, save_shard
        from discovery.discover_journal_articles.discovery import Work
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf, md = _write_pdf_and_md(tmp / "grasp", "10-1-abc", "---\ntags: []\n---\n\nA Real Paper. DOI: 10.1/abc.")
            manifest = load_manifest(manifest_path(tmp))
            record_outcome(manifest, "10.1/abc", "fetched", folder="grasp", metadata={"title": "A Real Paper"})
            save_manifest(manifest_path(tmp), manifest)
            save_shard(str(tmp), "grasp", [{"file_id": compute_file_id(str(pdf)), "path": "x.md", "course": "grasp",
                                            "research_profile": {"projects": ["evidence-map"]}}])
            mock_resolve.return_value = Work(openalex_id="W1", doi="10.1/abc", title="A Real Paper", authors=[],
                                             year=2024, abstract=None, concepts=["Sociology"])
            result = audit(tmp, str(tmp), "me@example.com", folder_policy="topic")
            self.assertEqual((result["folder_corrections"], result["folder_suggestions"]), (0, 0))
            self.assertTrue(pdf.exists())

    def test_move_with_a_project_tags_manifest_sidecar_and_card(self):
        from core.indexer.index_card import compute_file_id, find_card_by_file_id, save_shard
        from tools.audit_metadata import move_paper
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf, md = _write_pdf_and_md(tmp / "economics", "10-1-abc", "---\ntags: []\n---\n\nA Paper.")
            pdf.with_suffix(".meta.json").write_text('{"title": "A Paper", "doi": "10.1/abc"}', encoding="utf-8")
            manifest = load_manifest(manifest_path(tmp))
            record_outcome(manifest, "10.1/abc", "fetched", folder="economics", metadata={"title": "A Paper"})
            save_manifest(manifest_path(tmp), manifest)
            save_shard(str(tmp), "economics", [{"file_id": compute_file_id(str(pdf)), "path": "economics/processed_outputs/10-1-abc.md",
                                                "course": "economics"}])
            new_pdf, _ = move_paper(tmp, str(tmp), "10.1/abc", "evidence-map", project="evidence-map")
            self.assertEqual(json.loads(new_pdf.with_suffix(".meta.json").read_text(encoding="utf-8"))["projects"],
                             ["evidence-map"])
            self.assertEqual(load_manifest(manifest_path(tmp))["10.1/abc"]["projects"], ["evidence-map"])
            card = find_card_by_file_id(str(tmp), compute_file_id(str(new_pdf)))
            self.assertEqual(card[1]["research_profile"]["projects"], ["evidence-map"])


from discovery.discover_journal_articles import loose_match


class TestLoosePapers(unittest.TestCase):
    def test_unclaimed_pdfs_are_reported_by_state_and_claimed_ones_are_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _write_pdf_and_md(tmp / "business", "10-1-abc", "---\ntags: []\n---\n\nA Real Paper.")
            manifest = load_manifest(manifest_path(tmp))
            record_outcome(manifest, "10.1/abc", "fetched", folder="business", metadata={"title": "A Real Paper"})
            save_manifest(manifest_path(tmp), manifest)
            _write_pdf_and_md(tmp / "economics", "dropped", "---\ntags: []\n---\n\nSomething.")   # transcribed
            (tmp / "fresh.pdf").write_bytes(b"%PDF-1.4 fake")                                       # loose, new
            (tmp / "oversize_PDF").mkdir()
            (tmp / "oversize_PDF" / "book.pdf").write_bytes(b"%PDF-1.4 fake")                       # excluded folder

            rows = {r["path"]: r for r in find_loose_papers(tmp, load_manifest(manifest_path(tmp)))}

            self.assertEqual(set(rows), {"economics/dropped.pdf", "fresh.pdf"})
            self.assertEqual(rows["economics/dropped.pdf"]["state"], "needs_categorizing")
            self.assertEqual((rows["fresh.pdf"]["state"], rows["fresh.pdf"]["where"]), ("not_transcribed", "root"))

    def test_audit_writes_the_report_and_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "fresh.pdf").write_bytes(b"%PDF-1.4 fake")
            result = audit(tmp, str(tmp), "me@example.com")
            self.assertEqual(result["loose_papers"], 1)
            text = (tmp / "loose_papers.md").read_text(encoding="utf-8")
            self.assertIn("`fresh.pdf` (root)", text)
            self.assertIn("Not transcribed yet (1)", text)


    def _no_doi_paper(self, tmp):
        _write_pdf_and_md(tmp / "economics", "dropped",
                          "---\ntags: []\n---\n\n# Mobile money and household savings in Kenya\n\nAda Smith")

    @patch("tools.audit_metadata.resolve_work_by_title_crossref", return_value=None)
    @patch("tools.audit_metadata.resolve_work_by_title", return_value=None)
    def test_a_paper_with_no_printed_doi_is_not_title_searched_by_default(self, mock_title, mock_crossref):
        from tools.audit_metadata import match_loose_papers
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._no_doi_paper(tmp)
            counts = match_loose_papers(tmp, load_manifest(manifest_path(tmp)), "me@example.com")
            self.assertEqual(counts, {"loose_matched": 0, "loose_for_review": 1})
            mock_title.assert_not_called()
            mock_crossref.assert_not_called()
            self.assertIn("--deep-match", loose_match.load_ledger(tmp)["economics/dropped.pdf"]["reason"])

    @patch("tools.audit_metadata.resolve_work_by_title_crossref", return_value=None)
    @patch("tools.audit_metadata.resolve_work_by_title", return_value=None)
    def test_deep_match_searches_titles_and_a_spent_run_budget_stops_it(self, mock_title, mock_crossref):
        from tools.audit_metadata import match_loose_papers
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._no_doi_paper(tmp)
            match_loose_papers(tmp, load_manifest(manifest_path(tmp)), "me@example.com", deep=True)
            mock_title.assert_called()
            mock_title.reset_mock()
            (tmp / ".discovery" / "loose_review.json").unlink()
            counts = match_loose_papers(tmp, load_manifest(manifest_path(tmp)), "me@example.com", deep=True,
                                        max_seconds=1e-9)
            self.assertEqual(counts["loose_for_review"], 1)
            mock_title.assert_not_called()


    def test_audit_tags_a_paper_sitting_in_a_project_folder(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "independent-research" / "projects" / "abca").mkdir(parents=True)
            tmp = root / "journal-articles"
            _write_pdf_and_md(tmp / "abca", "10-1-abc", "---\ntags: []\n---\n\nA Real Paper.")
            (tmp / "abca" / "10-1-abc.meta.json").write_text("{}", encoding="utf-8")
            (tmp / ".discovery").mkdir(exist_ok=True)
            (tmp / ".discovery" / "project_folders.json").write_text('["abca"]', encoding="utf-8")
            manifest = load_manifest(manifest_path(tmp))
            record_outcome(manifest, "10.1/abc", "fetched", folder="abca", metadata={"title": "A Real Paper"})
            save_manifest(manifest_path(tmp), manifest)
            audit(tmp, str(root), "me@example.com", match_loose=False)
            self.assertEqual(load_manifest(manifest_path(tmp))["10.1/abc"]["projects"], ["abca"])
            self.assertEqual(json.loads((tmp / "abca" / "10-1-abc.meta.json").read_text(encoding="utf-8"))["projects"],
                             ["abca"])


if __name__ == "__main__":
    unittest.main()


# --- registry identity of papers already on disk -------------------------------------------------------------------

from tools.audit_metadata import md_doi_flag, registry_identity_flag
from tests.discovery.discover_journal_articles.test_reference_gate import DownRegistry, RecordedRegistry

KENYA = "Mobile money and household savings in Kenya"


class TestRegistryIdentityFlag(unittest.TestCase):
    def test_none_when_the_registry_confirms_title_and_authors(self):
        self.assertIsNone(registry_identity_flag("10.1234/a", ["Ada Smith"], 2020, KENYA, RecordedRegistry()))

    def test_flag_names_the_tier_when_the_doi_belongs_to_another_paper(self):
        flag = registry_identity_flag("10.1234/b", ["Ada Smith"], 2020, KENYA, RecordedRegistry())
        self.assertIn("WRONG_WORK", flag)
        self.assertIn("Rainfall shocks and conflict", flag)

    def test_flag_when_the_registry_cannot_be_reached(self):
        flag = registry_identity_flag("10.1234/a", ["Ada Smith"], 2020, KENYA, DownRegistry())
        self.assertIn("UNRESOLVED", flag)

    def test_none_when_no_title_is_stored(self):
        self.assertIsNone(registry_identity_flag("10.1234/a", ["Ada Smith"], 2020, "", DownRegistry()))


class TestMdDoiFlag(unittest.TestCase):
    def test_flag_when_the_text_prints_a_different_doi(self):
        self.assertIn("10.9999/other", md_doi_flag("10.1234/a", "Title\n\nDOI: 10.9999/other\n"))

    def test_none_when_the_manifest_doi_is_printed_in_any_case(self):
        self.assertIsNone(md_doi_flag("10.1234/ABC", "see https://doi.org/10.1234/abc."))

    def test_none_when_the_text_prints_no_doi(self):
        self.assertIsNone(md_doi_flag("10.1234/a", "A paper with no printed identifier."))

    def test_only_the_start_of_the_text_is_read(self):
        self.assertIsNone(md_doi_flag("10.1234/a", "x" * 4000 + " 10.9999/cited-later"))


class TestAuditRegistryCheck(unittest.TestCase):
    def _setup(self, tmp, doi, metadata):
        stem = doi.replace("/", "-").replace(".", "-")
        _write_pdf_and_md(tmp / "business", stem, f"---\ntags: []\n---\n\n{KENYA}. By Ada Smith. DOI: {doi}.")
        manifest = load_manifest(manifest_path(tmp))
        record_outcome(manifest, doi, "fetched", folder="business", metadata=metadata)
        save_manifest(manifest_path(tmp), manifest)

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_a_wrong_doi_is_flagged_when_a_client_is_given(self, mock_resolve):
        from discovery.discover_journal_articles.discovery import Work
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._setup(tmp, "10.1234/b", {"title": KENYA, "authors": ["Ada Smith"], "year": 2020})
            mock_resolve.return_value = Work(openalex_id="W1", doi="10.1234/b", title=KENYA, authors=[], year=2020,
                                             abstract=None, concepts=["Business"])
            result = audit(tmp, str(tmp), "me@example.com", client=RecordedRegistry())
            flags = load_manifest(manifest_path(tmp))["10.1234/b"]["audit_flags"]
            self.assertEqual(result["flagged"], 1)
            self.assertEqual([f["type"] for f in flags], ["registry_identity"])

    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_no_registry_lookup_without_a_client(self, mock_resolve):
        from discovery.discover_journal_articles.discovery import Work
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._setup(tmp, "10.1234/b", {"title": KENYA, "authors": ["Ada Smith"], "year": 2020})
            mock_resolve.return_value = Work(openalex_id="W1", doi="10.1234/b", title=KENYA, authors=[], year=2020,
                                             abstract=None, concepts=["Business"])
            self.assertEqual(audit(tmp, str(tmp), "me@example.com")["flagged"], 0)


class TestMatchedMdPathFollowsAMove(unittest.TestCase):
    def test_a_moved_downloaded_paper_keeps_a_valid_transcript_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pdf, md = _write_pdf_and_md(tmp / "economics", "paper", "---\ntags: []\n---\n\nA Paper.")
            entry = {"matched_md_path": str(md)}
            _, new_md = apply_folder_correction(tmp, str(tmp), entry, pdf, md, "sociology")
            self.assertEqual(entry["matched_md_path"], str(new_md))
            self.assertTrue(Path(entry["matched_md_path"]).exists())


@pytest.mark.parametrize("key,fields", [
    (None, {"urls": ["http://www.example.org/report"]}),
    (None, {"urls": ["https://example.org/report?id=3&utm_source=news"]}),
    (None, {"urls": ["https://example.org/publications/" + "very-long-segment/" * 6 + "report.pdf"]}),
    ("https://openalex.org/W1", {"doi": "10.1234/abc", "openalex_id": "https://openalex.org/W1"}),
])
def test_the_audit_finds_the_file_acquire_wrote(tmp_path, key, fields):
    from discovery.discover_journal_articles.access import AccessResult
    from discovery.discover_journal_articles.acquire import acquire
    from discovery.discover_journal_articles.candidate import Candidate
    from discovery.discover_journal_articles.identity import record_relevant

    manifest = {}
    candidate = Candidate(title="A report", source="openalex", concepts=["Economics"], **fields)
    key = record_relevant(manifest, candidate, 0.8, "title", key=key)
    with patch("discovery.discover_journal_articles.acquire.resolve_full_text",
               return_value=AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")):
        [written] = acquire(tmp_path, manifest, [key], "me@example.com", None)["fetched_paths"]

    pdf, md = resolve_paper_paths(tmp_path, key, manifest[key])
    assert str(pdf) == written and pdf.exists()
    assert md == pdf.parent / "processed_outputs" / f"{pdf.stem}.md"


def test_check_folder_looks_up_dois_only():
    with patch("tools.audit_metadata.resolve_work_by_doi") as by_doi:
        for key in ("wb:pad1", "https://gao.gov/a", "title:" + "a" * 40):
            assert check_folder(key, {"folder": "misc"}, "me@example.com")["error"], key
    by_doi.assert_not_called()
