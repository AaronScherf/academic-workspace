import tempfile
import unittest
from pathlib import Path

from discovery.discover_journal_articles.projects import check_slug, known_slugs, merge_projects


class TestProjects(unittest.TestCase):
    def _research(self, tmp, names):
        projects = Path(tmp) / "independent-research" / "projects"
        for n in names:
            (projects / n).mkdir(parents=True)
        (projects / "README.md").write_text("x", encoding="utf-8")
        articles = Path(tmp) / "journal-articles"
        articles.mkdir()
        return articles

    def test_known_slugs_are_the_project_folders_without_worktree_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            articles = self._research(tmp, ["evidence-map", "transferability", "bangladesh-insurance-replication-spec-wt"])
            self.assertEqual(known_slugs(articles), ["evidence-map", "transferability"])

    def test_check_slug_accepts_known_warns_on_unknown_and_is_silent_without_a_projects_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            articles = self._research(tmp, ["evidence-map"])
            self.assertIsNone(check_slug(articles, "evidence-map"))
            self.assertIn("known: evidence-map", check_slug(articles, "abca"))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "journal-articles").mkdir()
            self.assertIsNone(check_slug(Path(tmp) / "journal-articles", "anything"))

    def test_merge_keeps_order_and_drops_duplicates(self):
        self.assertEqual(merge_projects(["a", "b"], ["b", "c"]), ["a", "b", "c"])
        self.assertEqual(merge_projects(None, ["a"]), ["a"])


class TestFolderProject(unittest.TestCase):
    def _setup(self, tmp, listed=True, project_exists=True, folder="abca"):
        import json
        research = Path(tmp)
        if project_exists:
            (research / "independent-research" / "projects" / folder).mkdir(parents=True)
        articles = research / "journal-articles"
        (articles / ".discovery").mkdir(parents=True)
        (articles / folder).mkdir()
        if listed:
            (articles / ".discovery" / "project_folders.json").write_text(json.dumps([folder]), encoding="utf-8")
        pdf = articles / folder / "p.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        return pdf

    def test_a_listed_project_folder_with_a_project_of_that_name_gives_its_slug(self):
        from discovery.discover_journal_articles.projects import folder_project
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(folder_project(self._setup(tmp)), "abca")

    def test_no_slug_when_unlisted_or_without_a_matching_project(self):
        from discovery.discover_journal_articles.projects import folder_project
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(folder_project(self._setup(tmp, listed=False)))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(folder_project(self._setup(tmp, project_exists=False)))

    def test_a_sidecar_written_into_a_project_folder_carries_the_project(self):
        import json
        from discovery.discover_journal_articles.discovery import Work
        from discovery.discover_journal_articles.metadata_sidecar import write_sidecar
        with tempfile.TemporaryDirectory() as tmp:
            pdf = self._setup(tmp)
            write_sidecar(pdf, Work(openalex_id="W1", doi="10.1/x", title="T", authors=[], year=2020, abstract=None),
                          None, "t", projects=["other"])
            self.assertEqual(json.loads(pdf.with_suffix(".meta.json").read_text(encoding="utf-8"))["projects"],
                             ["other", "abca"])

    def test_adopting_a_paper_whose_sidecar_already_exists_tags_that_sidecar(self):
        import json
        from discovery.discover_journal_articles import loose_match
        from discovery.discover_journal_articles.discovery import Work
        with tempfile.TemporaryDirectory() as tmp:
            pdf = self._setup(tmp)
            side = pdf.with_suffix(".meta.json")
            side.write_text(json.dumps({"title": "T", "doi": "10.1/x"}), encoding="utf-8")
            md = pdf.parent / "processed_outputs" / "p.md"
            md.parent.mkdir()
            md.write_text("---\n---\n\nT", encoding="utf-8")
            work = Work(openalex_id="W1", doi="10.1/x", title="T", authors=[], year=2020, abstract=None)
            loose_match.adopt({}, pdf.parent.parent, pdf, md, work, "test")
            self.assertEqual(json.loads(side.read_text(encoding="utf-8"))["projects"], ["abca"])

    def test_a_loose_paper_adopted_in_a_project_folder_is_tagged_on_manifest_and_sidecar(self):
        import json
        from discovery.discover_journal_articles import loose_match
        from discovery.discover_journal_articles.discovery import Work
        with tempfile.TemporaryDirectory() as tmp:
            pdf = self._setup(tmp)
            md = pdf.parent / "processed_outputs" / "p.md"
            md.parent.mkdir()
            md.write_text("---\n---\n\nT", encoding="utf-8")
            manifest = {}
            work = Work(openalex_id="W1", doi="10.1/x", title="T", authors=[], year=2020, abstract=None)
            key = loose_match.adopt(manifest, pdf.parent.parent, pdf, md, work, "test")
            self.assertEqual(manifest[key]["projects"], ["abca"])
            self.assertEqual(json.loads(pdf.with_suffix(".meta.json").read_text(encoding="utf-8"))["projects"], ["abca"])
