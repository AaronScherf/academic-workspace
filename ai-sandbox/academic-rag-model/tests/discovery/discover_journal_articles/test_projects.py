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
