import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Topic, Work
from discovery.discover_journal_articles.topic_routing import (
    FolderProposal,
    pdf_filename,
    propose_folder,
    route_candidate,
    route_to_folder,
    route_with_score,
    sanitize_topic_name,
)
from discovery.discover_journal_articles.topic_match import TopicIndex


class TestSanitizeTopicName(unittest.TestCase):
    def test_lowercases_and_hyphenates(self):
        self.assertEqual(sanitize_topic_name("Climate Change"), "climate-change")

    def test_strips_punctuation(self):
        self.assertEqual(sanitize_topic_name("Machine Learning & AI"), "machine-learning-ai")

    def test_falls_back_to_misc_when_empty(self):
        self.assertEqual(sanitize_topic_name(""), "misc")
        self.assertEqual(sanitize_topic_name(None), "misc")


class TestRouteToFolder(unittest.TestCase):
    def test_creates_folder_from_top_concept(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Work(
                openalex_id="W1", doi=None, title="T", authors=[], year=2024, abstract=None,
                concepts=["Climate change", "Economics"],
            )
            folder = route_to_folder(tmp, work)
            self.assertEqual(folder, Path(tmp) / "climate-change")
            self.assertTrue(folder.is_dir())

    def test_falls_back_to_misc_without_concepts(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Work(openalex_id="W1", doi=None, title="T", authors=[], year=2024, abstract=None, concepts=[])
            folder = route_to_folder(tmp, work)
            self.assertEqual(folder, Path(tmp) / "misc")
            self.assertTrue(folder.is_dir())

    def test_reuses_existing_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "climate-change").mkdir()
            work = Work(
                openalex_id="W1", doi=None, title="T", authors=[], year=2024, abstract=None,
                concepts=["Climate change"],
            )
            folder = route_to_folder(tmp, work)
            self.assertEqual(folder, Path(tmp) / "climate-change")


class TestPdfFilename(unittest.TestCase):
    def test_uses_sanitized_doi(self):
        work = Work(openalex_id="W1", doi="10.1/abc", title="T", authors=[], year=2024, abstract=None)
        self.assertEqual(pdf_filename(work), "10-1-abc.pdf")

    def test_falls_back_to_openalex_id_without_doi(self):
        work = Work(openalex_id="W1", doi=None, title="T", authors=[], year=2024, abstract=None)
        self.assertEqual(pdf_filename(work), "w1.pdf")


class TestProposeFolder(unittest.TestCase):
    def test_ranks_candidates_by_score_not_breadth(self):
        # The exact bug this replaces: Concepts-based routing picked the
        # broadest label regardless of score. Topics-based proposing
        # ranks purely by relevance score.
        topics = [
            Topic(id="T1", display_name="Business", score=0.391096),
            Topic(id="T2", display_name="Soil Carbon and Nitrogen Dynamics", score=0.9),
        ]

        proposal = propose_folder(topics, current_folder="business")

        self.assertEqual(proposal.current_folder, "business")
        self.assertEqual(proposal.candidates[0], ("soil-carbon-and-nitrogen-dynamics", 0.9))
        self.assertEqual(proposal.candidates[1], ("business", 0.391096))

    def test_two_topics_sanitizing_to_the_same_folder_name_keep_only_the_higher_scored_one(self):
        topics = [
            Topic(id="T1", display_name="Climate Change", score=0.6),
            Topic(id="T2", display_name="Climate-Change!", score=0.9),
        ]

        proposal = propose_folder(topics, current_folder="misc")

        self.assertEqual(proposal.candidates, [("climate-change", 0.9)])

    def test_empty_topics_yields_no_candidates(self):
        proposal = propose_folder([], current_folder="misc")
        self.assertEqual(proposal.candidates, [])


class _Vector(list):
    def tolist(self):
        return list(self)


class _Model:
    def encode(self, text, normalize_embeddings=True):
        return _Vector([float("crop" in text.lower()), float("bank" in text.lower())])


def _index():
    return TopicIndex(names=["agricultural-science", "economics"], texts=["crop", "bank"], level="concept")


class TestRouteCandidate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_project_folder_wins(self):
        paper = Candidate(title="bank", source="openalex", concepts=["Economics"])
        folder = route_candidate(self.dir, paper, project_folder="My Project", index=_index(), model=_Model())
        self.assertEqual(folder, self.dir / "My Project")
        self.assertTrue(folder.is_dir())

    def test_openalex_candidate_keeps_concept_routing(self):
        paper = Candidate(title="bank", source="openalex", concepts=["Climate change"])
        self.assertEqual(route_candidate(self.dir, paper), self.dir / "climate-change")

    def test_non_openalex_candidate_goes_to_nearest_topic_not_misc(self):
        paper = Candidate(title="Crop report", source="file_import", concepts=["Something else"])
        folder, score = route_with_score(self.dir, paper, index=_index(), model=_Model())
        self.assertEqual((folder, score), (self.dir / "agricultural-science", 1.0))

    def test_openalex_candidate_without_concepts_is_matched_too(self):
        paper = Candidate(title="bank", source="openalex")
        self.assertEqual(route_candidate(self.dir, paper, index=_index(), model=_Model()), self.dir / "economics")

    def test_unavailable_index_warns_and_uses_misc(self):
        out = io.StringIO()
        with redirect_stdout(out):
            folder, score = route_with_score(self.dir, Candidate(title="x", source="file_import"))
        self.assertEqual((folder, score), (self.dir / "misc", None))
        self.assertIn("WARNING", out.getvalue())

    def test_embedding_failure_warns_and_uses_misc(self):
        class Broken:
            def encode(self, *args, **kwargs):
                raise OSError("no model")

        out = io.StringIO()
        with redirect_stdout(out):
            folder = route_candidate(self.dir, Candidate(title="x", source="file_import"),
                                     index=_index(), model=Broken())
        self.assertEqual(folder, self.dir / "misc")
        self.assertIn("no model", out.getvalue())


if __name__ == "__main__":
    unittest.main()
