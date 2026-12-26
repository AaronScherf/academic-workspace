import contextlib
import io
import unittest
from unittest.mock import MagicMock

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.funnel import Funnel
from discovery.discover_journal_articles.relevance import (
    cosine_similarity,
    embed_text,
    score_candidates,
    score_work,
    select_relevant,
    select_relevant_works,
)


def _work(idx, abstract="a real abstract", title=None):
    return Work(
        openalex_id=f"W{idx}", doi=f"10.1/{idx}", title=title or f"Paper {idx}", authors=[],
        year=2024, abstract=abstract,
    )


class TestCosineSimilarity(unittest.TestCase):
    def test_identical_vectors_score_one(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)

    def test_orthogonal_vectors_score_zero(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)


class TestEmbedText(unittest.TestCase):
    def test_normalizes_and_converts_to_list(self):
        model = MagicMock()
        encoded = MagicMock()
        encoded.tolist.return_value = [0.1, 0.2, 0.3]
        model.encode.return_value = encoded

        result = embed_text(model, "some text")

        model.encode.assert_called_once_with("some text", normalize_embeddings=True)
        self.assertEqual(result, [0.1, 0.2, 0.3])


class TestScoreWork(unittest.TestCase):
    def test_falls_back_to_title_when_no_abstract(self):
        # Confirmed real 2026-09-02: closed-access Elsevier articles often
        # have no abstract_inverted_index in OpenAlex at all (a publisher
        # licensing gap, not a parsing bug) -- scoring the title instead
        # of treating the candidate as unscorable gives an actual signal.
        model = MagicMock()
        encoded = MagicMock()
        encoded.tolist.return_value = [1.0, 0.0]
        model.encode.return_value = encoded
        work = _work(1, abstract=None, title="A Relevant Title")

        score, scored_from = score_work(model, [1.0, 0.0], work)

        model.encode.assert_called_once_with("A Relevant Title", normalize_embeddings=True)
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(scored_from, "title")

    def test_scores_via_cosine_similarity(self):
        model = MagicMock()
        encoded = MagicMock()
        encoded.tolist.return_value = [1.0, 0.0]
        model.encode.return_value = encoded
        work = _work(1, abstract="matches the prompt")

        score, scored_from = score_work(model, [1.0, 0.0], work)

        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(scored_from, "abstract")


class TestSelectRelevantWorks(unittest.TestCase):
    def _model_scoring(self, scores_by_abstract):
        model = MagicMock()

        def encode(text, normalize_embeddings=True):
            encoded = MagicMock()
            encoded.tolist.return_value = scores_by_abstract.get(text, [0.0, 0.0])
            return encoded

        model.encode.side_effect = encode
        return model

    def test_drops_below_threshold(self):
        model = self._model_scoring({
            "prompt": [1.0, 0.0],
            "on topic": [1.0, 0.0],
            "off topic": [0.0, 1.0],
        })
        works = [_work(1, "on topic"), _work(2, "off topic")]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=10, max_examined=10,
        )

        self.assertEqual([sw.work.openalex_id for sw in selected], ["W1"])

    def test_stops_at_max_results(self):
        model = self._model_scoring({"prompt": [1.0, 0.0], "on topic": [1.0, 0.0]})
        works = [_work(i, "on topic") for i in range(5)]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=2, max_examined=10,
        )

        self.assertEqual(len(selected), 2)

    def test_stops_at_max_examined_even_if_under_max_results(self):
        model = self._model_scoring({"prompt": [1.0, 0.0], "on topic": [1.0, 0.0]})
        works = [_work(i, "on topic") for i in range(5)]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=100, max_examined=3,
        )

        self.assertEqual(len(selected), 3)

    def test_no_abstract_candidate_scored_by_title_and_kept_if_relevant(self):
        # Confirmed real 2026-09-02: a no-abstract candidate is no longer
        # an automatic filler -- it's scored against its own title text,
        # same threshold as everything else, and flagged scored_from="title"
        # so downstream code (the worklist) can show it's a weaker signal.
        model = self._model_scoring({"prompt": [1.0, 0.0], "on topic": [1.0, 0.0]})
        works = [_work(1, "on topic"), _work(2, None, title="on topic")]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=10, max_examined=10,
        )

        self.assertEqual([sw.work.openalex_id for sw in selected], ["W1", "W2"])
        self.assertEqual(selected[1].scored_from, "title")

    def test_no_abstract_candidate_dropped_when_title_is_off_topic(self):
        model = self._model_scoring({
            "prompt": [1.0, 0.0], "on topic": [1.0, 0.0], "off topic": [0.0, 1.0],
        })
        works = [_work(1, "on topic"), _work(2, None, title="off topic")]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=10, max_examined=10,
        )

        self.assertEqual([sw.work.openalex_id for sw in selected], ["W1"])

    def test_exact_duplicate_title_skipped(self):
        # Confirmed real 2026-09-02: the same paper legitimately shows up
        # under different DOIs (an SSRN working-paper revision vs. its
        # published version) -- only the first-encountered copy should
        # ever reach selection, so the resulting worklist never shows the
        # same paper twice.
        model = self._model_scoring({"prompt": [1.0, 0.0], "on topic": [1.0, 0.0]})
        works = [
            _work(1, "on topic", title="Causal Inference from Hypothetical Evaluations"),
            _work(2, "on topic", title="Causal Inference From Hypothetical Evaluations!"),
        ]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=10, max_examined=10,
        )

        self.assertEqual([sw.work.openalex_id for sw in selected], ["W1"])

    def test_distinct_titles_both_kept(self):
        model = self._model_scoring({"prompt": [1.0, 0.0], "on topic": [1.0, 0.0]})
        works = [
            _work(1, "on topic", title="Paper One"),
            _work(2, "on topic", title="Paper Two"),
        ]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=10, max_examined=10,
        )

        self.assertEqual([sw.work.openalex_id for sw in selected], ["W1", "W2"])

    def test_duplicate_title_deduped_even_when_scored_from_title(self):
        model = self._model_scoring({"prompt": [1.0, 0.0], "on topic": [1.0, 0.0]})
        works = [
            _work(1, None, title="on topic"),
            _work(2, None, title="On Topic"),
        ]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=10, max_examined=10,
        )

        self.assertEqual([sw.work.openalex_id for sw in selected], ["W1"])

    def test_examined_counts_every_scored_candidate_not_just_accepted(self):
        # Confirmed real: today's caller mislabels len(accepted) as
        # "examined" -- a candidate that was scored and rejected (below
        # threshold) must still count toward examined.
        model = self._model_scoring({
            "prompt": [1.0, 0.0], "on topic": [1.0, 0.0], "off topic": [0.0, 1.0],
        })
        works = [_work(1, "on topic"), _work(2, "off topic"), _work(3, "off topic")]

        selected, examined = select_relevant_works(
            works, model, "prompt", threshold=0.5, max_results=10, max_examined=10,
        )

        self.assertEqual(len(selected), 1)
        self.assertEqual(examined, 3)


def _fake_model(on_topic=("prompt", "on topic")):
    model = MagicMock()

    def encode(text, normalize_embeddings=True):
        encoded = MagicMock()
        encoded.tolist.return_value = [1.0, 0.0] if text in on_topic else [0.0, 1.0]
        return encoded

    model.encode.side_effect = encode
    return model


class _Stream:
    """An iterator that remembers how many items were pulled from it."""

    def __init__(self, items):
        self._items = iter(items)
        self.pulled = 0

    def __iter__(self):
        return self

    def __next__(self):
        item = next(self._items)
        self.pulled += 1
        return item


class TestScoreCandidates(unittest.TestCase):
    def test_score_candidates_yields_below_threshold_items_too(self):
        works = [_work(1, "on topic"), _work(2, "off topic"), _work(3, "on topic", title="Paper 1")]

        scored = list(score_candidates(works, _fake_model(), "prompt"))

        self.assertEqual([s.candidate for s in scored], works)
        self.assertEqual([s.score for s in scored], [1.0, 0.0, 1.0])

    def test_title_only_candidate_is_scored_with_scored_from_title(self):
        [scored] = score_candidates([Candidate(title="on topic")], _fake_model(), "prompt")

        self.assertEqual(scored.scored_from, "title")
        self.assertAlmostEqual(scored.score, 1.0)


class TestSelectRelevant(unittest.TestCase):
    def _select(self, candidates, threshold=0.5, max_results=10, max_examined=10, funnel=None):
        stream = _Stream(candidates)
        selected, examined = select_relevant(
            score_candidates(stream, _fake_model(), "prompt"), threshold, max_results, max_examined, funnel=funnel,
        )
        return stream, [s.candidate.title for s in selected], examined

    def test_select_relevant_stops_pulling_at_max_examined(self):
        stream, titles, examined = self._select(
            [Candidate(title=f"T{i}", abstract="on topic") for i in range(5)], max_examined=3)

        self.assertEqual((stream.pulled, examined, len(titles)), (3, 3, 3))

    def test_select_relevant_stops_pulling_at_max_results(self):
        stream, titles, examined = self._select(
            [Candidate(title=f"T{i}", abstract="on topic") for i in range(5)], max_results=2)

        self.assertEqual((stream.pulled, examined, titles), (2, 2, ["T0", "T1"]))

    def test_zero_ceiling_pulls_nothing(self):
        stream, titles, examined = self._select([Candidate(title="T", abstract="on topic")], max_examined=0)

        self.assertEqual((stream.pulled, examined, titles), (0, 0, []))

    def test_below_threshold_scores_reach_funnel(self):
        funnel = Funnel("r1", None)
        self._select([
            Candidate(title="Kept", abstract="on topic", source="file", doi="10.1/k"),
            Candidate(title="Low", abstract="off topic", source="file", urls=["https://www.example.org/low/"]),
        ], funnel=funnel)

        self.assertEqual(funnel.record()["below_threshold"], [
            {"source": "file", "key": "https://example.org/low", "title": "Low", "score": 0.0},
        ])

    def test_duplicate_of_an_accepted_title_takes_no_slot(self):
        _, titles, examined = self._select([
            Candidate(title="Same Title", abstract="on topic"),
            Candidate(title="same title!", abstract="on topic"),
            Candidate(title="Other", abstract="on topic"),
        ], max_results=2)

        self.assertEqual((titles, examined), (["Same Title", "Other"], 3))

    def test_empty_normalised_titles_are_never_duplicates(self):
        _, titles, _ = self._select([
            Candidate(title="\u2014", abstract="on topic"), Candidate(title="???", abstract="on topic"),
        ])

        self.assertEqual(len(titles), 2)


class TestDuplicatesAndCeilings(unittest.TestCase):
    _select = TestSelectRelevant._select

    def test_a_dropped_duplicate_is_logged(self):
        funnel = Funnel("r1", None)
        self._select([
            Candidate(title="Savings and Shocks", abstract="on topic", source="file", doi="10.2139/ssrn.1"),
            Candidate(title="Savings and shocks", abstract="on topic", source="openalex", doi="10.1016/j.2"),
        ], funnel=funnel)
        self.assertEqual(funnel.record()["duplicates"], [{"source": "openalex", "key": "10.1016/j.2",
                                                          "title": "Savings and shocks", "kept": "10.2139/ssrn.1"}])

    def test_a_ceiling_is_recorded_and_printed(self):
        items = [Candidate(title=f"T{i}", abstract="on topic") for i in range(5)]
        for limits, name in (({"max_results": 2}, "max_results"), ({"max_examined": 3}, "max_examined"),
                             ({"max_examined": 0}, "max_examined"), ({}, None)):
            funnel, out = Funnel("r1", None), io.StringIO()
            with contextlib.redirect_stdout(out):
                self._select(items, funnel=funnel, **limits)
            self.assertEqual(funnel.record()["ceiling_reached"], name)
            self.assertIsNone(funnel.record()["stopped_reason"])
            self.assertEqual(name is not None and name in out.getvalue(), name is not None, out.getvalue())


if __name__ == "__main__":
    unittest.main()
