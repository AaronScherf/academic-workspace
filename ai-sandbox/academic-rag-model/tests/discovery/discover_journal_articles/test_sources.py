import contextlib
import io
import unittest
from unittest import mock

from discovery.discover_journal_articles import discovery
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources import search_all
from discovery.discover_journal_articles.sources.openalex import OpenAlexAdapter


def _work(n: str) -> Work:
    return Work(openalex_id=f"https://openalex.org/{n}", doi=f"10.1/{n}", title=n, authors=["A"], year=2020,
                abstract=None)


def _patch(name, **kwargs):
    return mock.patch.object(discovery, name, **kwargs)


class _Funnel:
    def __init__(self):
        self.skips, self.failures = [], []

    def skipped(self, source, part):
        self.skips.append((source, part))

    def failure(self, source, reason):
        self.failures.append((source, reason))


class _Adapter:
    returns_abstracts = False
    has_citation_graph = False

    def __init__(self, name, supports, titles=(), error=None):
        self.name, self.supports = name, frozenset(supports)
        self.titles, self.error, self.calls = titles, error, []

    def search(self, query, batch_size):
        self.calls.append((query, batch_size))
        for title in self.titles:
            yield Candidate(title=title, source=self.name)
        if self.error:
            raise self.error


def _quietly(iterator):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        return list(iterator), out.getvalue()


class TestOpenAlexAdapter(unittest.TestCase):
    def setUp(self):
        self.adapter = OpenAlexAdapter("me@example.org")

    def test_declares_capabilities(self):
        self.assertEqual(self.adapter.name, "openalex")
        self.assertEqual(self.adapter.supports, frozenset({"topic", "author", "seed"}))
        self.assertTrue(self.adapter.returns_abstracts)
        self.assertTrue(self.adapter.has_citation_graph)

    def test_openalex_adapter_matches_resolve_works_order(self):
        by_author = {"A1": [_work("W1"), _work("W2")], "A2": [_work("W3")]}
        by_topic = {"trade": [_work("W4")], "health": [_work("W5")]}
        with _patch("resolve_author_id", side_effect=lambda name, mailto: {"Ann": "A1", "Bob": "A2"}[name]), \
             _patch("iter_author_works", side_effect=lambda i, m, b: iter(by_author[i])), \
             _patch("iter_topic_works", side_effect=lambda k, m, b: iter(by_topic[k])):
            old = list(discovery.resolve_works(["Ann", "Bob"], ["trade", "health"], "me@example.org", 5))
            query = Query(authors=["Ann", "Bob"], topics=["trade", "health"])
            new = list(self.adapter.search(query, 5))
        labels = ["Ann", "Ann", "Bob", "trade", "health"]
        self.assertEqual(new, [Candidate.from_work(w, label) for w, label in zip(old, labels)])

    def test_unresolved_author_warns_and_is_skipped(self):
        with _patch("resolve_author_id", return_value=None), \
             _patch("iter_topic_works", return_value=iter([_work("W4")])):
            found, out = _quietly(self.adapter.search(Query(authors=["Nobody"], topics=["trade"]), 5))
        self.assertEqual([c.title for c in found], ["W4"])
        self.assertIn("WARNING: could not resolve an OpenAlex author id for 'Nobody'; skipping.", out)

    def test_seeds_yield_citing_works_after_topics(self):
        citing = {"https://openalex.org/W100": [_work("W1")], "W200": [_work("W2")],
                  "https://openalex.org/W300": [_work("W3")]}
        with _patch("iter_topic_works", return_value=iter([_work("W4")])), \
             _patch("resolve_work_by_doi", return_value=_work("W100")) as by_doi, \
             _patch("iter_citing_works", side_effect=lambda i, m, b: iter(citing[i])):
            query = Query(topics=["trade"],
                          seeds=["https://doi.org/10.5/abc", "W200", "https://openalex.org/W300"])
            found = list(self.adapter.search(query, 5))
        by_doi.assert_called_once_with("10.5/abc", "me@example.org")
        self.assertEqual([(c.title, c.query_label) for c in found], [
            ("W4", "trade"), ("W1", "https://doi.org/10.5/abc"), ("W2", "W200"),
            ("W3", "https://openalex.org/W300"),
        ])

    def test_unresolved_seed_warns_and_is_skipped(self):
        with _patch("resolve_work_by_doi", return_value=None), \
             _patch("iter_citing_works", return_value=iter([_work("W2")])):
            found, out = _quietly(self.adapter.search(Query(seeds=["10.5/missing", "W200"]), 5))
        self.assertEqual([c.title for c in found], ["W2"])
        self.assertIn("WARNING: could not resolve seed DOI '10.5/missing'; skipping.", out)


class TestSearchAll(unittest.TestCase):
    def test_adapter_skips_unsupported_query_part_and_logs_it(self):
        adapter = _Adapter("reports", {"topic"}, titles=["R"])
        funnel = _Funnel()
        query = Query(topics=["trade"], authors=["Ann"])
        found = list(search_all(query, [adapter], 7, funnel))
        self.assertEqual([c.title for c in found], ["R"])
        self.assertEqual(adapter.calls, [(query, 7)])
        # seeds is empty, so it is not reported
        self.assertEqual(funnel.skips, [("reports", "author")])

    def test_failing_adapter_is_recorded_and_next_adapter_still_runs(self):
        bad = _Adapter("bad", {"topic"}, titles=["early"], error=RuntimeError("boom"))
        good = _Adapter("good", {"topic"}, titles=["later"])
        funnel = _Funnel()
        found, out = _quietly(search_all(Query(topics=["trade"]), [bad, good], 5, funnel))
        self.assertEqual([c.title for c in found], ["early", "later"])
        self.assertEqual(funnel.failures, [("bad", "RuntimeError: boom")])
        self.assertIn("WARNING: source 'bad' failed: RuntimeError: boom", out)

    def test_search_all_with_no_funnel_does_not_raise(self):
        bad = _Adapter("bad", set(), error=RuntimeError("boom"))
        good = _Adapter("good", {"topic"}, titles=["later"])
        found, _ = _quietly(search_all(Query(topics=["trade"]), [bad, good], 5))
        self.assertEqual([c.title for c in found], ["later"])


if __name__ == "__main__":
    unittest.main()
