import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.http_utils import FetchError
from tools import discovery_recall as dr
from tools.discovery_coverage import CapReached, Study

_STUDIES = [
    Study("Rice seeds and yields", "10.1000/rice", "Ali", "Journal article"),
    Study("Farmer training in Malawi", None, "van der Berg", "Published report"),
    Study("Roads and markets in Peru", None, "Lopez", "Published report"),
]


def _candidate(title, authors=(), doi=None):
    return Candidate(title=title, authors=list(authors), doi=doi)


class _Adapter:
    name = "openalex"

    def __init__(self, results=(), error=None):
        self.results, self.error, self.queries = list(results), error, []

    def search(self, query, batch_size):
        self.queries.append((query.topics, batch_size))
        if self.error:
            raise self.error
        yield from self.results


class TestReadQueries(unittest.TestCase):
    def test_reads_the_table_of_the_query_note(self):
        note = ("| ID | Category | Query |\n|---|---|---|\n| 1.1 | Information | farmer training impact |\n"
                "| 2.10 | Insurance | index insurance impact |\n\n| not | a | row |\n")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.md"
            path.write_text(note, encoding="utf-8")
            self.assertEqual(dr.read_queries(path),
                             [("1.1", "farmer training impact"), ("2.10", "index insurance impact")])


class TestIndex(unittest.TestCase):
    def setUp(self):
        self.index = dr.StudyIndex(_STUDIES)

    def test_by_doi_whatever_the_title_says(self):
        self.assertEqual(self.index.find(_candidate("Another title", doi="10.1000/RICE")), [0])

    def test_by_title_and_a_surname_of_several_words(self):
        self.assertEqual(self.index.find(_candidate("Farmer Training in Malawi.", ["Jan van der Berg"])), [1])

    def test_a_title_alone_is_not_enough(self):
        self.assertEqual(self.index.find(_candidate("Roads and markets in Peru", ["J. Smith"])), [])


class TestRunQuery(unittest.TestCase):
    def test_keeps_the_first_rank_and_stops_at_the_depth(self):
        adapter = _Adapter([_candidate("x"), _candidate("Rice", doi="10.1000/rice"),
                            _candidate("Rice", doi="10.1000/rice"),
                            _candidate("Roads and markets in Peru", ["A Lopez"])])
        result = dr.run_query(adapter, "seeds", dr.StudyIndex(_STUDIES), 3, lambda candidate: 0.4)
        self.assertEqual(result, {"examined": 3, "matches": {"0": [2, 0.4]}})
        self.assertEqual(adapter.queries, [(["seeds"], dr.PAGE_SIZE["openalex"])])


class TestRun(unittest.TestCase):
    def test_a_failed_query_is_not_recorded_and_a_recorded_one_is_not_repeated(self):
        state = {"openalex:1.1": {"examined": 0, "matches": {}}}
        adapter = _Adapter(error=FetchError("boom"))
        dr.run([adapter], [("1.1", "a"), ("1.2", "b")], dr.StudyIndex(_STUDIES), 10, lambda c: None, state)
        self.assertEqual(list(state), ["openalex:1.1"])
        self.assertEqual([topics for topics, _ in adapter.queries], [["b"]])

    def test_the_cap_ends_the_run(self):
        with self.assertRaises(CapReached):
            dr.run([_Adapter(error=CapReached("full"))], [("1.1", "a")], dr.StudyIndex(_STUDIES), 10,
                   lambda c: None, {})


class TestSummary(unittest.TestCase):
    def test_recall_by_depth_and_what_the_threshold_drops(self):
        state = {
            "openalex:1.1": {"examined": 300, "matches": {"0": [10, 0.7], "1": [120, 0.3]}},
            "openalex:1.2": {"examined": 5, "matches": {"1": [4, 0.3]}},
            "crossref:1.1": {"examined": 900, "matches": {"2": [800, None]}},
        }
        summary = dr.summarise(_STUDIES, state, threshold=0.5)
        self.assertEqual(summary["sources"]["openalex"]["queries"], 2)
        self.assertEqual(summary["sources"]["openalex"]["found"], {"50": 2, "200": 2, "1000": 2})
        self.assertEqual(summary["sources"]["openalex"]["below_threshold"], {"50": 1, "200": 1, "1000": 1})
        self.assertEqual(summary["sources"]["crossref"]["found"], {"50": 0, "200": 0, "1000": 1})
        self.assertEqual(summary["any"]["found"], {"50": 2, "200": 2, "1000": 3})
        self.assertEqual(summary["any"]["below_threshold"]["1000"], 1)  # an unscored study is not "below"


class TestStatusCounts(unittest.TestCase):
    def test_counts_every_answer_and_error(self):
        real = MagicMock(side_effect=[MagicMock(status_code=429), OSError("x")])
        counted = dr.Counted(real)
        counted("GET", "u")
        with self.assertRaises(OSError):
            counted("GET", "u")
        self.assertEqual(dict(counted.statuses), {"429": 1, "OSError": 1})


if __name__ == "__main__":
    unittest.main()
