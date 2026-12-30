import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from discovery.discover_journal_articles.http_utils import FetchError
from tools import discovery_coverage as dc

_CSV = (
    "Title,Author_Names,Publication_Of_Type,DOI\n"
    '"Rice seeds and yields","Ali, Akhter; Rahut, Dil",Journal article,https://doi.org/10.1000/ABC.\n'
    '"Old style DOI","Feder, Gershon",Journal article,10.1002/(SICI)1-2(199901)11:1<3::AID>3.0.CO;2-K\n'
    '"Farmer training in Malawi","Beaman, Lori",Published report,No doi\n'
    '"A World Bank paper","Todo, Yasuyuki",Published working paper,10.1596/1813-9450-1\n'
)


def _studies():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "map.csv"
        path.write_text(_CSV, encoding="utf-8-sig")
        return dc.load_studies(path)


def _answer(payload):
    return MagicMock(status_code=200, json=MagicMock(return_value=payload))


class TestLoadStudies(unittest.TestCase):
    def test_reads_the_doi_first_surname_and_type(self):
        first, sici, no_doi, _ = _studies()
        self.assertEqual((first.doi, first.surname, first.kind), ("10.1000/abc", "Ali", "Journal article"))
        self.assertEqual(sici.doi, "10.1002/(sici)1-2(199901)11:1<3::aid>3.0.co;2-k")
        self.assertIsNone(no_doi.doi)


class TestMatch(unittest.TestCase):
    def setUp(self):
        self.study = _studies()[2]

    def test_title_and_author(self):
        found = [("Farmer Training in Malawi.", ["Lori Beaman"])]
        self.assertEqual(dc.best_match(self.study, found), "title+author")

    def test_title_alone_is_reported_as_weaker(self):
        self.assertEqual(dc.best_match(self.study, [("Farmer training in Malawi", ["J. Smith"])]), "title")

    def test_another_title_or_an_empty_one_does_not_match(self):
        self.assertIsNone(dc.best_match(self.study, [("Farmer training in Zambia and beyond", ["Lori Beaman"]),
                                                     ("", ["Lori Beaman"])]))


class TestParsers(unittest.TestCase):
    """Each source's answer, as {"doi", "title", "authors"} records."""

    def test_the_four_layouts(self):
        answers = {
            "openalex": {"results": [{"doi": "https://doi.org/10.1000/ABC", "title": "T",
                                      "authorships": [{"author": {"display_name": "A Ali"}}]}]},
            "crossref": {"message": {"items": [{"DOI": "10.1000/ABC", "title": ["T"],
                                                "author": [{"given": "A", "family": "Ali"}]}]}},
            "datacite": {"data": [{"attributes": {"doi": "10.1000/ABC", "titles": [{"title": "T"}],
                                                  "creators": [{"name": "Ali, A"}]}}]},
            "worldbank": {"documents": {"D1": {"display_title": "T", "dois": "10.1000/ABC",
                                               "authors": {"0": {"author": "Ali, A"}}}, "facets": {}}},
        }
        for source, payload in answers.items():
            with self.subTest(source):
                (record,) = dc.PARSERS[source](payload)
                self.assertEqual((record["doi"], record["title"]), ("10.1000/abc", "T"))
                self.assertIn("Ali", record["authors"][0])


@patch.object(dc.time, "sleep", lambda seconds: None)
class TestRunSource(unittest.TestCase):
    def test_dois_go_in_batches_and_rows_without_one_by_title(self):
        def fetch(method, url, params):
            if "filter" in params and params["filter"].startswith("doi:"):
                return _answer({"message": {"items": [{"DOI": "10.1000/ABC", "title": ["x"]}]}})
            return _answer({"message": {"items": [
                {"DOI": "10.9/z", "title": ["Farmer training in Malawi"], "author": [{"family": "Beaman"}]}]}})

        state = {}
        with patch.object(dc, "fetch_with_retries", side_effect=fetch) as mock:
            dc.run_source("crossref", _studies(), state)
        self.assertEqual(mock.call_count, 2)  # one DOI batch, one title
        self.assertEqual([state[f"crossref:{i}"] for i in range(4)], ["doi", None, "title+author", None])

    def test_a_failed_request_is_not_recorded_as_missing(self):
        state = {}
        with patch.object(dc, "fetch_with_retries", side_effect=FetchError("boom")):
            dc.run_source("crossref", _studies(), state)
        self.assertEqual(state, {})

    def test_recorded_studies_are_not_asked_again(self):
        state = {f"crossref:{i}": None for i in range(4)}
        with patch.object(dc, "fetch_with_retries") as mock:
            dc.run_source("crossref", _studies(), state)
        mock.assert_not_called()

    def test_world_bank_is_asked_only_about_rows_without_a_doi_and_its_own(self):
        with patch.object(dc, "fetch_with_retries", return_value=_answer({"documents": {}})) as mock:
            state = {}
            dc.run_source("worldbank", _studies(), state)
        self.assertEqual(mock.call_count, 2)
        self.assertEqual(sorted(state), ["worldbank:2", "worldbank:3"])

    def test_max_titles_limits_the_title_lookups(self):
        with patch.object(dc, "fetch_with_retries", return_value=_answer({"documents": {}})) as mock:
            dc.run_source("worldbank", _studies(), {}, max_titles=1)
        self.assertEqual(mock.call_count, 1)


class TestRequestCap(unittest.TestCase):
    def test_every_http_attempt_counts_and_the_cap_stops_the_run(self):
        real = MagicMock(return_value="ok")
        cap = dc.RequestCap(2, real)
        cap("GET", "u")
        cap("GET", "u")
        with self.assertRaises(dc.CapReached):
            cap("GET", "u")
        self.assertEqual((real.call_count, cap.used), (2, 2))


class TestSummary(unittest.TestCase):
    def test_counts_union_overlap_and_unasked(self):
        state = {"openalex:0": "doi", "openalex:2": "title", "crossref:0": "doi", "crossref:2": "title+author"}
        summary = dc.summarise(_studies(), state)
        self.assertEqual(summary["sources"]["openalex"],
                         {"asked": 2, "found": 1, "title_only": 1, "only_here": 0})
        self.assertEqual(summary["sources"]["crossref"]["found"], 2)
        self.assertEqual(summary["sources"]["crossref"]["only_here"], 1)
        self.assertEqual(summary["union_found"], 2)
        self.assertEqual(summary["overlap"]["openalex+crossref"], 1)


if __name__ == "__main__":
    unittest.main()
