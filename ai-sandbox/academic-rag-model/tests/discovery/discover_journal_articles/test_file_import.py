import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from discovery.discover_journal_articles import discovery
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources.file_import import (
    FileImportAdapter,
    parse_bibtex,
    parse_ris,
)

_RIS = """TY  - JOUR
TI  - Roads and rural
  market access
AU  - Doe, Jane
AU  - John Roe
PY  - 2019/03/01/
DO  - https://doi.org/10.1/roads
T2  - Journal of Roads
UR  - https://example.org/roads
AB  - An abstract.
ER  -
TY  - RPRT
T1  - A second record
Y1  - 2020
ER  -
"""

_BIB = r"""@comment{ignored}
@article{doe2019,
  title = {Roads and {Rural} Markets},
  author = "Doe, Jane and Roe, John and {Institute for Data and Development}",
  year = 2019,
  journal = "Journal of {\"O}konomie",
  doi = {10.1/roads},
  url = {https://example.org/a_b}
}
@techreport{m2020,
  title = "A {Working} Paper",
  author = {M{\"u}ller, Anna},
  year = {2020},
  type = {Working Paper}
}
"""

_CSV = ("Title,Author_Names,Year,DOI,Abstract,Url,Type\n"
        '"Cash transfers, revisited","Jane Doe, John Roe",2018,,Short.,https://example.org/c,Impact Evaluation\n'
        "Plain row,\"Doe, Jane; Roe, John\",n.d.,10.1/p,,,Something odd\n")


def _work(title, doi="10.1/found", abstract="Found abstract.", openalex_id="https://openalex.org/W1"):
    return Work(openalex_id=openalex_id, doi=doi, title=title, authors=["X"], year=2000, abstract=abstract)


class _Base(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.lookups = {}
        for name in ("resolve_work_by_doi", "resolve_work_by_title", "resolve_work_by_title_crossref"):
            patcher = mock.patch.object(discovery, name, return_value=None)
            self.lookups[name] = patcher.start()
            self.addCleanup(patcher.stop)

    def run_adapter(self, filename, text, **kwargs):
        path = self.dir / filename
        path.write_bytes(b"\xef\xbb\xbf" + text.replace("\n", "\r\n").encode("utf-8"))
        adapter = FileImportAdapter(path, "test", "a@example.org", **kwargs)
        with contextlib.redirect_stdout(io.StringIO()):
            found = list(adapter.search(Query(), 10))
        return adapter, found


class ParserTests(unittest.TestCase):
    def test_parse_ris_reads_title_authors_year_doi(self):
        first, second = parse_ris(_RIS)
        self.assertEqual(first["title"], "Roads and rural market access")
        self.assertEqual(first["authors"], ["Jane Doe", "John Roe"])
        self.assertEqual((first["year"], first["doi"]), (2019, "10.1/roads"))
        self.assertEqual((first["venue"], first["url"]), ("Journal of Roads", "https://example.org/roads"))
        self.assertEqual((second["title"], second["year"], second["doi"]), ("A second record", 2020, None))

    def test_parse_bibtex_reads_braced_and_quoted_values(self):
        first, second = parse_bibtex(_BIB)
        self.assertEqual(first["title"], "Roads and Rural Markets")
        self.assertEqual(first["authors"], ["Jane Doe", "John Roe", "Institute for Data and Development"])
        self.assertEqual((first["year"], first["doi"]), (2019, "10.1/roads"))
        self.assertEqual(first["venue"], "Journal of \u00d6konomie")
        self.assertEqual(first["url"], "https://example.org/a_b")
        self.assertEqual((second["title"], second["authors"]), ("A Working Paper", ["Anna M\u00fcller"]))


class AdapterTests(_Base):
    def test_csv_with_3ie_headers_yields_candidates(self):
        adapter, found = self.run_adapter("x.csv", _CSV, enrich=False)
        first, second = found
        self.assertEqual(adapter.name, "file:test")
        self.assertEqual(adapter.supports, frozenset({"topic"}))
        self.assertEqual(first.title, "Cash transfers, revisited")
        self.assertEqual(first.authors, ["Jane Doe", "John Roe"])
        self.assertEqual((first.year, first.doi, first.abstract), (2018, None, "Short."))
        self.assertEqual((first.urls, first.kind, first.source), (["https://example.org/c"], "evaluation", "file:test"))
        self.assertTrue(first.found_at)
        self.assertIsNone(first.openalex_id)
        self.assertEqual(second.authors, ["Jane Doe", "John Roe"])
        self.assertEqual((second.year, second.doi, second.kind), (None, "10.1/p", "journal_article"))
        for lookup in self.lookups.values():
            lookup.assert_not_called()

    def test_file_types_map_to_candidate_kinds(self):
        _, ris = self.run_adapter("x.ris", _RIS, enrich=False)
        _, bib = self.run_adapter("x.bib", _BIB, enrich=False)
        self.assertEqual([c.kind for c in ris], ["journal_article", "report"])
        self.assertEqual([c.kind for c in bib], ["journal_article", "working_paper"])

    def test_enrichment_fills_doi_and_abstract_on_title_match(self):
        self.lookups["resolve_work_by_title"].return_value = _work("Cash Transfers: Revisited.")
        _, found = self.run_adapter("x.csv", 'Title\n"Cash transfers, revisited"\n')
        self.assertEqual((found[0].doi, found[0].abstract), ("10.1/found", "Found abstract."))
        self.assertEqual(found[0].openalex_id, "https://openalex.org/W1")
        self.assertEqual(found[0].title, "Cash transfers, revisited")

    def test_crossref_fills_doi_when_openalex_has_no_match(self):
        self.lookups["resolve_work_by_title_crossref"].return_value = _work(
            "A title", abstract=None, openalex_id="")
        _, found = self.run_adapter("x.csv", "Title\nA title\n")
        self.assertEqual(found[0].doi, "10.1/found")
        self.assertIsNone(found[0].openalex_id)

    def test_record_with_doi_takes_abstract_only_from_the_same_doi(self):
        self.lookups["resolve_work_by_doi"].return_value = _work("A title", doi="10.1/mine")
        _, found = self.run_adapter("x.csv", "Title,DOI\nA title,10.1/Mine\n")
        self.assertEqual((found[0].doi, found[0].abstract), ("10.1/Mine", "Found abstract."))
        self.lookups["resolve_work_by_doi"].return_value = None
        self.lookups["resolve_work_by_title"].return_value = _work("A title", doi="10.1/other")
        _, found = self.run_adapter("x.csv", "Title,DOI\nA title,10.1/mine\n")
        self.assertEqual((found[0].doi, found[0].abstract), ("10.1/mine", None))

    def test_enrichment_rejects_a_dissimilar_title_match(self):
        other = _work("Cash crops and something else entirely")
        self.lookups["resolve_work_by_title"].return_value = other
        self.lookups["resolve_work_by_title_crossref"].return_value = other
        _, found = self.run_adapter("x.csv", 'Title\n"Cash transfers, revisited"\n')
        self.assertEqual((found[0].doi, found[0].abstract, found[0].openalex_id), (None, None, None))

    def _enriched(self, text, work):
        self.lookups["resolve_work_by_title"].return_value = work
        self.lookups["resolve_work_by_title_crossref"].return_value = work
        _, found = self.run_adapter("x.csv", text)
        return found[0].doi

    def test_enrichment_rejects_a_different_part_number(self):
        title = "The economics of rural road building in developing countries, Part "
        self.assertIsNone(self._enriched(f'Title\n"{title}I"\n', _work(f"{title}II")))
        self.assertIsNone(self._enriched(f'Title\n"{title}1"\n', _work(f"{title}2")))
        self.assertEqual(self._enriched(f'Title\n"{title}II"\n', _work(f"{title}II.")), "10.1/found")

    def test_enrichment_rejects_a_different_report_year_in_the_title(self):
        self.assertIsNone(self._enriched("Title\nAnnual Report of the Development Bank 2018\n",
                                         _work("Annual Report of the Development Bank 2019")))

    def test_enrichment_rejects_a_different_author_or_year(self):
        row = "Title,Authors,Year\nCash transfers,Jane M\u00fcller,{}\n"
        work = _work("Cash transfers")
        work.authors, work.year = ["Anna Schmidt"], 2000
        self.assertIsNone(self._enriched(row.format(2000), work))
        work.authors = ["J. Muller"]
        self.assertIsNone(self._enriched(row.format(2005), work))
        self.assertEqual(self._enriched(row.format(2001), work), "10.1/found")

    def test_placeholder_doi_text_is_dropped(self):
        rows = "Title,DOI\nA,N/A\nB,-\nC,none\nD,doi: 10.5/ok\n"
        _, found = self.run_adapter("x.csv", rows, enrich=False)
        self.assertEqual([c.doi for c in found], [None, None, None, "10.5/ok"])

    def test_file_with_no_records_warns(self):
        path = self.dir / "empty.ris"
        path.write_text("nothing here", encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            found = list(FileImportAdapter(path, "test", "a@example.org").search(Query(), 10))
        self.assertEqual(found, [])
        self.assertIn("WARNING", out.getvalue())

    def test_record_with_no_match_stays_a_no_doi_candidate(self):
        _, found = self.run_adapter("x.ris", "TY  - RPRT\nTI  - Lonely report\nER  - \n")
        self.assertEqual((found[0].doi, found[0].kind, found[0].title), (None, "report", "Lonely report"))

    def test_lookup_error_leaves_the_record_and_continues(self):
        self.lookups["resolve_work_by_title"].side_effect = ValueError("bad response")
        _, found = self.run_adapter("x.csv", "Title\nOne\nTwo\n")
        self.assertEqual([c.title for c in found], ["One", "Two"])

    def test_malformed_record_is_skipped_and_counted_not_fatal(self):
        bib = "@article{bad,\n  title = {Never closed,\n}\n@article{good,\n  title = {Good one}\n}\n"
        adapter, found = self.run_adapter("x.bib", bib, enrich=False)
        self.assertEqual([c.title for c in found], ["Good one"])
        self.assertEqual(adapter.skipped_records, 1)
        adapter, found = self.run_adapter("x.ris", "TY  - JOUR\nPY  - 2000\nER  - \n" + _RIS, enrich=False)
        self.assertEqual((len(found), adapter.skipped_records), (2, 1))

    def test_csv_without_a_title_column_is_an_error(self):
        with self.assertRaises(ValueError):
            self.run_adapter("x.csv", "Name,Year\nA,2000\n")


if __name__ == "__main__":
    unittest.main()
