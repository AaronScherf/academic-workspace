"""Crossref and DataCite adapters, against answers shaped as each API's documentation describes them."""
import argparse
import itertools
import unittest
from unittest import mock

from discovery.discover_journal_articles import discover
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources import crossref, datacite, worldbank, reliefweb
from discovery.discover_journal_articles.sources.crossref import CrossrefAdapter
from discovery.discover_journal_articles.sources.datacite import DataCiteAdapter
from discovery.discover_journal_articles.sources.reliefweb import ReliefWebAdapter
from discovery.discover_journal_articles.sources.worldbank import WorldBankAdapter


def _response(payload):
    return mock.Mock(json=mock.Mock(return_value=payload))


def _item(n, **extra):
    return {"DOI": f"10.1/{n}", "title": [f"Paper {n}"], "type": "journal-article",
            "author": [{"given": "Ann", "family": "Lee"}], **extra}


def _cr_page(*items, cursor=None):
    message = {"items": list(items)}
    if cursor:
        message["next-cursor"] = cursor
    return _response({"status": "ok", "message": message})


def _attributes(n, **extra):
    return {"doi": f"10.5/{n}", "titles": [{"title": f"Report {n}"}], "creators": [{"name": "Lee, Ann"}],
            "types": {"resourceTypeGeneral": "Report"}, **extra}


def _dc_page(*attributes, next_url=None):
    links = {"next": next_url} if next_url else {}
    return _response({"data": [{"id": a["doi"], "attributes": a} for a in attributes], "links": links})


class _Fetch(unittest.TestCase):
    module = None

    def setUp(self):
        self.fetch = self._patch(self.module, "fetch_with_retries")
        self.sleep = self._patch(self.module.time, "sleep")

    def _patch(self, target, name):
        patcher = mock.patch.object(target, name)
        self.addCleanup(patcher.stop)
        return patcher.start()


class TestCrossrefAdapter(_Fetch):
    module = crossref

    def test_declares_capabilities(self):
        adapter = CrossrefAdapter(None)
        self.assertEqual((adapter.name, adapter.supports), ("crossref", frozenset({"topic", "author"})))
        self.assertTrue(adapter.returns_abstracts)
        self.assertFalse(adapter.has_citation_graph)

    def test_maps_a_documented_work_record(self):
        self.fetch.return_value = _cr_page(_item(
            "a", title=["Cash &amp; <i>Food</i>"], publisher="Pub", URL="https://doi.org/10.1/a", type="posted-content",
            abstract="<jats:title>Abstract</jats:title><jats:p>Cash transfers &amp; diets.</jats:p>",
            issued={"date-parts": [[2021, 3]]}, author=[{"given": "Ann", "family": "Lee"}, {"name": "The Group"}],
        ))
        (found,) = CrossrefAdapter(None).search(Query(topics=["cash"]), 5)
        self.assertEqual(found.title, "Cash & Food")
        self.assertEqual(found.authors, ["Ann Lee", "The Group"])
        self.assertEqual((found.doi, found.year, found.kind, found.issuer), ("10.1/a", 2021, "working_paper", "Pub"))
        self.assertEqual(found.abstract, "Cash transfers & diets.")
        self.assertEqual(found.urls, ["https://doi.org/10.1/a"])
        self.assertEqual((found.source, found.source_id, found.query_label), ("crossref", "10.1/a", "cash"))

    def test_skips_other_record_types_and_records_without_title_or_doi(self):
        self.fetch.return_value = _cr_page(
            _item("data", type="dataset"), _item("notitle", title=[]), _item("nodoi", DOI=""), _item("kept"))
        found = list(CrossrefAdapter(None).search(Query(topics=["cash"]), 10))
        self.assertEqual([c.doi for c in found], ["10.1/kept"])

    def test_asks_for_documents_in_relevance_order(self):
        # Without a sort, cursor paging returns matches in no useful order (seen live 2026-12-29).
        self.fetch.return_value = _cr_page()
        list(CrossrefAdapter(None).search(Query(topics=["cash"]), 5))
        params = self.fetch.call_args.kwargs["params"]
        self.assertEqual((params["sort"], params["order"]), ("relevance", "desc"))
        self.assertIn("type:journal-article", params["filter"].split(","))
        self.assertNotIn("component", params["filter"])

    def test_follows_the_cursor_and_pauses_between_pages(self):
        self.fetch.side_effect = [_cr_page(_item(1), _item(2), cursor="abc"), _cr_page(_item(3), cursor="def")]
        found = list(CrossrefAdapter(None).search(Query(topics=["cash"]), 2))
        self.assertEqual([c.doi for c in found], ["10.1/1", "10.1/2", "10.1/3"])
        params = [call.kwargs["params"] for call in self.fetch.call_args_list]
        self.assertEqual([p["cursor"] for p in params], ["*", "abc"])
        self.assertEqual((params[0]["query"], params[0]["rows"]), ("cash", 2))
        self.assertNotIn("mailto", params[0])
        self.sleep.assert_called_once_with(1.0)

    def test_requests_no_second_page_until_it_is_read(self):
        self.fetch.return_value = _cr_page(_item(1), _item(2), cursor="abc")
        list(itertools.islice(CrossrefAdapter(None).search(Query(topics=["cash"]), 2), 2))
        self.assertEqual(self.fetch.call_count, 1)

    def test_contact_address_is_sent_and_shortens_the_pause(self):
        self.fetch.side_effect = [_cr_page(_item(1), cursor="abc"), _cr_page()]
        list(CrossrefAdapter("me@example.org").search(Query(topics=["cash"]), 1))
        self.assertEqual(self.fetch.call_args.kwargs["params"]["mailto"], "me@example.org")
        self.sleep.assert_called_once_with(0.4)

    def test_author_search_drops_other_people(self):
        self.fetch.return_value = _cr_page(
            _item("yes"), _item("initial", author=[{"given": "A.", "family": "Lee"}]),
            _item("otherinitial", author=[{"given": "Bo", "family": "Lee"}]),
            _item("otherfamily", author=[{"given": "Ann", "family": "Park"}]))
        found = list(CrossrefAdapter(None).search(Query(authors=["Ann Lee"]), 10))
        self.assertEqual([c.doi for c in found], ["10.1/yes", "10.1/initial"])
        self.assertEqual(self.fetch.call_args.kwargs["params"]["query.author"], "Ann Lee")


    def test_author_search_gives_up_after_pages_with_nobody_by_that_name(self):
        other = [{"given": "Ann", "family": "Park"}]
        pages = [_cr_page(_item("yes"), cursor="c")] + [_cr_page(_item(n, author=other), cursor="c") for n in range(9)]
        self.fetch.side_effect = pages
        found = list(CrossrefAdapter(None).search(Query(authors=["Ann Lee"]), 1))
        self.assertEqual([c.doi for c in found], ["10.1/yes"])
        self.assertEqual(self.fetch.call_count, 4)


class TestDataCiteAdapter(_Fetch):
    module = datacite

    def test_declares_capabilities(self):
        adapter = DataCiteAdapter(None)
        self.assertEqual((adapter.name, adapter.supports), ("datacite", frozenset({"topic", "author"})))
        self.assertTrue(adapter.returns_abstracts)
        self.assertFalse(adapter.has_citation_graph)

    def test_maps_a_documented_doi_record(self):
        self.fetch.return_value = _dc_page(_attributes(
            "a", publicationYear=2019, publisher={"name": "Repo"}, url="https://repo.example/a",
            creators=[{"name": "Lee, Ann", "givenName": "Ann", "familyName": "Lee"}, {"name": "Park, Bo"},
                      {"name": "Survey Group", "nameType": "Organizational"}],
            descriptions=[{"description": "Tables", "descriptionType": "TableOfContents"},
                          {"description": "An  evaluation.", "descriptionType": "Abstract"}],
        ))
        (found,) = DataCiteAdapter(None).search(Query(topics=["cash"]), 5)
        self.assertEqual(found.authors, ["Ann Lee", "Bo Park", "Survey Group"])
        self.assertEqual((found.doi, found.year, found.kind, found.issuer), ("10.5/a", 2019, "report", "Repo"))
        self.assertEqual((found.title, found.abstract), ("Report a", "An evaluation."))
        self.assertEqual(found.urls, ["https://repo.example/a"])
        self.assertEqual((found.source, found.source_id, found.query_label), ("datacite", "10.5/a", "cash"))

    def test_asks_for_text_documents_only_and_keeps_query_syntax_out_of_keywords(self):
        self.fetch.return_value = _dc_page()
        list(DataCiteAdapter("me@example.org").search(Query(topics=['cash: "diets" (rural) AND/OR']), 7))
        params = self.fetch.call_args.kwargs["params"]
        self.assertEqual(params["query"], "cash diets rural and or")
        self.assertNotIn("dataset", params["resource-type-id"].split(","))
        self.assertIn("report", params["resource-type-id"].split(","))
        self.assertEqual((params["page[size]"], params["page[cursor]"], params["mailto"]), (7, 1, "me@example.org"))

    def test_author_search_names_every_part_of_the_name(self):
        self.fetch.return_value = _dc_page(_attributes("yes"), _attributes("no", creators=[{"name": "Park, Bo"}]))
        found = list(DataCiteAdapter(None).search(Query(authors=["Ann Lee"]), 5))
        self.assertEqual(self.fetch.call_args.kwargs["params"]["query"], "creators.name:(Ann AND Lee)")
        self.assertEqual([c.doi for c in found], ["10.5/yes"])

    def test_follows_links_next(self):
        next_url = "https://api.datacite.org/dois?page%5Bcursor%5D=xyz"
        self.fetch.side_effect = [_dc_page(_attributes(1), next_url=next_url), _dc_page(_attributes(2))]
        found = list(DataCiteAdapter(None).search(Query(topics=["cash"]), 1))
        self.assertEqual([c.doi for c in found], ["10.5/1", "10.5/2"])
        self.assertEqual(self.fetch.call_args.args, ("GET", next_url))
        self.sleep.assert_called_once()

    def test_does_not_follow_a_next_link_to_another_host(self):
        self.fetch.return_value = _dc_page(_attributes(1), next_url="https://elsewhere.example/dois")
        self.assertEqual(len(list(DataCiteAdapter(None).search(Query(topics=["cash"]), 1))), 1)
        self.assertEqual(self.fetch.call_count, 1)


def _wb_document(n, **extra):
    return {"id": str(n), "display_title": f"Study {n}", "docty": "Policy Research Working Paper",
            "url": f"http://documents.worldbank.org/curated/en/{n}", **extra}


def _wb_page(*documents, total=None):
    return _response({"total": len(documents) if total is None else total,
                      "documents": {**{f"D{d['id']}": d for d in documents}, "facets": {}}})


class TestWorldBankAdapter(_Fetch):
    module = worldbank

    def test_declares_capabilities(self):
        adapter = WorldBankAdapter(None)
        self.assertEqual((adapter.name, adapter.supports), ("worldbank", frozenset({"topic"})))
        self.assertTrue(adapter.returns_abstracts)
        self.assertFalse(adapter.has_citation_graph)

    def test_maps_a_record_shaped_as_the_api_answered(self):
        self.fetch.return_value = _wb_page(_wb_document(
            7, display_title="Cash  and\nFood", docdt="2021-09-22T04:00:00Z", dois="10.1596/1813-9450-9778",
            abstracts={"cdata!": "Cash transfers &amp; diets."}, pdfurl="http://documents.worldbank.org/7.pdf",
            authors={"0": {"author": "Gerard, Fran\u00e7ois"}, "1": {"author": "World Bank Group"}},
        ))
        (found,) = WorldBankAdapter(None).search(Query(topics=["cash"]), 5)
        self.assertEqual(found.title, "Cash and Food")
        self.assertEqual(found.authors, ["Fran\u00e7ois Gerard", "World Bank Group"])
        self.assertEqual((found.year, found.kind, found.doi), (2021, "working_paper", "10.1596/1813-9450-9778"))
        self.assertEqual(found.abstract, "Cash transfers & diets.")
        self.assertEqual((found.issuer, found.issuer_doc_id, found.source_id), ("World Bank", "7", "7"))
        self.assertEqual(found.urls, ["http://documents.worldbank.org/curated/en/7"])
        self.assertEqual((found.oa_url, found.is_oa), ("http://documents.worldbank.org/7.pdf", True))
        self.assertEqual((found.source, found.query_label), ("worldbank", "cash"))

    def test_a_record_without_optional_fields_is_kept(self):
        self.fetch.return_value = _wb_page(_wb_document(1, docty="Report"))
        (found,) = WorldBankAdapter(None).search(Query(topics=["cash"]), 5)
        self.assertEqual((found.doi, found.abstract, found.authors, found.oa_url, found.is_oa, found.kind),
                         (None, None, [], None, False, "report"))

    def test_leaves_out_briefs_and_keeps_paging_past_them(self):
        self.fetch.side_effect = [_wb_page(_wb_document(1, docty="Brief"), total=2),
                                  _wb_page(_wb_document(2, docty="Journal Article"), total=2)]
        found = list(WorldBankAdapter(None).search(Query(topics=["cash"]), 1))
        self.assertEqual([c.source_id for c in found], ["2"])

    def test_asks_for_publications_and_pages_by_offset(self):
        self.fetch.side_effect = [_wb_page(_wb_document(1), _wb_document(2), total=3),
                                  _wb_page(_wb_document(3), total=3)]
        found = list(WorldBankAdapter(None).search(Query(topics=["cash"]), 2))
        self.assertEqual([c.source_id for c in found], ["1", "2", "3"])
        params = [call.kwargs["params"] for call in self.fetch.call_args_list]
        self.assertEqual([p["os"] for p in params], [0, 2])
        self.assertEqual((params[0]["qterm"], params[0]["rows"], params[0]["majdocty_exact"]),
                         ("cash", 2, "Publications & Research"))
        self.sleep.assert_called_once()


class TestSourceChoice(unittest.TestCase):
    def _names(self, **args):
        adapters = discover._adapters(argparse.Namespace(**args), Query(topics=["cash"]), "me@example.org")
        return [a.name for a in adapters]

    def test_openalex_alone_unless_sources_are_named(self):
        self.assertEqual(self._names(), ["openalex"])
        self.assertEqual(self._names(source=None), ["openalex"])

    def test_named_sources_run_in_the_order_given_once_each(self):
        self.assertEqual(self._names(source=["datacite", "crossref", "datacite"]), ["datacite", "crossref"])
        self.assertEqual(self._names(source=["worldbank"]), ["worldbank"])


def _rw_report(n, **fields):
    return {"id": str(n), "fields": {"title": f"Evaluation {n}", **fields}}


def _rw_page(*reports, total=None):
    return _response({"totalCount": len(reports) if total is None else total, "count": len(reports),
                      "data": list(reports)})


class TestReliefWebAdapter(_Fetch):
    module = reliefweb

    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict("os.environ", {"RELIEFWEB_APPNAME": "my-app"})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_declares_capabilities(self):
        adapter = ReliefWebAdapter(None)
        self.assertEqual((adapter.name, adapter.supports), ("reliefweb", frozenset({"topic"})))
        self.assertTrue(adapter.returns_abstracts)
        self.assertFalse(adapter.has_citation_graph)

    def test_maps_a_report(self):
        self.fetch.return_value = _rw_page(_rw_report(
            7, title="Cash  and\nFood", body="**Cash** transfers &amp; diets. " + "x" * 3000,
            date={"original": "2021-09-22T00:00:00+00:00", "created": "2022-01-01T00:00:00+00:00"},
            source=[{"name": "World Food Programme"}], url="https://reliefweb.int/node/7",
            url_alias="https://reliefweb.int/report/x/cash", origin="https://wfp.org/cash",
            file=[{"url": "https://reliefweb.int/a.jpg", "mimetype": "image/jpeg"},
                  {"url": "https://reliefweb.int/a.pdf", "mimetype": "application/pdf"}],
        ))
        (found,) = ReliefWebAdapter(None).search(Query(topics=["cash"]), 5)
        self.assertEqual(found.title, "Cash and Food")
        self.assertEqual(found.authors, ["World Food Programme"])
        self.assertEqual(found.year, 2021)
        self.assertTrue(found.abstract.startswith("**Cash** transfers & diets."))
        self.assertEqual(len(found.abstract), 2000)
        self.assertEqual(found.urls, ["https://reliefweb.int/report/x/cash", "https://wfp.org/cash"])
        self.assertEqual((found.oa_url, found.is_oa), ("https://reliefweb.int/a.pdf", True))
        self.assertEqual((found.source, found.issuer, found.issuer_doc_id), ("reliefweb", "ReliefWeb", "7"))
        self.assertEqual((found.doi, found.kind, found.query_label), (None, "report", "cash"))

    def test_sparse_report_and_untitled_one(self):
        self.fetch.return_value = _rw_page(_rw_report(1, date={"created": "2019-05-01T00:00:00+00:00"}),
                                           _rw_report(2, title=""))
        (found,) = ReliefWebAdapter(None).search(Query(topics=["cash"]), 5)
        self.assertEqual((found.year, found.abstract, found.oa_url, found.is_oa, found.urls, found.authors),
                         (2019, None, None, False, [], []))

    def test_pages_by_offset_and_sends_the_appname_in_the_url_parameters(self):
        self.fetch.side_effect = [_rw_page(_rw_report(1), _rw_report(2), total=3), _rw_page(_rw_report(3), total=3)]
        found = list(ReliefWebAdapter(None).search(Query(topics=["cash"]), 2))
        self.assertEqual([c.issuer_doc_id for c in found], ["1", "2", "3"])
        first, second = self.fetch.call_args_list
        self.assertEqual(first.args, ("POST", "https://api.reliefweb.int/v2/reports"))
        self.assertEqual(first.kwargs["params"], {"appname": "my-app"})
        self.assertEqual(first.kwargs["json"]["query"], {"value": "cash"})
        self.assertEqual((first.kwargs["json"]["offset"], second.kwargs["json"]["offset"]), (0, 2))
        self.assertIn("body", first.kwargs["json"]["fields"]["include"])
        self.assertEqual(first.kwargs["json"]["filter"], {"operator": "AND", "conditions": [
            {"field": "format.name", "operator": "OR",
             "value": ["Evaluation and Lessons Learned", "Assessment", "Analysis"]},
            {"field": "language.code", "value": "en"},
        ]})
        self.assertEqual(self.sleep.call_count, 1)

    def test_without_an_appname_nothing_is_sent(self):
        with mock.patch.dict("os.environ", {"RELIEFWEB_APPNAME": ""}):
            with self.assertRaisesRegex(ValueError, "RELIEFWEB_APPNAME"):
                list(ReliefWebAdapter(None).search(Query(topics=["cash"]), 5))
        self.fetch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
