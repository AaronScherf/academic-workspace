"""Crossref and DataCite adapters, against answers shaped as each API's documentation describes them."""
import argparse
import itertools
import unittest
from unittest import mock

from discovery.discover_journal_articles import discover
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources import crossref, datacite
from discovery.discover_journal_articles.sources.crossref import CrossrefAdapter
from discovery.discover_journal_articles.sources.datacite import DataCiteAdapter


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


class TestSourceChoice(unittest.TestCase):
    def _names(self, **args):
        adapters = discover._adapters(argparse.Namespace(**args), Query(topics=["cash"]), "me@example.org")
        return [a.name for a in adapters]

    def test_openalex_alone_unless_sources_are_named(self):
        self.assertEqual(self._names(), ["openalex"])
        self.assertEqual(self._names(source=None), ["openalex"])

    def test_named_sources_run_in_the_order_given_once_each(self):
        self.assertEqual(self._names(source=["datacite", "crossref", "datacite"]), ["datacite", "crossref"])


if __name__ == "__main__":
    unittest.main()
