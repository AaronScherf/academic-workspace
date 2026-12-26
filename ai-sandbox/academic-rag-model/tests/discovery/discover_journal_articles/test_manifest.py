import tempfile
import unittest
from pathlib import Path

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.manifest import (
    canonical_url,
    find_existing,
    is_doi_key,
    is_openalex_key,
    free_key,
    is_seen,
    load_manifest,
    manifest_key,
    manifest_path,
    record_outcome,
    save_manifest,
    skip_already_seen,
)


def _work(doi="10.1/abc", openalex_id="W1"):
    return Work(openalex_id=openalex_id, doi=doi, title="T", authors=[], year=2024, abstract=None)


class TestIdentifierMatching(unittest.TestCase):
    def test_find_existing_searches_identifiers_url_and_ignores_doi_case(self):
        manifest = {"W5": {"identifiers": ["10.1/abc", "wb:pad1"], "url": "https://e.org/r"}}
        for key in ("10.1/ABC", "http://www.e.org/r/", "wb:pad1"):
            self.assertEqual(find_existing(manifest, key), "W5", key)
        self.assertEqual(find_existing(manifest, "x", "WB", "PAD1"), "W5")
        self.assertIsNone(find_existing(manifest, "10.1/other"))

    def test_skip_already_seen_matches_old_and_new_entries_on_any_identifier(self):
        manifest = {"10.1/OLD": {"status": "fetched"},
                    "W2": {"status": "relevant", "identifiers": ["https://e.org/new"]}}
        counts = {"already_seen": 0}
        works = [_work(doi="10.1/old", openalex_id="W9"),
                 Candidate(title="T", urls=["http://www.e.org/new"]),
                 _work(doi="10.1/fresh", openalex_id="W3")]
        self.assertEqual(len(list(skip_already_seen(works, manifest, counts))), 1)
        self.assertEqual(counts["already_seen"], 2)


class TestFreeKey(unittest.TestCase):
    def test_never_returns_a_taken_key(self):
        url = "https://e.org/p"
        self.assertEqual(free_key({}, url, "WB", "2"), url)
        self.assertEqual(free_key({url: {}}, url, "WB", "2"), "wb:2")
        for manifest, issuer in (({url: {}}, None), ({url: {}, "wb:2": {}}, "WB")):
            key = free_key(manifest, url, issuer, "2")
            self.assertNotIn(key, manifest)
            self.assertTrue(key.startswith(url + "#"), key)
            self.assertEqual(key, free_key(manifest, url, issuer, "2"))


class TestCanonicalUrl(unittest.TestCase):
    def test_blank_query_values_and_route_fragments_keep_documents_apart(self):
        for a, b in (("https://e.org/get?12345", "https://e.org/get?67890"),
                     ("https://e.org/app#/doc/1", "https://e.org/app#/doc/2"),
                     ("https://e.org/app#!doc1", "https://e.org/app#!doc2")):
            self.assertNotEqual(canonical_url(a), canonical_url(b), a)

    def test_ordinary_urls_are_unchanged(self):
        self.assertEqual(canonical_url("http://WWW.E.org/a/b.pdf/?id=3&utm_source=x&ref=#page=2"),
                         "https://e.org/a/b.pdf?id=3")


class TestManifestPath(unittest.TestCase):
    def test_lives_under_dot_discovery(self):
        path = manifest_path("/some/articles/dir")
        self.assertEqual(path, Path("/some/articles/dir") / ".discovery" / "seen.json")


class TestLoadSaveManifest(unittest.TestCase):
    def test_load_missing_file_returns_empty_dict(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(load_manifest(Path(tmp) / "seen.json"), {})

    def test_save_then_load_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "seen.json"
            save_manifest(path, {"10.1/abc": {"status": "fetched"}})
            self.assertEqual(load_manifest(path), {"10.1/abc": {"status": "fetched"}})
            self.assertTrue(path.exists())


class TestManifestKey(unittest.TestCase):
    def test_prefers_doi(self):
        self.assertEqual(manifest_key(_work(doi="10.1/abc", openalex_id="W1")), "10.1/abc")

    def test_falls_back_to_openalex_id_without_doi(self):
        self.assertEqual(manifest_key(_work(doi=None, openalex_id="W1")), "W1")


class TestIsSeenAndRecordOutcome(unittest.TestCase):
    def test_is_seen(self):
        manifest = {"10.1/abc": {"status": "fetched"}}
        self.assertTrue(is_seen(manifest, "10.1/abc"))
        self.assertFalse(is_seen(manifest, "10.1/other"))

    def test_record_outcome_adds_entry_with_status_and_folder(self):
        manifest = {}
        record_outcome(manifest, "10.1/abc", "fetched", folder="climate-displacement")
        entry = manifest["10.1/abc"]
        self.assertEqual(entry["status"], "fetched")
        self.assertEqual(entry["folder"], "climate-displacement")
        self.assertIn("fetched_at", entry)

    def test_record_outcome_without_folder(self):
        manifest = {}
        record_outcome(manifest, "10.1/abc", "needs_manual")
        self.assertEqual(manifest["10.1/abc"]["status"], "needs_manual")
        self.assertNotIn("folder", manifest["10.1/abc"])

    def test_record_outcome_merges_metadata(self):
        # Per user request 2026-09-02: needs_manual entries should carry
        # enough info (title, link, folder) to build a click-through
        # worklist without re-querying OpenAlex later.
        manifest = {}
        record_outcome(
            manifest, "10.1/abc", "needs_manual", folder="mobile-money",
            metadata={"title": "A Paper", "authors": ["Jane Doe"], "year": 2024,
                      "doi_url": "https://doi.org/10.1/abc"},
        )
        entry = manifest["10.1/abc"]
        self.assertEqual(entry["title"], "A Paper")
        self.assertEqual(entry["authors"], ["Jane Doe"])
        self.assertEqual(entry["year"], 2024)
        self.assertEqual(entry["doi_url"], "https://doi.org/10.1/abc")
        self.assertEqual(entry["folder"], "mobile-money")

    def test_record_outcome_without_metadata_unaffected(self):
        manifest = {}
        record_outcome(manifest, "10.1/abc", "fetched", folder="mobile-money")
        self.assertNotIn("title", manifest["10.1/abc"])


class TestSkipAlreadySeen(unittest.TestCase):
    def test_filters_seen_and_counts_them(self):
        manifest = {"10.1/seen": {"status": "fetched"}}
        works = [_work(doi="10.1/seen"), _work(doi="10.1/new")]
        counts = {"already_seen": 0}
        result = list(skip_already_seen(works, manifest, counts))
        self.assertEqual([w.doi for w in result], ["10.1/new"])
        self.assertEqual(counts["already_seen"], 1)

    def test_proposed_status_also_treated_as_seen(self):
        manifest = {"10.1/proposed": {"status": "proposed"}}
        works = [_work(doi="10.1/proposed")]
        counts = {"already_seen": 0}
        result = list(skip_already_seen(works, manifest, counts))
        self.assertEqual(result, [])
        self.assertEqual(counts["already_seen"], 1)

    def _unseen(self, manifest, *candidates):
        counts = {"already_seen": 0}
        return [c.title for c in skip_already_seen(candidates, manifest, counts)]

    def test_matches_openalex_id_even_when_the_candidate_also_has_a_doi(self):
        manifest = {"W1": {"status": "fetched"}}
        self.assertEqual(self._unseen(manifest, _work(doi="10.1/abc", openalex_id="W1")), [])

    def test_candidate_without_ids_matches_issuer_and_document_number(self):
        manifest = {"https://example.org/a": {"issuer": "World Bank", "issuer_doc_id": "WPS1"}}
        self.assertEqual(self._unseen(
            manifest,
            Candidate(title="known", issuer="world bank", issuer_doc_id="wps1"),
            Candidate(title="new", issuer="world bank", issuer_doc_id="wps2"),
        ), ["new"])

    def test_candidate_urls_match_keys_and_aliases_canonically(self):
        manifest = {
            "https://example.org/report": {"status": "fetched"},
            "10.1/x": {"aliases": ["https://example.org/copy?utm_source=a"]},
        }
        self.assertEqual(self._unseen(
            manifest,
            Candidate(title="by key", urls=["http://www.example.org/report/"]),
            Candidate(title="by alias", urls=["https://example.org/copy"]),
            Candidate(title="new", urls=["https://example.org/other", ""]),
            Candidate(title="no ids at all"),
        ), ["new", "no ids at all"])


if __name__ == "__main__":
    unittest.main()


class TestUnparseableUrls(unittest.TestCase):
    def test_canonical_url_drops_it(self):
        from discovery.discover_journal_articles.manifest import canonical_url
        self.assertEqual(canonical_url("http://[oops"), "")

    def test_matching_ignores_it_on_either_side(self):
        from discovery.discover_journal_articles.manifest import find_by_ids
        manifest = {"10.1/a": {"url": "http://[oops", "identifiers": ["http://[oops"]}}
        self.assertIsNone(find_by_ids(manifest, ["http://[bad"]))
        self.assertEqual(find_by_ids(manifest, ["10.1/a", "http://[bad"]), "10.1/a")


class TestTitleKey(unittest.TestCase):
    def test_only_an_empty_title_has_no_key(self):
        from discovery.discover_journal_articles.manifest import title_key
        for empty in (None, "", "   "):
            self.assertIsNone(title_key(empty, 2020, []))
        self.assertIsNotNone(title_key("????", None, []))


def test_every_kind_of_legacy_doi_key_is_a_doi_key():
    for key in ("10.1257/aer.p20151016", "10.1016/S0140-6736(05)12345-6", "10.2139/ssrn.123", "10.1/abc",
                "10.1002/(SICI)1099-1050(199601)5:1<1::AID-HEC1>3.0.CO;2-#", "10.1000.10/x"):
        assert is_doi_key(key), key
    for key in ("https://openalex.org/W1", "https://gao.gov/a", "wb:pad1", "title:" + "a" * 40, "wb:10.1/a"):
        assert not is_doi_key(key), key
        assert is_openalex_key(key) == key.startswith("https://openalex.org/"), key
