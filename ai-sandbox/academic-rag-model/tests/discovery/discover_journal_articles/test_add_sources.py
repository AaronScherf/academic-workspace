import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

from discovery.discover_journal_articles.add_sources import add_sources
from discovery.discover_journal_articles.manifest import (
    canonical_url, entry_kind, find_existing, load_manifest, load_project_folders, manifest_path, record_outcome,
    save_manifest,
)
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist

GAO = {"title": "Benefit-Cost Practice at Federal Agencies", "url": "https://www.gao.gov/products/gao-21-140/?utm_source=x",
       "kind": "report", "issuer": "GAO", "issuer_doc_id": "GAO-21-140", "folder": "abca-benefit-cost",
       "access_note": "open PDF on the product page"}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fails any test that tries to reach the network, even where the code swallows the error."""
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield
    assert not attempts, f"live network call attempted: {attempts}"


class TestKeys(unittest.TestCase):
    def test_canonical_url_drops_scheme_www_tracking_fragment_and_trailing_slash(self):
        self.assertEqual(canonical_url("http://WWW.GAO.gov/products/gao-21-140/?utm_source=x&id=2#top"),
                         "https://gao.gov/products/gao-21-140?id=2")

    def test_kind_is_derived_for_old_entries(self):
        self.assertEqual(entry_kind("10.1/abc", {}), "journal_article")
        self.assertEqual(entry_kind("https://openalex.org/W1", {}), "journal_article")
        self.assertEqual(entry_kind("https://openalex.org/W1", {"work_type": "preprint"}), "working_paper")
        self.assertEqual(entry_kind("https://gao.gov/x", {}), "web_page")
        self.assertEqual(entry_kind("https://gao.gov/x", {"kind": "report"}), "report")

    def test_find_existing_uses_key_alias_and_issuer_id(self):
        manifest = {"https://gao.gov/a": {"issuer": "GAO", "issuer_doc_id": "GAO-21-140", "aliases": ["https://x.org/b"]}}
        self.assertEqual(find_existing(manifest, "https://gao.gov/a"), "https://gao.gov/a")
        self.assertEqual(find_existing(manifest, "https://x.org/b"), "https://gao.gov/a")
        self.assertEqual(find_existing(manifest, "https://other/c", "gao", "gao-21-140"), "https://gao.gov/a")
        self.assertIsNone(find_existing(manifest, "https://other/c", "GAO", "GAO-99-1"))


class TestSharedLandingPage(unittest.TestCase):
    def test_two_dois_on_one_page_are_two_entries(self):
        items = [{"title": f"Report {n}", "url": "https://issuer.org/publications", "doi": f"10.1/{n}"}
                 for n in ("a", "b")]
        with tempfile.TemporaryDirectory() as tmp:
            results = add_sources(items, tmp)
        self.assertEqual([r["outcome"] for r in results], ["needs_manual", "needs_manual"])


    def test_two_document_numbers_on_one_page_stay_two_entries_across_reruns(self):
        items = [{"title": f"Report {n}", "url": "https://issuer.org/publications", "issuer": "WB", "issuer_doc_id": n}
                 for n in ("1", "2")]
        with tempfile.TemporaryDirectory() as tmp:
            first = add_sources(items, tmp)
            second = add_sources(items, tmp)
            manifest = load_manifest(manifest_path(tmp))
        self.assertEqual(sorted(e["issuer_doc_id"] for e in manifest.values()), ["1", "2"])
        self.assertEqual([r["outcome"] for r in second], ["already_seen", "already_seen"])
        self.assertEqual([r["key"] for r in second], [r["key"] for r in first])
        self.assertEqual([r["key"] for r in first], ["https://issuer.org/publications", "wb:2"])


class TestMixedList(unittest.TestCase):
    def _manifest_with_journal_and_openalex(self, tmp):
        manifest = load_manifest(manifest_path(tmp))
        record_outcome(manifest, "10.1/abc", "needs_manual", folder="economics", metadata={
            "title": "A Journal Paper", "doi_url": "https://doi.org/10.1/abc"})
        record_outcome(manifest, "https://openalex.org/W9", "needs_manual", folder="economics", metadata={
            "title": "An OpenAlex Only Working Paper"})
        save_manifest(manifest_path(tmp), manifest)

    def test_rows_are_labelled_by_kind_and_a_rerun_adds_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._manifest_with_journal_and_openalex(tmp)
            first = add_sources([GAO], tmp, project="abca")
            again = add_sources([{**GAO, "url": "https://gao.gov/other-landing-page"}, GAO], tmp, project="abca")
            self.assertEqual(first[0]["outcome"], "needs_manual")
            self.assertEqual([r["outcome"] for r in again], ["already_seen", "already_seen"])
            manifest = load_manifest(manifest_path(tmp))
            self.assertEqual(len(manifest), 3)
            self.assertIn("https://gao.gov/other-landing-page", manifest["https://gao.gov/products/gao-21-140"]["aliases"])

            text = (tmp / "needs_manual_downloads.md").read_text(encoding="utf-8")
            self.assertIn("[Benefit-Cost Practice at Federal Agencies](https://gao.gov/products/gao-21-140)", text)
            self.assertIn("No DOI · report · GAO GAO-21-140", text)
            self.assertIn("Access: open PDF on the product page", text)
            self.assertIn("No DOI · journal article", text)       # the OpenAlex-only work
            self.assertNotIn("A Journal Paper\n  - No DOI", text)       # a DOI journal row carries no label
            self.assertIn("research/journal-articles/abca-benefit-cost/", text)

    def test_project_flag_pins_and_lists_the_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            add_sources([GAO], tmp, project="abca")
            self.assertEqual(load_project_folders(tmp), {"abca-benefit-cost"})
            self.assertEqual(load_manifest(manifest_path(tmp))["https://gao.gov/products/gao-21-140"]["projects"], ["abca"])

    def test_bad_items_are_rejected_not_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = add_sources([{"title": "No url"}, {**GAO, "kind": "blog"}], tmp)
            self.assertEqual([r["outcome"] for r in out], ["rejected", "rejected"])
            self.assertEqual(load_manifest(manifest_path(tmp)), {})

    def test_marks_on_a_no_doi_row_behave_as_for_a_doi_row(self):
        link = "https://gao.gov/products/gao-21-140"
        other = {"title": "World Bank ICR", "url": "https://documents.worldbank.org/en/publication/documents-reports/x",
                 "kind": "evaluation", "issuer": "World Bank", "issuer_doc_id": "ICR0001"}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            add_sources([GAO, other], tmp)
            path = tmp / "needs_manual_downloads.md"
            lines = path.read_text(encoding="utf-8").splitlines()
            marked = []
            for line in lines:
                if line.startswith("- [ ] [Benefit-Cost"):
                    line = line.replace("- [ ]", "- [u]")      # not relevant: leaves for good
                elif line.startswith("- [ ] [World Bank"):
                    line = line.replace("- [ ]", "- [x]")      # ticked but nothing converted yet
                marked.append(line)
            path.write_text("\n".join(marked), encoding="utf-8")

            write_needs_manual_worklist(load_manifest(manifest_path(tmp)), tmp)
            manifest = load_manifest(manifest_path(tmp))
            self.assertEqual(manifest[link]["status"], "skipped_irrelevant")
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("Benefit-Cost Practice", text)
            self.assertIn("- [x] [World Bank ICR]", text)
            self.assertIn("Ticked, but not found in converted papers yet", text)

            # Converted text that prints the issuer document number confirms the ticked row.
            (tmp / "abca-benefit-cost" / "processed_outputs").mkdir(parents=True)
            (tmp / "abca-benefit-cost" / "processed_outputs" / "icr.md").write_text("Report No: ICR0001", encoding="utf-8")
            write_needs_manual_worklist(load_manifest(manifest_path(tmp)), tmp)
            self.assertEqual(load_manifest(manifest_path(tmp))[
                "https://documents.worldbank.org/en/publication/documents-reports/x"]["status"], "downloaded")

    def test_skipped_row_is_not_offered_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            add_sources([GAO], tmp)
            manifest = load_manifest(manifest_path(tmp))
            manifest["https://gao.gov/products/gao-21-140"]["status"] = "skipped_irrelevant"
            save_manifest(manifest_path(tmp), manifest)
            self.assertEqual(add_sources([GAO], tmp)[0]["outcome"], "already_seen")


def test_add_sources_two_urls_one_report_is_one_entry(tmp_path):
    out = add_sources([GAO, {**GAO, "url": "https://gao.gov/assets/gao-21-140.pdf"}], tmp_path)
    assert [r["outcome"] for r in out] == ["needs_manual", "already_seen"]
    assert len(load_manifest(manifest_path(tmp_path))) == 1


def test_add_sources_return_shape_unchanged(tmp_path):
    out = add_sources([GAO, {"title": "No url"}], tmp_path)
    assert out == [
        {"title": GAO["title"], "key": "https://gao.gov/products/gao-21-140", "outcome": "needs_manual", "reason": ""},
        {"title": "No url", "key": None, "outcome": "rejected", "reason": "missing url"},
    ]
    entry = load_manifest(manifest_path(tmp_path))["https://gao.gov/products/gao-21-140"]
    assert entry["url"] == entry["doi_url"] == "https://gao.gov/products/gao-21-140"
    assert (entry["kind"], entry["issuer"], entry["issuer_doc_id"]) == ("report", "GAO", "GAO-21-140")
    assert entry["access_note"] == GAO["access_note"] and entry["folder"] == "abca-benefit-cost"
    assert entry["status"] == "needs_manual" and entry["entry_id"] and entry["candidate"]["source"] == "manual_list"


def test_a_doi_item_keeps_its_listed_url(tmp_path):
    add_sources([{"title": "T", "url": "https://issuer.org/a", "doi": "10.1234/ABC"}], tmp_path)
    entry = load_manifest(manifest_path(tmp_path))["10.1234/abc"]
    assert entry["doi_url"] == entry["url"] == "https://issuer.org/a"


def test_a_relevant_entry_named_in_a_list_moves_to_needs_manual(tmp_path):
    save_manifest(manifest_path(tmp_path), {"10.1234/a": {
        "status": "relevant", "title": "Found by search", "authors": ["Ada Smith"], "year": 2020,
        "relevance_score": 0.8, "kind": "journal_article", "candidate": {"title": "Found by search"}}})
    out = add_sources([{"title": "Listed title", "url": "https://issuer.org/a", "doi": "10.1234/a",
                        "access_note": "library", "folder": "reports"}], tmp_path, project="abca")
    assert out == [{"title": "Listed title", "key": "10.1234/a", "outcome": "needs_manual", "reason": ""}]
    entry = load_manifest(manifest_path(tmp_path))["10.1234/a"]
    assert entry["status"] == "needs_manual" and entry["title"] == "Listed title"
    assert (entry["authors"], entry["year"], entry["relevance_score"]) == (["Ada Smith"], 2020, 0.8)
    assert entry["kind"] == "journal_article" and entry["url"] == "https://issuer.org/a"
    assert (entry["access_note"], entry["folder"], entry["projects"]) == ("library", "reports", ["abca"])
    assert load_project_folders(tmp_path) == {"reports"}


def test_an_entry_record_relevant_finds_is_never_downgraded(tmp_path):
    save_manifest(manifest_path(tmp_path), {"10.1234/a": {"status": "fetched", "folder": "economics", "title": "Had"}})
    with patch("discovery.discover_journal_articles.add_sources.find_by_ids", return_value=None):
        out = add_sources([{"title": "T", "url": "https://issuer.org/a", "doi": "10.1234/a"}], tmp_path)
    assert (out[0]["outcome"], out[0]["key"]) == ("already_seen", "10.1234/a")
    entry = load_manifest(manifest_path(tmp_path))["10.1234/a"]
    assert (entry["status"], entry["folder"], entry["title"]) == ("fetched", "economics", "Had")


def test_project_tags_are_merged_on_an_existing_entry(tmp_path):
    save_manifest(manifest_path(tmp_path), {"10.1234/a": {"status": "relevant", "title": "Found", "projects": ["one"]}})
    add_sources([{"title": "T", "url": "https://issuer.org/a", "doi": "10.1234/a"}], tmp_path, project="two")
    assert load_manifest(manifest_path(tmp_path))["10.1234/a"]["projects"] == ["one", "two"]


def _titles(tmp_path):
    return sorted(e["title"] for e in load_manifest(manifest_path(tmp_path)).values())


def test_different_documents_on_one_page_are_two_entries_across_reruns(tmp_path):
    items = [{"title": t, "url": "https://repo.org/search"} for t in ("Water report", "Roads evaluation")]
    first, second = add_sources(items, tmp_path), add_sources(items, tmp_path)
    assert [r["outcome"] for r in first] == ["needs_manual"] * 2
    assert [(r["outcome"], r["key"]) for r in second] == [("already_seen", r["key"]) for r in first]
    assert _titles(tmp_path) == ["Roads evaluation", "Water report"]


def test_one_report_under_two_spellings_of_its_url_is_one_entry(tmp_path):
    out = add_sources([{"title": "Water report", "url": "https://www.repo.org/r/?utm_source=x"},
                       {"title": "Water Report", "url": "http://repo.org/r"}], tmp_path)
    assert [r["outcome"] for r in out] == ["needs_manual", "already_seen"]


@pytest.mark.parametrize("numbered_first", [True, False])
def test_a_retitled_rerun_with_a_document_number_on_one_side_is_the_same_entry(tmp_path, numbered_first):
    number = {"issuer": "WB", "issuer_doc_id": "PAD1"}
    old = {"title": "Water report (draft)", "url": "https://repo.org/r", **(number if numbered_first else {})}
    new = {"title": "Evaluation of rural supply", "url": "https://repo.org/r", **({} if numbered_first else number)}
    [first], [second] = add_sources([old], tmp_path), add_sources([new], tmp_path)
    assert (second["outcome"], second["key"]) == ("already_seen", first["key"])
    assert "Water report (draft)" in second["reason"]  # said, as it could be another document on that page
    assert _titles(tmp_path) == ["Water report (draft)"]


def test_a_numbered_and_an_unnumbered_item_in_one_list_stay_apart(tmp_path):
    items = [{"title": "Water report", "url": "https://repo.org/s", "issuer": "WB", "issuer_doc_id": "1"},
             {"title": "Roads evaluation", "url": "https://repo.org/s"}]
    add_sources(items, tmp_path)
    add_sources(items, tmp_path)
    assert _titles(tmp_path) == ["Roads evaluation", "Water report"]


def test_a_retitled_item_moves_the_relevant_entry_it_matches(tmp_path):
    save_manifest(manifest_path(tmp_path), {"https://repo.org/r": {
        "status": "relevant", "title": "Water report", "candidate": {"title": "Water report"}}})
    [out] = add_sources([{"title": "Rural supply", "url": "https://repo.org/r", "issuer": "WB",
                          "issuer_doc_id": "1"}], tmp_path)
    assert (out["outcome"], out["key"]) == ("needs_manual", "https://repo.org/r")
    assert _titles(tmp_path) == ["Rural supply"]


def test_items_whose_url_is_no_address_are_keyed_by_title(tmp_path):
    items = [{"title": t, "url": "N/A"} for t in ("Water report", "Roads evaluation")]
    first, second = add_sources(items, tmp_path), add_sources(items, tmp_path)
    assert all(r["key"].startswith("title:") and r["outcome"] == "needs_manual" for r in first)
    assert [r["outcome"] for r in second] == ["already_seen"] * 2
    manifest = load_manifest(manifest_path(tmp_path))
    assert len(manifest) == 2 and all("" not in e.get("aliases", []) for e in manifest.values())


if __name__ == "__main__":
    unittest.main()
