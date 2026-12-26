import json
import tempfile
import unittest
from pathlib import Path

from discovery.discover_journal_articles.add_sources import add_sources
from discovery.discover_journal_articles.manifest import (
    canonical_url, entry_kind, find_existing, load_manifest, load_project_folders, manifest_path, record_outcome,
    save_manifest,
)
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist

GAO = {"title": "Benefit-Cost Practice at Federal Agencies", "url": "https://www.gao.gov/products/gao-21-140/?utm_source=x",
       "kind": "report", "issuer": "GAO", "issuer_doc_id": "GAO-21-140", "folder": "abca-benefit-cost",
       "access_note": "open PDF on the product page"}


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


if __name__ == "__main__":
    unittest.main()
