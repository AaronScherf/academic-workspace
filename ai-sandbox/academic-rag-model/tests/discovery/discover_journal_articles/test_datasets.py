"""Datasets are registered sources: no DOI, a kind, an issuer and the URL they come from; downloaded by hand and kept
raw. The registry (datasets.md) says what was downloaded, from where, on what date, and where the file lives."""
import json
import tempfile
import unittest
from pathlib import Path

from discovery.discover_journal_articles.add_sources import add_sources
from discovery.discover_journal_articles.datasets import register_dataset_file
from discovery.discover_journal_articles.manifest import is_journal_like, load_manifest, manifest_path, save_manifest
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist

PRICES = {"title": "Monthly food price series", "url": "https://data.example.org/prices?utm_source=x",
          "kind": "dataset", "issuer": "Example Bank", "issuer_doc_id": "EB-PRICES-2020", "folder": "market-data",
          "access_note": "registration required"}
KEY = "https://data.example.org/prices"


def seeded(tmp):
    add_sources([PRICES], tmp)
    return load_manifest(manifest_path(tmp))


class TestDatasetKind(unittest.TestCase):
    def test_a_dataset_is_recorded_without_a_doi_and_listed_for_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = add_sources([PRICES], tmp)
            self.assertEqual((out[0]["outcome"], out[0]["key"]), ("needs_manual", KEY))
            entry = load_manifest(manifest_path(tmp))[KEY]
            self.assertEqual((entry["kind"], entry["url"], entry["issuer"]), ("dataset", KEY, "Example Bank"))
            listing = (Path(tmp) / "needs_manual_downloads.md").read_text(encoding="utf-8")
            self.assertIn("No DOI · dataset · Example Bank EB-PRICES-2020", listing)
            self.assertIn("(https://data.example.org/prices)", listing)

    def test_rejected_items_say_why(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = add_sources([{"title": "T", "url": "https://example.org/x", "kind": "spreadsheet"},
                               {"title": "", "url": "https://example.org/y"},
                               {"title": "T", "url": ""}], tmp)
            self.assertEqual([r["outcome"] for r in out], ["rejected"] * 3)
            self.assertIn("kind", out[0]["reason"])
            self.assertIn("dataset", out[0]["reason"])
            self.assertIn("title", out[1]["reason"])
            self.assertIn("url", out[2]["reason"])
            self.assertEqual(add_sources([PRICES], tmp)[0]["reason"], "")

    def test_registry_identity_checks_do_not_apply_to_a_dataset(self):
        self.assertFalse(is_journal_like(KEY, {"kind": "dataset"}))
        self.assertFalse(is_journal_like("10.1234/abc", {"kind": "dataset"}))

    def test_a_dataset_is_never_matched_to_a_transcript(self):
        from tools.reconcile_needs_manual import reconcile
        with tempfile.TemporaryDirectory() as tmp:
            seeded(tmp)
            md = Path(tmp) / "market-data" / "processed_outputs" / "paper.md"
            md.parent.mkdir(parents=True)
            md.write_text("Monthly food price series\nEB-PRICES-2020\n", encoding="utf-8")
            result = reconcile(tmp)
            self.assertEqual(result["confirmed"], [])
            self.assertEqual(load_manifest(manifest_path(tmp))[KEY]["status"], "needs_manual")

    def test_entries_without_a_kind_behave_as_before(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {"10.1/abc": {"status": "needs_manual", "title": "A Paper", "folder": "x",
                                     "doi_url": "https://doi.org/10.1/abc"}}
            text = write_needs_manual_worklist(manifest, tmp).read_text(encoding="utf-8")
            self.assertIn("[A Paper](https://doi.org/10.1/abc)", text)
            self.assertNotIn("dataset", text)
            self.assertFalse((Path(tmp) / "datasets.md").exists())


class TestDatasetDownloaded(unittest.TestCase):
    def _tick(self, tmp):
        path = Path(tmp) / "needs_manual_downloads.md"
        path.write_text(path.read_text(encoding="utf-8").replace("- [ ] [Monthly food", "- [x] [Monthly food"),
                        encoding="utf-8")

    def test_a_ticked_dataset_becomes_downloaded_with_its_source_and_date(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = seeded(tmp)
            self._tick(tmp)
            write_needs_manual_worklist(manifest, tmp)
            entry = load_manifest(manifest_path(tmp))[KEY]
            self.assertEqual(entry["status"], "downloaded")
            self.assertEqual(entry["downloaded_from"], KEY)
            self.assertRegex(entry["downloaded_on"], r"^\d{4}-\d{2}-\d{2}$")
            self.assertNotIn("Monthly food", (Path(tmp) / "needs_manual_downloads.md").read_text(encoding="utf-8"))
            registry = (Path(tmp) / "datasets.md").read_text(encoding="utf-8")
            self.assertIn("Monthly food price series", registry)
            self.assertIn("file location not recorded", registry)

    def test_registering_the_file_records_where_it_lives_and_leaves_it_raw(self):
        with tempfile.TemporaryDirectory() as tmp:
            seeded(tmp)
            raw = Path(tmp) / "market-data" / "prices_2020.xlsx"
            raw.parent.mkdir(parents=True)
            raw.write_bytes(b"PK\x03\x04 not really a spreadsheet")
            before = raw.read_bytes()
            entry = register_dataset_file(tmp, "https://data.example.org/prices/", raw)
            self.assertEqual((entry["status"], entry["local_path"]), ("downloaded", "market-data/prices_2020.xlsx"))
            self.assertEqual(raw.read_bytes(), before)
            self.assertEqual(list(raw.parent.iterdir()), [raw])  # nothing converted or written beside it
            registry = (Path(tmp) / "datasets.md").read_text(encoding="utf-8")
            self.assertIn("`research/journal-articles/market-data/prices_2020.xlsx`", registry)
            self.assertIn("https://data.example.org/prices", registry)
            self.assertIn("Example Bank", registry)

    def test_registering_a_missing_file_or_an_unknown_dataset_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            seeded(tmp)
            with self.assertRaises(FileNotFoundError):
                register_dataset_file(tmp, KEY, Path(tmp) / "nope.csv")
            real = Path(tmp) / "a.csv"
            real.write_text("x", encoding="utf-8")
            with self.assertRaises(KeyError):
                register_dataset_file(tmp, "https://elsewhere.org/none", real)

    def test_a_journal_entry_cannot_be_registered_as_a_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {"10.1/abc": {"status": "needs_manual", "title": "A Paper"}}
            save_manifest(manifest_path(tmp), manifest)
            real = Path(tmp) / "a.csv"
            real.write_text("x", encoding="utf-8")
            with self.assertRaises(KeyError):
                register_dataset_file(tmp, "10.1/abc", real)

    def test_the_registry_lists_pending_and_downloaded_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            other = {"title": "Rainfall grid", "url": "https://data.example.org/rain", "kind": "dataset",
                     "issuer": "Met Office"}
            add_sources([PRICES, other], tmp)
            raw = Path(tmp) / "rain.nc"
            raw.write_bytes(b"x")
            register_dataset_file(tmp, "https://data.example.org/rain", raw)
            registry = (Path(tmp) / "datasets.md").read_text(encoding="utf-8")
            self.assertIn("Downloaded (1)", registry)
            self.assertIn("Not yet downloaded (1)", registry)
            self.assertLess(registry.index("Rainfall grid"), registry.index("Monthly food price series"))


if __name__ == "__main__":
    unittest.main()
