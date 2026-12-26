"""Manual downloads: link each converted paper to its list entry, write its sidecar, stamp its card.

Regression for the 2026-12-16 finding that 38 of 49 voi-trial-design cards had no DOI: reconciliation marked ticked
downloads as downloaded but never recorded the pairing, and the card identity step reads only sidecars."""
import json
import tempfile
import unittest
from pathlib import Path

from core.indexer.index_card import compute_file_id, load_shard, make_failure_card, save_shard
from discovery.discover_journal_articles import manual_identity as mi
from discovery.discover_journal_articles.manifest import manifest_path, save_manifest

TITLE_A = "Expected value of sample information for trial design in agriculture"
TITLE_B = "Bayesian decision analysis of fertilizer recommendations under uncertainty"


def _entry(title, status="downloaded", year=2004, authors=("A. Author", "B. Author")):
    return {"title": title, "status": status, "year": year, "authors": list(authors), "folder": "voi-trial-design"}


class TestHeaderMatch(unittest.TestCase):
    def test_doi_or_title_in_the_opening_matches(self):
        self.assertTrue(mi.header_match("10.1/aaa", "x", "Intro text DOI 10.1/AAA more"))
        self.assertTrue(mi.header_match(None, TITLE_A, f"Journal of X\n{TITLE_A.upper()}\nBy someone"))

    def test_a_citation_deep_in_the_text_does_not_match(self):
        text = "word " * 3000 + "References: 10.1/aaa and " + TITLE_A
        self.assertFalse(mi.header_match("10.1/aaa", TITLE_A, text))

    def test_a_short_title_inside_a_longer_title_or_prose_is_another_paper(self):
        title = "The Humanitarian-Development-Peace Nexus"
        longer = "Working across the Humanitarian-Development-Peace Nexus: What can we learn from evaluations?"
        self.assertFalse(mi.header_match(None, title, longer))
        self.assertFalse(mi.header_match(None, title, f"Intro\nThis paper studies {title.lower()} and more."))

    def test_a_long_title_matches_anywhere_in_the_opening(self):
        text = "SCIENCE sciencemag.org\nPOLICY FORUM\nBy A. Author\n" + "word " * 50 + "Looking backward to move regulations forward" + " more"
        self.assertTrue(mi.header_match(None, "Looking backward to move regulations forward", text))

    def test_a_labelled_title_line_matches(self):
        text = "<!-- page 1 -->\nBristol University Press\nChapter Title: Climate Change, Conflicts and Migration\nChapter Author(s): A B"
        self.assertTrue(mi.header_match(None, "Climate Change, Conflicts and Migration", text))

    def test_a_title_wrapped_over_lines_still_matches(self):
        text = "<!-- page 1 -->\n\nTHE HUMANITARIAN-DEVELOPMENT-PEACE\nNEXUS\n\nBRIEFING"
        self.assertTrue(mi.header_match(None, "The Humanitarian-Development-Peace Nexus", text))

    def test_short_titles_never_match_by_title(self):
        self.assertFalse(mi.header_match(None, "Trial design", "Trial design in the header"))


class TestUniqueEntry(unittest.TestCase):
    def setUp(self):
        self.manifest = {"10.1/a": _entry(TITLE_A), "10.1/b": _entry(TITLE_B), "10.1/f": _entry("Fetched paper title here is long", status="fetched")}

    def test_exactly_one_entry_is_returned(self):
        key, entry = mi.unique_entry(f"{TITLE_A}\nbody", self.manifest)
        self.assertEqual(key, "10.1/a")

    def test_two_matching_entries_are_ambiguous(self):
        self.assertIsNone(mi.unique_entry(f"{TITLE_A}\n{TITLE_B}", self.manifest))

    def test_no_match_and_non_manual_entries_are_ignored(self):
        self.assertIsNone(mi.unique_entry("An unrelated paper", self.manifest))
        self.assertIsNone(mi.unique_entry("Fetched paper title here is long", self.manifest))


class TestStamping(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.articles = self.root / "journal-articles"
        self.folder = self.articles / "voi-trial-design"
        (self.folder / "processed_outputs").mkdir(parents=True)

    def _paper(self, stem, header, sidecar=None):
        pdf = self.folder / f"{stem}.pdf"
        pdf.write_bytes(f"%PDF-1.4 {stem}".encode())
        md = self.folder / "processed_outputs" / f"{stem}.md"
        md.write_text(header, encoding="utf-8")
        if sidecar is not None:
            pdf.with_suffix(".meta.json").write_text(json.dumps(sidecar), encoding="utf-8")
        return pdf

    def _card(self, pdf):
        rel = lambda p: p.relative_to(self.root).as_posix()
        return make_failure_card(compute_file_id(str(pdf)), rel(self.folder / "processed_outputs" / f"{pdf.stem}.md"),
                                 rel(pdf), "voi-trial-design", "journal_article")

    def test_writes_a_sidecar_with_identity_and_stamps_the_card(self):
        pdf = self._paper("pub-name-1", f"{TITLE_A}\nby authors")
        save_shard(str(self.root), "voi-trial-design", [self._card(pdf)])
        manifest = {"10.1/a": _entry(TITLE_A)}
        result = mi.stamp_manual_downloads(self.articles, manifest, index_root=self.root)
        self.assertEqual(result["written"], 1)
        side = json.loads(pdf.with_suffix(".meta.json").read_text(encoding="utf-8"))
        self.assertEqual((side["doi"], side["year"], side["title"]), ("10.1/a", 2004, TITLE_A))
        self.assertEqual(side["authors"], ["A. Author", "B. Author"])
        self.assertEqual(side["source_tier"], "manual_download")
        card = load_shard(str(self.root), "voi-trial-design")[0]
        self.assertEqual(card["doi"], "10.1/a")
        self.assertEqual(card["publication_year"], 2004)

    def test_an_existing_sidecar_is_never_overwritten(self):
        pdf = self._paper("pub-name-2", TITLE_A, sidecar={"title": "keep me", "doi": "10.9/keep"})
        mi.stamp_manual_downloads(self.articles, {"10.1/a": _entry(TITLE_A)})
        self.assertEqual(json.loads(pdf.with_suffix(".meta.json").read_text(encoding="utf-8"))["doi"], "10.9/keep")

    def test_ambiguous_and_unmatched_papers_get_no_sidecar(self):
        both = self._paper("pub-name-3", f"{TITLE_A}\n{TITLE_B}")
        none = self._paper("pub-name-4", "An unrelated paper")
        manifest = {"10.1/a": _entry(TITLE_A), "10.1/b": _entry(TITLE_B)}
        result = mi.stamp_manual_downloads(self.articles, manifest)
        self.assertEqual((result["written"], result["ambiguous"], result["unmatched"]), (0, 1, 1))
        self.assertFalse(both.with_suffix(".meta.json").exists() or none.with_suffix(".meta.json").exists())

    def test_plan_writes_nothing(self):
        pdf = self._paper("pub-name-5", TITLE_A)
        result = mi.stamp_manual_downloads(self.articles, {"10.1/a": _entry(TITLE_A)}, plan=True)
        self.assertEqual(result["written"], 1)
        self.assertFalse(pdf.with_suffix(".meta.json").exists())

    def test_reconcile_writes_sidecars_for_confirmed_downloads(self):
        from tools.reconcile_needs_manual import reconcile

        pdf = self._paper("pub-name-6", TITLE_A)
        entry = _entry(TITLE_A, status="needs_manual")
        entry["doi_url"] = "https://doi.org/10.1/a"
        save_manifest(manifest_path(self.articles), {"10.1/a": entry})
        reconcile(self.articles)
        self.assertTrue(pdf.with_suffix(".meta.json").exists())


if __name__ == "__main__":
    unittest.main()


def test_the_sidecar_of_a_manual_download_carries_the_reference_check_note():
    entry = {**_entry(TITLE_A, status="needs_manual"), "reference_check_note": "registry gives no publication year; author and title agree"}
    assert mi.sidecar_data("10.1/aaa", entry)["reference_check_note"] == "registry gives no publication year; author and title agree"


def test_a_manual_download_without_a_note_gets_no_note_key():
    assert "reference_check_note" not in mi.sidecar_data("10.1/aaa", _entry(TITLE_A, status="needs_manual"))


def test_only_a_doi_key_is_taken_for_a_doi():
    from discovery.discover_journal_articles.manual_identity import _doi_of
    assert _doi_of("wb:pad1", {}) is None
    assert _doi_of("wb:pad1", {"doi_url": "https://doi.org/10.1/a"}) == "10.1/a"
    assert _doi_of("10.1/AAA", {}) == "10.1/AAA"
