import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from discovery.discover_journal_articles import loose_match
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.manifest import load_manifest, manifest_path
from tools.audit_metadata import audit

TITLE = "Mobile money and household savings in rural Kenya"
TEXT = f"---\ntags: []\n---\n\n# {TITLE}\n\nAda Smith and Bo Jones. DOI: 10.1234/abc.\n\nAbstract. We study savings."


def _work(title=TITLE, doi="10.1234/abc", authors=("Ada Smith",), concepts=("Sociology",)):
    return Work(openalex_id="https://openalex.org/W7", doi=doi, title=title, authors=list(authors), year=2020,
                abstract=None, concepts=list(concepts))


def _loose_paper(root: Path, folder: str | None, stem: str = "dropped", text: str = TEXT):
    base = root / folder if folder else root
    (base / "processed_outputs").mkdir(parents=True, exist_ok=True)
    (base / f"{stem}.pdf").write_bytes(b"%PDF-1.4 fake")
    (base / "processed_outputs" / f"{stem}.md").write_text(text, encoding="utf-8")
    return base / f"{stem}.pdf"


class TestIdentify(unittest.TestCase):
    def test_a_printed_doi_that_the_registry_confirms_is_a_match(self):
        work, proposal, why = loose_match.identify(TEXT, "m@x", lambda d, m: _work(), lambda t, m: None)
        self.assertIsNotNone(work)
        self.assertIsNone(proposal)
        self.assertIn("10.1234/abc", why)

    def test_a_doi_whose_record_does_not_match_the_text_is_only_a_proposal(self):
        other = _work(title="Rainfall shocks and conflict in the Horn of Africa", authors=("Zed Other",))
        work, proposal, why = loose_match.identify(TEXT, "m@x", lambda d, m: other, lambda t, m: None)
        self.assertIsNone(work)
        self.assertEqual(proposal.title, other.title)

    def test_title_search_confirms_when_no_doi_is_printed(self):
        text = TEXT.replace("DOI: 10.1234/abc.", "")
        work, _, why = loose_match.identify(text, "m@x", lambda d, m: None, lambda t, m: _work())
        self.assertIsNotNone(work)
        self.assertIn("title search", why)

    def test_a_matching_title_with_no_author_in_the_text_is_not_confirmed(self):
        work, proposal, _ = loose_match.identify(TEXT, "m@x", lambda d, m: _work(authors=("Zed Other",)), lambda t, m: None)
        self.assertIsNone(work)
        self.assertIsNotNone(proposal)

    def test_a_ligature_in_the_converted_text_does_not_block_a_match(self):
        title = "Conditional cash transfers, civil conflict and insurgent influence: Experimental evidence"
        text = "---\n---\n\n# Conditional cash transfers, civil con\ufb02ict and insurgent in\ufb02uence: Experimental evidence\n\nBenjamin Crost, J. Felter."
        work, _, _ = loose_match.identify(text, "m@x", lambda d, m: None, lambda t, m: _work(title=title, authors=("Benjamin Crost",)))
        self.assertIsNotNone(work)

    def test_an_unrelated_title_search_hit_is_not_even_proposed(self):
        junk = _work(title="Multimaterial fabrication of microrobots at the limit of manufacturing twins", authors=("Q",))
        work, proposal, why = loose_match.identify("---\n---\n\nA scanned page with no printed identifier at all.",
                                                   "m@x", lambda d, m: None, lambda t, m: junk)
        self.assertEqual((work, proposal), (None, None))
        self.assertIn("nothing that resembles", why)

    def test_a_running_header_is_skipped_and_a_later_title_line_is_tried(self):
        text = f"---\n---\n\n<!-- page 1 -->\n\n\ufffd . Journal of Health Economics 18 1999 341\ufffd364\n\n# {TITLE}\n\nAda Smith."
        asked = []
        def by_title(t, m):
            asked.append(t)
            return _work() if t == TITLE else None
        work, _, _ = loose_match.identify(text, "m@x", lambda d, m: None, by_title)
        self.assertIsNotNone(work)
        self.assertEqual(asked, [TITLE])

    def test_url_and_volume_lines_are_not_title_candidates(self):
        head = f"www.thelancet.com   Vol 406   July 19, 2025\n\nDownloaded from the publisher site for personal use\n\n# {TITLE}\n"
        self.assertEqual(loose_match.title_guesses(head), [TITLE])

    def test_a_long_proposal_title_is_cut_for_the_ledger(self):
        self.assertEqual(len(loose_match.proposal_summary(_work(title="x" * 500))["title"]), 200)

    def test_nothing_found_gives_a_reason_and_no_proposal(self):
        work, proposal, why = loose_match.identify("---\n---\n\nshort", "m@x", lambda d, m: None, lambda t, m: None)
        self.assertEqual((work, proposal), (None, None))
        self.assertTrue(why)


class TestAuditAdoptsLoosePapers(unittest.TestCase):
    @patch("tools.audit_metadata.resolve_work_by_title", return_value=None)
    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_an_identified_root_paper_is_adopted_filed_and_given_a_sidecar(self, mock_doi, _title):
        mock_doi.side_effect = lambda doi, mailto: _work()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _loose_paper(tmp, None)
            result = audit(tmp, str(tmp), "m@x")
            self.assertEqual((result["loose_matched"], result["loose_for_review"], result["loose_papers"]), (1, 0, 0))
            manifest = load_manifest(manifest_path(tmp))
            self.assertEqual(manifest["10.1234/abc"]["status"], "downloaded")
            self.assertEqual(manifest["10.1234/abc"]["matched_by"], "loose_audit")
            self.assertTrue((tmp / "sociology" / "dropped.pdf").exists())            # filed under its topic
            self.assertFalse((tmp / "dropped.pdf").exists())
            side = json.loads((tmp / "sociology" / "dropped.meta.json").read_text(encoding="utf-8"))
            self.assertEqual((side["doi"], side["source_tier"]), ("10.1234/abc", "loose_match"))

    @patch("tools.audit_metadata.resolve_work_by_title", return_value=None)
    @patch("tools.audit_metadata.resolve_work_by_doi", return_value=None)
    def test_an_unidentifiable_paper_is_queued_for_review_and_stays_put(self, _doi, _title):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _loose_paper(tmp, "economics", text="---\n---\n\nA scan with no printed identifier at all.")
            result = audit(tmp, str(tmp), "m@x")
            self.assertEqual((result["loose_matched"], result["loose_for_review"]), (0, 1))
            self.assertTrue((tmp / "economics" / "dropped.pdf").exists())
            self.assertIn("economics/dropped.pdf", loose_match.open_items(tmp))
            report = (tmp / "loose_papers.md").read_text(encoding="utf-8")
            self.assertIn("needs your review (1)", report)
            self.assertIn("economics/dropped.pdf", report)

    @patch("tools.audit_metadata.resolve_work_by_title", return_value=None)
    @patch("tools.audit_metadata.resolve_work_by_doi")
    def test_a_duplicate_of_a_paper_already_in_the_corpus_goes_to_review_not_over_it(self, mock_doi, _title):
        mock_doi.side_effect = lambda doi, mailto: _work()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _loose_paper(tmp, "sociology", stem="original")
            audit(tmp, str(tmp), "m@x")                       # first copy adopted
            _loose_paper(tmp, "economics", stem="copy")
            result = audit(tmp, str(tmp), "m@x")
            self.assertEqual((result["loose_matched"], result["loose_for_review"]), (0, 1))
            self.assertIn("duplicate", loose_match.open_items(tmp)["economics/copy.pdf"]["reason"])
            self.assertEqual(load_manifest(manifest_path(tmp))["10.1234/abc"]["matched_md_path"].count("original"), 1)

    @patch("tools.audit_metadata.resolve_work_by_title", return_value=None)
    @patch("tools.audit_metadata.resolve_work_by_doi", return_value=None)
    def test_skip_flag_and_a_missing_contact_email_make_no_lookups(self, mock_doi, _title):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _loose_paper(tmp, "economics")
            audit(tmp, str(tmp), "m@x", match_loose=False)
            audit(tmp, str(tmp), "")
            mock_doi.assert_not_called()
            self.assertEqual(loose_match.open_items(tmp), {})


class TestOwnerDecisions(unittest.TestCase):
    @patch("discovery.discover_journal_articles.loose_match.resolve_work_by_openalex_id")
    @patch("discovery.discover_journal_articles.loose_match.resolve_work_by_doi")
    def test_accept_identify_and_leave(self, mock_doi, mock_oa):
        mock_oa.return_value = _work()
        mock_doi.side_effect = lambda doi, mailto: _work(title="Another Paper Entirely About Savings", doi=doi)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for stem in ("a", "b", "c"):
                _loose_paper(tmp, "economics", stem=stem)
            loose_match.register(tmp, "economics/a.pdf", _work(), "unconfirmed")
            loose_match.register(tmp, "economics/b.pdf", None, "nothing found")
            loose_match.register(tmp, "economics/c.pdf", None, "nothing found")
            out = loose_match.apply_decisions(tmp, {"economics/a.pdf": "accept", "economics/b.pdf": "identify:10.9999/zzz",
                                                    "economics/c.pdf": "leave"}, "m@x")
            self.assertTrue(out["economics/a.pdf"].startswith("adopted as 10.1234/abc"))
            self.assertTrue(out["economics/b.pdf"].startswith("adopted as 10.9999/zzz"))
            self.assertEqual(out["economics/c.pdf"], "left")
            self.assertEqual(loose_match.open_items(tmp), {})
            self.assertEqual(sorted(load_manifest(manifest_path(tmp))), ["10.1234/abc", "10.9999/zzz"])

    def test_accept_with_no_proposal_and_unknown_choices_change_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _loose_paper(tmp, "economics")
            loose_match.register(tmp, "economics/dropped.pdf", None, "nothing found")
            self.assertTrue(loose_match.apply_decisions(tmp, {"economics/dropped.pdf": "accept"}, "m@x")[
                "economics/dropped.pdf"].startswith("refused"))
            with self.assertRaises(ValueError):
                loose_match.apply_decisions(tmp, {"economics/dropped.pdf": "delete"}, "m@x")
            self.assertEqual(load_manifest(manifest_path(tmp)), {})

    @patch("tools.audit_metadata.resolve_work_by_title", return_value=None)
    @patch("tools.audit_metadata.resolve_work_by_doi", return_value=None)
    def test_a_left_paper_is_not_listed_or_queued_again(self, _doi, _title):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _loose_paper(tmp, "economics", text="---\n---\n\nNo identifier anywhere in this scan.")
            audit(tmp, str(tmp), "m@x")
            loose_match.apply_decisions(tmp, {"economics/dropped.pdf": "leave"}, "m@x")
            result = audit(tmp, str(tmp), "m@x")
            self.assertEqual(result["loose_for_review"], 0)
            self.assertNotIn("dropped.pdf", (tmp / "loose_papers.md").read_text(encoding="utf-8"))
