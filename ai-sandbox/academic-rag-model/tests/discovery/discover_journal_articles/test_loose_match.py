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


_CROSSREF_PATCH = patch("tools.audit_metadata.resolve_work_by_title_crossref", return_value=None)


def setUpModule():
    _CROSSREF_PATCH.start()  # the audit's second registry must never reach the network in these tests


def tearDownModule():
    _CROSSREF_PATCH.stop()


def _deep(*args, **kwargs):
    """identify with title searches on (they are off by default; see TestTitleSearchIsOptIn)."""
    return loose_match.identify(*args, search_titles=True, **kwargs)


class TestTitleSearchIsOptIn(unittest.TestCase):
    NO_DOI = TEXT.replace("DOI: 10.1234/abc.", "")

    def test_by_default_no_title_is_searched_and_the_reason_says_so(self):
        calls = []
        work, proposal, why = loose_match.identify(
            self.NO_DOI, "m@x", lambda d, m: None, lambda t, m: calls.append(t) or _work())
        self.assertEqual(calls, [])
        self.assertIsNone(work)
        self.assertIsNone(proposal)
        self.assertIn("--deep-match", why)

    def test_a_printed_doi_is_still_looked_up_by_default(self):
        work, _, _ = loose_match.identify(TEXT, "m@x", lambda d, m: _work(), lambda t, m: None)
        self.assertIsNotNone(work)

    def test_an_expired_paper_budget_stops_the_title_searches(self):
        calls = []
        work, _, why = loose_match.identify(
            self.NO_DOI, "m@x", lambda d, m: None, lambda t, m: calls.append(t), search_titles=True, budget_seconds=0)
        self.assertEqual(calls, [])
        self.assertIsNone(work)
        self.assertIn("out of time", why)

    def test_an_expired_run_deadline_stops_the_title_searches(self):
        import time
        calls = []
        work, _, why = loose_match.identify(
            self.NO_DOI, "m@x", lambda d, m: None, lambda t, m: calls.append(t), search_titles=True,
            budget_seconds=None, deadline=time.monotonic() - 1)
        self.assertEqual(calls, [])
        self.assertIn("out of time", why)

    def test_a_search_inside_the_budget_still_matches(self):
        work, _, _ = loose_match.identify(
            self.NO_DOI, "m@x", lambda d, m: None, lambda t, m: _work(), search_titles=True, budget_seconds=60)
        self.assertIsNotNone(work)



class TestIdentify(unittest.TestCase):
    def test_a_printed_doi_that_the_registry_confirms_is_a_match(self):
        work, proposal, why = _deep(TEXT, "m@x", lambda d, m: _work(), lambda t, m: None)
        self.assertIsNotNone(work)
        self.assertIsNone(proposal)
        self.assertIn("10.1234/abc", why)

    def test_a_doi_whose_record_does_not_match_the_text_is_only_a_proposal(self):
        other = _work(title="Rainfall shocks and conflict in the Horn of Africa", authors=("Zed Other",))
        work, proposal, why = _deep(TEXT, "m@x", lambda d, m: other, lambda t, m: None)
        self.assertIsNone(work)
        self.assertEqual(proposal.title, other.title)

    def test_title_search_confirms_when_no_doi_is_printed(self):
        text = TEXT.replace("DOI: 10.1234/abc.", "")
        work, _, why = _deep(text, "m@x", lambda d, m: None, lambda t, m: _work())
        self.assertIsNotNone(work)
        self.assertIn("title search", why)

    def test_a_matching_title_with_no_author_in_the_text_is_not_confirmed(self):
        work, proposal, _ = _deep(TEXT, "m@x", lambda d, m: _work(authors=("Zed Other",)), lambda t, m: None)
        self.assertIsNone(work)
        self.assertIsNotNone(proposal)

    def test_a_ligature_in_the_converted_text_does_not_block_a_match(self):
        title = "Conditional cash transfers, civil conflict and insurgent influence: Experimental evidence"
        text = "---\n---\n\n# Conditional cash transfers, civil con\ufb02ict and insurgent in\ufb02uence: Experimental evidence\n\nBenjamin Crost, J. Felter."
        work, _, _ = _deep(text, "m@x", lambda d, m: None, lambda t, m: _work(title=title, authors=("Benjamin Crost",)))
        self.assertIsNotNone(work)

    def test_an_unrelated_title_search_hit_is_not_even_proposed(self):
        junk = _work(title="Multimaterial fabrication of microrobots at the limit of manufacturing twins", authors=("Q",))
        work, proposal, why = _deep("---\n---\n\nA scanned page with no printed identifier at all.",
                                                   "m@x", lambda d, m: None, lambda t, m: junk)
        self.assertEqual((work, proposal), (None, None))
        self.assertIn("nothing that resembles", why)

    def test_a_running_header_is_skipped_and_a_later_title_line_is_tried(self):
        text = f"---\n---\n\n<!-- page 1 -->\n\n\ufffd . Journal of Health Economics 18 1999 341\ufffd364\n\n# {TITLE}\n\nAda Smith."
        asked = []
        def by_title(t, m):
            asked.append(t)
            return _work() if t == TITLE else None
        work, _, _ = _deep(text, "m@x", lambda d, m: None, by_title)
        self.assertIsNotNone(work)
        self.assertEqual(asked, [TITLE])

    def test_url_and_volume_lines_are_not_title_candidates(self):
        head = f"www.thelancet.com   Vol 406   July 19, 2025\n\nDownloaded from the publisher site for personal use\n\n# {TITLE}\n"
        self.assertEqual(loose_match.title_guesses(head), [TITLE])

    def test_a_long_proposal_title_is_cut_for_the_ledger(self):
        self.assertEqual(len(loose_match.proposal_summary(_work(title="x" * 500))["title"]), 200)

    def test_a_second_registry_confirms_a_paper_openalex_does_not_have(self):
        crossref = _work(doi="10.1038/d41586-000-00000-0")
        work, proposal, why = _deep(
            TEXT.replace("DOI: 10.1234/abc.", ""), "m@x", lambda d, m: None, lambda t, m: None,
            resolve_title_registry=lambda t, m: crossref)
        self.assertEqual(work.doi, "10.1038/d41586-000-00000-0")
        self.assertIsNone(proposal)
        self.assertIn("Crossref", why)

    def test_the_second_registry_is_only_a_proposal_when_the_text_does_not_confirm_it(self):
        other = _work(title="Mobile money and household savings in rural Uganda", authors=("Zed Other",))
        work, proposal, why = _deep(
            TEXT.replace("DOI: 10.1234/abc.", ""), "m@x", lambda d, m: None, lambda t, m: None,
            resolve_title_registry=lambda t, m: other)
        self.assertIsNone(work)
        self.assertEqual(proposal.title, other.title)

    def test_no_second_registry_by_default(self):
        work, proposal, why = _deep(TEXT.replace("DOI: 10.1234/abc.", ""), "m@x",
                                                   lambda d, m: None, lambda t, m: None)
        self.assertIsNone(work)

    def test_crossref_record_becomes_a_work_without_sending_a_contact_address(self):
        from discovery.discover_journal_articles import discovery

        class Resp:
            def json(self):
                return {"message": {"items": [{"DOI": "10.1038/D41586-025-04053-W", "title": ["AI is transforming the economy"],
                                              "author": [{"given": "Daniel", "family": "Björkegren"}],
                                              "issued": {"date-parts": [[2025, 12, 16]]}}]}}

        with patch.object(discovery, "fetch_with_retries", return_value=Resp()) as fetch:
            work = discovery.resolve_work_by_title_crossref("AI is transforming the economy", "me@example.org")
        self.assertEqual((work.doi, work.year, work.authors), ("10.1038/d41586-025-04053-w", 2025, ["Daniel Björkegren"]))
        self.assertNotIn("me@example.org", str(fetch.call_args))

    def test_crossref_hit_without_a_doi_is_none(self):
        from discovery.discover_journal_articles import discovery

        class Resp:
            def json(self):
                return {"message": {"items": [{"title": ["x"]}]}}

        with patch.object(discovery, "fetch_with_retries", return_value=Resp()):
            self.assertIsNone(discovery.resolve_work_by_title_crossref("x"))

    def test_nothing_found_gives_a_reason_and_no_proposal(self):
        work, proposal, why = _deep("---\n---\n\nshort", "m@x", lambda d, m: None, lambda t, m: None)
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


class TestOwnerNamedSource(unittest.TestCase):
    def _decide(self, tmp, choice, stem="memo"):
        _loose_paper(tmp, "crisis_transfer_review", stem=stem, text="---\n---\n\n# Project Completion Review: Hunger Safety Net Programme\n\nAugust 2019")
        return loose_match.apply_decisions(tmp, {f"crisis_transfer_review/{stem}.pdf": choice}, "m@x")

    def test_review_rows_lists_open_items_for_a_folder_with_guesses_and_no_unresolved_proposal(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _loose_paper(tmp, "abca", stem="a", text="---\n---\n\nSome Working Paper Title On Costs\n\nBy A Writer")
            _loose_paper(tmp, "other", stem="b")
            loose_match.register(tmp, "abca/a.pdf", None, "no DOI printed")
            loose_match.register(tmp, "other/b.pdf", None, "no DOI printed")
            rows = loose_match.review_rows(tmp, folder="abca")
            self.assertEqual([r["path"] for r in rows], ["abca/a.pdf"])
            self.assertEqual((rows[0]["id"], rows[0]["choice"], rows[0]["proposal"]), ("i01", None, None))
            self.assertIn("Some Working Paper Title On Costs", rows[0]["guesses"])
            self.assertEqual(len(loose_match.review_rows(tmp)), 2)

    def test_a_link_alone_is_enough_the_issuer_may_be_left_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = self._decide(tmp, "source:report||https://example.org/x/report")
            key = "https://example.org/x/report"
            self.assertEqual(out["crisis_transfer_review/memo.pdf"], f"adopted as {key}")
            entry = load_manifest(manifest_path(tmp))[key]
            self.assertNotIn("issuer", entry)
            self.assertEqual(entry["kind"], "report")

    def test_a_document_named_without_a_link_gets_a_reserved_host_key_and_a_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            out = self._decide(tmp, "source:evaluation|FCDO DevTracker|GB-1-204258 Project Completion Review|2019")
            key = "https://owner-named.invalid/fcdo-devtracker/gb-1-204258-project-completion-review"
            self.assertEqual(out["crisis_transfer_review/memo.pdf"], f"adopted as {key}")
            entry = load_manifest(manifest_path(tmp))[key]
            self.assertEqual((entry["status"], entry["kind"], entry["issuer"], entry["year"]),
                             ("downloaded", "evaluation", "FCDO DevTracker", 2019))
            self.assertEqual(entry["issuer_doc_id"], "GB-1-204258 Project Completion Review")
            side = json.loads((tmp / "crisis_transfer_review" / "memo.meta.json").read_text(encoding="utf-8"))
            self.assertEqual((side["kind"], side["issuer"], side["year"], side["doi"]), ("evaluation", "FCDO DevTracker", 2019, None))
            self.assertEqual(loose_match.open_items(tmp), {})

    def test_a_document_with_a_link_is_keyed_by_its_canonical_url(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self._decide(tmp, "source:report|ALNAP|https://www.alnap.org/x/report/?utm_source=a")
            self.assertIn("https://alnap.org/x/report", load_manifest(manifest_path(tmp)))

    def test_a_malformed_or_unknown_kind_choice_raises_before_anything_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _loose_paper(tmp, "crisis_transfer_review", stem="memo")
            for bad in ("source:report|ALNAP", "source:novel|ALNAP|doc", "source:report||doc", "source:report||", "source:report|ALNAP|doc|19x"):
                with self.assertRaises(ValueError):
                    loose_match.apply_decisions(tmp, {"crisis_transfer_review/memo.pdf": bad}, "m@x")
            self.assertFalse(manifest_path(tmp).exists())

    def test_a_document_already_in_the_corpus_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            first = self._decide(tmp, "source:report|ALNAP|Same Doc", stem="one")
            second = self._decide(tmp, "source:report|ALNAP|Same Doc", stem="two")
            self.assertTrue(first["crisis_transfer_review/one.pdf"].startswith("adopted"))
            self.assertTrue(second["crisis_transfer_review/two.pdf"].startswith("refused"))


class AdoptSharedUrlTest(unittest.TestCase):
    URL = "https://example.org/reports"
    FIRST = "Rural water supply programme evaluation"
    SECOND = "Urban sanitation finance review for cities"

    def _adopt(self, manifest, root, stem, title, doc):
        pdf = _loose_paper(root, None, stem, f"# {title}\n\nbody text")
        md = pdf.parent / "processed_outputs" / f"{stem}.md"
        spec = {"kind": "report", "issuer": "", "url": self.URL, "doc": doc, "year": 2020}
        return loose_match.adopt_source(manifest, root, pdf, md, spec)

    def test_a_different_document_at_the_same_url_gets_its_own_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {self.URL: {"status": "needs_manual", "title": self.FIRST, "url": self.URL}}
            key = self._adopt(manifest, Path(tmp), "second", self.SECOND, "b")
            self.assertNotEqual(key, self.URL)
            self.assertEqual(manifest[self.URL], {"status": "needs_manual", "title": self.FIRST, "url": self.URL})
            self.assertEqual(manifest[key]["title"], self.SECOND)

    def test_the_holder_whose_title_agrees_is_adopted(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {self.URL: {"status": "needs_manual", "title": self.FIRST, "url": self.URL},
                        "other": {"status": "needs_manual", "title": self.SECOND, "url": self.URL}}
            self.assertEqual(self._adopt(manifest, Path(tmp), "second", self.SECOND, "b"), "other")
            self.assertEqual(manifest[self.URL]["status"], "needs_manual")

    def test_a_single_agreeing_holder_is_adopted(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {self.URL: {"status": "needs_manual", "title": self.FIRST, "url": self.URL}}
            self.assertEqual(self._adopt(manifest, Path(tmp), "first", self.FIRST, "a"), self.URL)

    def test_without_a_title_guess_several_holders_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {self.URL: {"status": "needs_manual", "title": self.FIRST, "url": self.URL},
                        "other": {"status": "needs_manual", "title": self.SECOND, "url": self.URL}}
            key = self._adopt(manifest, Path(tmp), "scan", "x", "c")
            self.assertNotIn(key, (self.URL, "other"))
