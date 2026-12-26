import tempfile
import unittest
from unittest.mock import MagicMock, patch

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.identity import (
    TitleDeduper,
    check_identity,
    ensure_entry_id,
    find_by_identifiers,
    identifiers_of,
    identity_decision,
    key_for,
    new_entry_id,
    record_relevant,
    suspected_duplicates,
    transition,
)
from discovery.discover_journal_articles.manifest import find_existing, is_known, record_outcome
from discovery.discover_journal_articles.reference_gate import GateDecision
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist

_DECIDE = "discovery.discover_journal_articles.identity.decide"


def _candidate(**kw):
    return Candidate(**{"title": "Flood Recovery in Rural Areas", "authors": ["A Smith"], "year": 2020, **kw})


class TestIdentifiers(unittest.TestCase):
    def test_entry_id_shape(self):
        self.assertRegex(new_entry_id(), r"^e_[0-9a-f]{12}$")

    def test_identifiers_are_normalised(self):
        c = _candidate(doi="10.1/ABC", openalex_id="W1", issuer="WB", issuer_doc_id="PAD1",
                       urls=["http://www.example.org/r.pdf?utm_source=x"])
        self.assertEqual(identifiers_of(c), ["10.1/abc", "W1", "wb:pad1", "https://example.org/r.pdf"])

    def test_identifiers_of_a_work(self):
        work = Work(openalex_id="W1", doi="10.1/A", title="T", authors=[], year=2020, abstract=None)
        self.assertEqual(identifiers_of(work), ["10.1/a", "W1"])

    def test_key_for_prefers_doi_then_openalex_then_issuer_then_url(self):
        full = dict(doi="10.1/ABC", openalex_id="W1", issuer="WB", issuer_doc_id="PAD1", urls=["http://www.e.org/a/"])
        self.assertEqual(key_for(_candidate(**full)), "10.1/ABC")
        full["doi"] = None
        self.assertEqual(key_for(_candidate(**full)), "W1")
        full["openalex_id"] = None
        self.assertEqual(key_for(_candidate(**full)), "wb:pad1")
        full["issuer_doc_id"] = None
        self.assertEqual(key_for(_candidate(**full)), "https://e.org/a")

    def test_key_for_without_any_identifier_is_a_stable_title_key(self):
        key = key_for(_candidate(title="Savings Groups: A Study", year=2020, authors=["Jane Doe"]))
        self.assertRegex(key, r"^title:[0-9a-f]{40}$")
        again = _candidate(title="savings groups - a study", year=2020, authors=["Doe, Jane", "Al Roe"])
        self.assertEqual(key_for(again), key)
        self.assertNotEqual(key_for(_candidate(title="Savings Groups: A Study", year=2021, authors=["Jane Doe"])), key)

    def test_titles_in_other_scripts_get_different_keys(self):
        self.assertNotEqual(key_for(_candidate(title="\u8caf\u84c4")), key_for(_candidate(title="\u9280\u884c")))

    def test_a_title_with_no_letters_or_digits_still_gets_a_key(self):
        key = key_for(_candidate(title="????"))
        self.assertRegex(key, r"^title:[0-9a-f]{40}$")
        self.assertEqual(key_for(_candidate(title="  ???? ")), key)
        self.assertNotEqual(key_for(_candidate(title="??? ???")), key)

    def test_titles_differing_only_in_vowel_marks_get_different_keys(self):
        self.assertNotEqual(key_for(_candidate(title="\u0915\u093f\u0924\u093e\u092c")),
                            key_for(_candidate(title="\u0915\u093e\u0924\u093f\u092c")))

    def test_key_for_without_a_title_either_raises(self):
        with self.assertRaises(ValueError):
            key_for(_candidate(title=""))

    def test_an_unparseable_url_is_not_an_identifier(self):
        candidate = _candidate(title="T", urls=["http://[oops"])
        self.assertTrue(key_for(candidate).startswith("title:"))
        self.assertEqual(identifiers_of(candidate), [key_for(candidate)])


class TestSharedUrls(unittest.TestCase):
    PAGE = "https://issuer.org/publications"

    def test_different_dois_sharing_a_url_stay_apart(self):
        manifest = {}
        record_relevant(manifest, _candidate(doi="10.1/a", urls=[self.PAGE]), 0.7, "title")
        record_relevant(manifest, _candidate(doi="10.1/b", urls=[self.PAGE]), 0.7, "title")
        self.assertEqual(list(manifest), ["10.1/a", "10.1/b"])

    def test_different_document_numbers_sharing_a_url_stay_apart(self):
        manifest = {}
        for doc in ("1", "2"):
            record_relevant(manifest, _candidate(issuer="WB", issuer_doc_id=doc, urls=[self.PAGE]), 0.7, "title")
        self.assertEqual(list(manifest), ["wb:1", "wb:2"])

    def test_url_keyed_entry_with_another_doi_is_not_matched(self):
        manifest = {self.PAGE: {"status": "fetched", "identifiers": ["10.1/a"]}}
        self.assertIsNone(find_by_identifiers(manifest, _candidate(doi="10.1/b", urls=[self.PAGE])))
        self.assertEqual(find_by_identifiers(manifest, _candidate(urls=[self.PAGE])), self.PAGE)

    def test_identifier_matches_beat_url_matches_in_any_order(self):
        for strong, candidate in (
            ({"identifiers": ["10.1/a"]}, _candidate(doi="10.1/A", urls=[self.PAGE])),
            ({"identifiers": ["W1"]}, _candidate(openalex_id="W1", urls=[self.PAGE])),
            ({"issuer": "WB", "issuer_doc_id": "1"}, _candidate(issuer="wb", issuer_doc_id="1", urls=[self.PAGE])),
        ):
            manifest = {self.PAGE: {"status": "fetched"}, "other": {"status": "fetched", **strong}}
            self.assertEqual(find_by_identifiers(manifest, candidate), "other", strong)

    def test_oa_url_and_doi_org_urls_are_identifiers(self):
        c = _candidate(oa_url="http://www.e.org/a.pdf", urls=["https://dx.doi.org/10.1/ABC"])
        self.assertEqual(identifiers_of(c), ["10.1/abc", "https://e.org/a.pdf"])
        manifest = {"10.1/abc": {"status": "fetched"}}
        for url in ("https://doi.org/10.1/Abc", "http://dx.doi.org/10.1/abc"):
            self.assertEqual(find_by_identifiers(manifest, _candidate(urls=[url])), "10.1/abc", url)


class TestRecordRelevant(unittest.TestCase):
    def test_new_entry_holds_candidate_and_worklist_fields(self):
        manifest = {}
        c = _candidate(doi="10.1/abc", issuer="WB", issuer_doc_id="PAD1", kind="report")
        key = record_relevant(manifest, c, 0.7, "abstract", reference_check_note="no year")
        entry = manifest[key]
        self.assertEqual(entry["status"], "relevant")
        self.assertRegex(entry["entry_id"], r"^e_")
        self.assertEqual(entry["identifiers"], identifiers_of(c))
        self.assertEqual(Candidate.from_dict(entry["candidate"]), c)
        self.assertEqual(
            {k: entry[k] for k in ("title", "authors", "year", "doi_url", "kind", "issuer", "issuer_doc_id",
                                   "relevance_score", "scored_from", "reference_check_note")},
            {"title": c.title, "authors": c.authors, "year": 2020, "doi_url": "https://doi.org/10.1/abc",
             "kind": "report", "issuer": "WB", "issuer_doc_id": "PAD1", "relevance_score": 0.7,
             "scored_from": "abstract", "reference_check_note": "no year"})

    def test_url_only_candidate_links_to_its_url(self):
        manifest = {}
        key = record_relevant(manifest, _candidate(urls=["http://www.e.org/a"]), None, "none")
        self.assertEqual(manifest[key]["doi_url"], "https://e.org/a")

    def test_same_doi_different_case_is_one_entry(self):
        manifest = {}
        first = record_relevant(manifest, _candidate(doi="10.1/ABC"), 0.7, "abstract")
        second = record_relevant(manifest, _candidate(doi="10.1/abc", openalex_id="W9"), 0.9, "abstract")
        self.assertEqual((first, second), ("10.1/ABC", "10.1/ABC"))
        self.assertEqual(list(manifest), ["10.1/ABC"])
        self.assertIn("W9", manifest[first]["identifiers"])

    def test_same_report_two_url_spellings_is_one_entry(self):
        manifest = {}
        record_relevant(manifest, _candidate(urls=["https://example.org/r.pdf"]), 0.7, "title")
        record_relevant(manifest, _candidate(urls=["http://www.example.org/r.pdf?utm_medium=a#p2"]), 0.7, "title")
        self.assertEqual(len(manifest), 1)

    def test_issuer_doc_id_match_survives_url_change(self):
        manifest = {}
        record_relevant(manifest, _candidate(issuer="WB", issuer_doc_id="PAD1", urls=["https://a.org/x"]), 0.7, "title")
        moved = _candidate(issuer="wb", issuer_doc_id="pad1", urls=["https://b.org/y"])
        key = record_relevant(manifest, moved, 0.7, "title")
        self.assertEqual(list(manifest), [key])
        self.assertEqual(find_by_identifiers(manifest, _candidate(urls=["https://b.org/y"])), key)

    def test_fetched_and_downloaded_status_is_never_downgraded(self):
        for status in ("fetched", "downloaded"):
            manifest = {"10.1/abc": {"status": status, "folder": "f"}}
            record_relevant(manifest, _candidate(doi="10.1/ABC", openalex_id="W1"), 0.9, "abstract")
            entry = manifest["10.1/abc"]
            self.assertEqual((entry["status"], entry["folder"]), (status, "f"))
            self.assertIn("W1", entry["identifiers"])


class TestOldEntries(unittest.TestCase):
    def test_old_entry_without_identifiers_is_matched_by_key_and_aliases(self):
        manifest = {"10.1/ABC": {"status": "fetched", "aliases": ["http://www.e.org/a/"]},
                    "https://e.org/b": {"status": "needs_manual"},
                    "10.1/u": {"status": "needs_manual", "url": "https://e.org/c"}}
        self.assertEqual(find_by_identifiers(manifest, _candidate(doi="10.1/abc")), "10.1/ABC")
        self.assertEqual(find_by_identifiers(manifest, _candidate(urls=["https://e.org/a"])), "10.1/ABC")
        self.assertEqual(find_by_identifiers(manifest, _candidate(urls=["http://e.org/b?ref=1"])), "https://e.org/b")
        self.assertEqual(find_by_identifiers(manifest, _candidate(urls=["https://www.e.org/c"])), "10.1/u")
        self.assertIsNone(find_by_identifiers(manifest, _candidate(doi="10.1/other")))

    def test_ensure_entry_id_does_not_change_key(self):
        manifest = {"10.1/ABC": {"status": "fetched"}}
        entry_id = ensure_entry_id(manifest, "10.1/ABC")
        self.assertEqual(list(manifest), ["10.1/ABC"])
        self.assertEqual(manifest["10.1/ABC"]["entry_id"], entry_id)
        self.assertEqual(ensure_entry_id(manifest, "10.1/ABC"), entry_id)


class TestTransition(unittest.TestCase):
    def test_carries_identity_fields_and_metadata_wins(self):
        manifest = {}
        key = record_relevant(manifest, _candidate(doi="10.1/abc", openalex_id="W1"), 0.7, "abstract")
        manifest[key].update({"folder_kind": "project", "projects": ["p"], "cites_seed": "10.1/seed", "aliases": ["https://e.org/a"]})
        old = dict(manifest[key])
        transition(manifest, key, "fetched", folder="f", metadata={"relevance_score": 0.9})
        entry = manifest[key]
        self.assertEqual((entry["status"], entry["folder"], entry["relevance_score"]), ("fetched", "f", 0.9))
        for field in ("entry_id", "identifiers", "aliases", "candidate", "scored_from", "projects", "cites_seed",
                      "folder_kind"):
            self.assertEqual(entry[field], old[field], field)
        self.assertNotIn("title", entry)

    def test_new_key_gets_an_entry_id(self):
        manifest = {}
        transition(manifest, "10.1/abc", "needs_manual")
        self.assertIn("entry_id", manifest["10.1/abc"])

    def test_an_old_entry_url_stays_matchable(self):
        manifest = {"10.1/u": {"status": "needs_manual", "url": "https://e.org/c"}}
        transition(manifest, "10.1/u", "fetched")
        self.assertEqual(find_existing(manifest, "https://e.org/c"), "10.1/u")


class TestReaders(unittest.TestCase):
    def test_relevant_entry_is_known_and_left_off_the_worklist(self):
        manifest = {}
        record_relevant(manifest, _candidate(doi="10.1/abc"), 0.7, "abstract")
        self.assertTrue(is_known(manifest, _candidate(doi="10.1/ABC")))
        with tempfile.TemporaryDirectory() as tmp:
            text = write_needs_manual_worklist(manifest, tmp).read_text(encoding="utf-8")
        self.assertNotIn("Flood Recovery", text)


class TestSuspectedDuplicates(unittest.TestCase):
    def test_suspected_duplicate_is_flagged_not_merged(self):
        manifest = {}
        base = dict(issuer="WB", year=2020)
        a = record_relevant(manifest, _candidate(title="Flood Recovery in Rural Areas", issuer_doc_id="1", **base), 0.7, "title")
        b = record_relevant(manifest, _candidate(title="Flood recovery in rural area", issuer_doc_id="2", **base), 0.7, "title")
        record_relevant(manifest, _candidate(title="Road Safety", issuer_doc_id="3", **base), 0.7, "title")
        record_relevant(manifest, _candidate(title="Flood Recovery in Rural Areas", issuer_doc_id="4", issuer="ADB"), 0.7, "title")
        self.assertEqual(suspected_duplicates(manifest), [(a, b)])
        self.assertEqual(len(manifest), 4)

    def test_shared_identifier_or_other_year_is_not_flagged(self):
        shared = {"issuer": "WB", "year": 2020, "title": "Same"}
        manifest = {"k1": {**shared, "identifiers": ["x"]}, "k2": {**shared, "identifiers": ["x"]},
                    "k3": {**shared, "year": 2021}}
        self.assertEqual(suspected_duplicates(manifest), [])


    def test_full_ratio_is_skipped_when_the_quick_bounds_fail(self):
        manifest = {str(n): {"issuer": "WB", "year": 2020, "title": t}
                    for n, t in enumerate(("aaaaaaaaaaaa", "zzzzzzzzzzzz", "qq"))}
        with patch("difflib.SequenceMatcher.ratio") as ratio:
            self.assertEqual(suspected_duplicates(manifest), [])
        ratio.assert_not_called()


class TestCheckIdentity(unittest.TestCase):
    def test_check_identity_unchecked_without_flag_and_for_no_doi(self):
        with patch(_DECIDE) as decide:
            self.assertEqual(check_identity(_candidate(doi="10.1/a"), MagicMock(), False), "unchecked")
            self.assertEqual(identity_decision(_candidate(), MagicMock(), True), ("unchecked", None))
        decide.assert_not_called()

    def test_check_identity_held_when_gate_refuses(self):
        refused = GateDecision(False, "reference_defect", "NOT_FOUND", "r", "")
        with patch(_DECIDE, return_value=refused):
            self.assertEqual(check_identity(_candidate(doi="10.1/a"), MagicMock(), True), "held")
            self.assertEqual(identity_decision(_candidate(doi="10.1/a"), MagicMock(), True), ("held", refused))

    def test_confirmed_keeps_the_decision_for_its_caveat(self):
        ok = GateDecision(True, "checked", "REVIEW", "r", "", "no year")
        with patch(_DECIDE, return_value=ok):
            self.assertEqual(identity_decision(_candidate(doi="10.1/a"), MagicMock(), True), ("confirmed", ok))


class TestTitleDeduper(unittest.TestCase):
    def test_exact_normalised_title_only_and_empty_never(self):
        deduper = TitleDeduper()
        first = _candidate(title="A Study: One")
        deduper.add(first)
        deduper.add(_candidate(title="!!!"))
        self.assertIs(deduper.duplicate_of(_candidate(title="a study one")), first)
        self.assertIsNone(deduper.duplicate_of(_candidate(title="a study two")))
        self.assertIsNone(deduper.duplicate_of(_candidate(title="???")))


class TestSharedPageTitles(unittest.TestCase):
    """A URL is weak evidence: documents with no DOI or number can share a landing or search page."""
    PAGE = "https://repo.org/search"

    def _record(self, manifest, title, **kw):
        return record_relevant(manifest, _candidate(title=title, urls=[self.PAGE], **kw), 0.7, "title")

    def test_different_titles_are_two_entries_on_every_run(self):
        manifest = {}
        keys = [self._record(manifest, t) for t in ("Water report", "Roads evaluation", "Schools audit")]
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(len(manifest), 3)
        self.assertEqual([self._record(manifest, t) for t in ("Schools audit", "Roads evaluation", "Water report")],
                         keys[::-1])
        for key, title in zip(keys, ("Water report", "Roads evaluation", "Schools audit")):
            self.assertEqual(manifest[key]["title"], title)

    def test_near_identical_titles_agree_unless_a_number_differs(self):
        base = "Evaluation of the rural water supply programme in Kenya, Part 1"
        for other, same in ((base.upper().replace(",", ":"), True), (base.replace("programme", "program"), True),
                            (base.replace("Part 1", "Part 2"), False)):
            manifest = {}
            self._record(manifest, base)
            self._record(manifest, other)
            self.assertEqual(len(manifest) == 1, same, other)
        manifest = {}
        self._record(manifest, "Evaluation of the rural water supply programme, Phase I")
        self._record(manifest, "Evaluation of the rural water supply programme, Phase II")
        self.assertEqual(len(manifest), 2)

    def test_titles_in_other_scripts_are_compared(self):
        manifest = {}
        for title in ("2019\u5e74\u6c34\u5229\u62a5\u544a", "2019\u5e74\u9053\u8def\u8bc4\u4f30",
                      "2019\u5e74\u6c34\u5229\u62a5\u544a\u3002"):
            self._record(manifest, title)
        self.assertEqual(len(manifest), 2)

    def test_an_empty_title_on_either_side_lets_the_url_stand(self):
        for stored, new in (("", "Water report"), ("Water report", "")):
            manifest = {self.PAGE: {"status": "fetched", "title": stored}}
            self.assertEqual(find_by_identifiers(manifest, _candidate(title=new, urls=[self.PAGE])), self.PAGE)

    def test_an_agreeing_title_beats_an_untitled_entry(self):
        manifest = {self.PAGE: {"status": "fetched"},
                    "other": {"status": "fetched", "title": "Water report", "url": self.PAGE}}
        self.assertEqual(find_by_identifiers(manifest, _candidate(title="Water report", urls=[self.PAGE])), "other")

    def test_the_known_filter_lets_a_second_document_through(self):
        manifest = {}
        self._record(manifest, "Water report")
        self.assertTrue(is_known(manifest, _candidate(title="Water Report", urls=[self.PAGE])))
        self.assertFalse(is_known(manifest, _candidate(title="Roads evaluation", urls=[self.PAGE])))

    def test_an_exact_key_is_found_before_the_page_it_shares(self):
        manifest = {}
        self._record(manifest, "Water report")
        second = self._record(manifest, "Roads evaluation")
        self.assertEqual(find_existing(manifest, second), second)


class TestNotAWebAddress(unittest.TestCase):
    def test_it_is_no_identifier_and_the_title_is_the_key(self):
        for bad in ("N/A", "https:N/A", "http://", "-", "ftp://e.org/a", "www.e.org/a", "https:///a"):
            c = _candidate(title="T", urls=[bad])
            self.assertTrue(key_for(c).startswith("title:"), bad)
            self.assertEqual(identifiers_of(c), [key_for(c)], bad)

    def test_the_next_real_url_is_used(self):
        c = _candidate(urls=["N/A", "http://www.e.org/a"])
        self.assertEqual((key_for(c), identifiers_of(c)), ("https://e.org/a", ["https://e.org/a"]))

    def test_a_lone_oa_url_is_the_key_as_it_is_the_identifier(self):
        c = _candidate(oa_url="https://e.org/a.pdf")
        self.assertEqual([key_for(c)], identifiers_of(c))

    def test_two_rows_without_an_address_stay_two_entries(self):
        manifest = {}
        for title in ("Water report", "Roads evaluation"):
            record_relevant(manifest, _candidate(title=title, urls=["N/A"]), 0.7, "title")
        self.assertEqual(len(manifest), 2)


class TestTitleDeduperRules(unittest.TestCase):
    def _duplicate(self, first, second):
        deduper = TitleDeduper()
        deduper.add(first)
        return deduper.duplicate_of(second) is first

    def test_titles_in_other_scripts_do_not_collide_on_a_shared_year(self):
        for a, b in (("2019\u5e74\u6c34\u5229\u62a5\u544a", "2019\u5e74\u9053\u8def\u8bc4\u4f30"),
                     ("\u041e\u0442\u0447\u0435\u0442 \u043e \u0432\u043e\u0434\u0435 2019",
                      "\u041e\u0442\u0447\u0435\u0442 \u043e \u0434\u043e\u0440\u043e\u0433\u0430\u0445 2019")):
            self.assertFalse(self._duplicate(_candidate(title=a), _candidate(title=b)))

    def test_a_working_paper_and_its_journal_version_are_one(self):
        self.assertTrue(self._duplicate(_candidate(doi="10.2139/ssrn.1"), _candidate(doi="10.1016/j.x.2")))

    def test_a_generic_title_does_not_join_different_documents(self):
        for title in ("Introduction", "Annual Report 2019", "Project Completion Report", "Editorial"):
            self.assertFalse(self._duplicate(_candidate(title=title, doi="10.1/a"), _candidate(title=title, doi="10.1/b")))
            self.assertFalse(self._duplicate(_candidate(title=title, issuer="WB", issuer_doc_id="1"),
                                             _candidate(title=title, issuer="WB", issuer_doc_id="2")))
            self.assertTrue(self._duplicate(_candidate(title=title, doi="10.1/a"), _candidate(title=title, doi="10.1/A")))


if __name__ == "__main__":
    unittest.main()
