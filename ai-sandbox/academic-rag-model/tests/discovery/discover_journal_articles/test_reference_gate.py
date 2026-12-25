"""The optional pre-fetch reference check: recorded registry answers only, no network."""
import urllib.error
import urllib.parse
from unittest.mock import patch

import pytest

from discovery.discover_journal_articles import reference_gate as gate
from discovery.discover_journal_articles.discovery import Work

RECORDS = {"10.1234/a": ("Mobile money and household savings in Kenya", ["Smith"], 2020),
           "10.1234/b": ("Rainfall shocks and conflict", ["Jones"], 2018),
           "10.1234/c": ("Cash transfers and school attendance in Malawi", ["Smith", "Jones", "Lee"], 2019)}


class RecordedRegistry:
    """Crossref answers for RECORDS; any other DOI is unregistered."""

    def get(self, url):
        if "/doiRA/" in url:
            doi = urllib.parse.unquote(url.split("/doiRA/")[1])
            return {"data": [{"RA": "Crossref"} if doi in RECORDS else {"status": "DOI does not exist"}]}
        if "api.crossref.org/works/" in url and "?" not in url:
            doi = urllib.parse.unquote(url.split("/works/")[1])
            if doi not in RECORDS:
                return {"status": 404, "data": {}}
            title, families, year = RECORDS[doi]
            return {"status": 200, "data": {"message": {
                "DOI": doi, "title": [title], "author": [{"family": family} for family in families],
                "published": {"date-parts": [[year]]}, "container-title": ["Journal"]}}}
        if "api.datacite.org" in url:
            return {"status": 404, "data": {}}
        if "api.openalex.org/works/doi:" in url:
            return {"status": 200, "data": {"authorships": []}}
        if "api.openalex.org/works?" in url:
            return {"status": 200, "data": {"meta": {"count": 0}, "results": []}}
        if "api.crossref.org/works?" in url:
            return {"status": 200, "data": {"message": {"items": [], "total-results": 0}}}
        raise AssertionError(url)


class DownRegistry:
    def get(self, url):
        raise urllib.error.URLError("network down")


def test_wrong_label_is_defect_with_registry_title():
    decision = gate.decide("Jones (2020). Mobile money and household savings in Kenya.", "10.1234/b",
                           RecordedRegistry())
    assert (decision.fetch, decision.outcome, decision.tier) == (False, "reference_defect", "TITLE_WRONG")
    assert decision.registry_title == "Rainfall shocks and conflict"


def test_unregistered_doi_with_label_is_defect():
    decision = gate.decide("Smith (2020). Mobile money and household savings in Kenya.", "10.1234/zz",
                           RecordedRegistry())
    assert (decision.fetch, decision.outcome, decision.tier) == (False, "reference_defect", "NOT_FOUND")


def test_matching_label_is_checked_and_fetched():
    decision = gate.decide("Smith (2020). Mobile money and household savings in Kenya.", "10.1234/a",
                           RecordedRegistry())
    assert (decision.fetch, decision.outcome, decision.tier) == (True, "checked", "CONFIRMED")


def test_author_year_label_is_held_for_no_title():
    decision = gate.decide("Smith (2020)", "10.1234/a", RecordedRegistry())
    assert (decision.fetch, decision.outcome, decision.tier) == (False, "reference_held", "TITLE_MISSING")
    assert decision.reason.startswith("no title: name the work")


@pytest.mark.parametrize("doi", ["10.1234/a", "10.1234/zz"])
def test_bare_doi_is_held_without_any_lookup(doi):
    decision = gate.decide("", doi, DownRegistry())  # a lookup here would raise
    assert (decision.fetch, decision.outcome) == (False, "reference_held")
    assert decision.reason == "no citation text: name the work"


@pytest.mark.parametrize("tier", ["REVIEW", "AMBIGUOUS", "PLAUSIBLE", "UNCHECKED", "UNRESOLVED"])
def test_every_review_tier_is_held(tier):
    row = {"citation": "Smith (2020). Mobile money and household savings in Kenya.", "identifier": "10.1234/a",
           "tier": tier, "reason": "recorded reason", "evidence": "",
           "registry_answer": {"record": {"title": "Mobile money and household savings in Kenya"}}}
    with patch.object(gate, "check", return_value=row):
        decision = gate.decide(row["citation"], "10.1234/a", RecordedRegistry())
    assert (decision.fetch, decision.outcome, decision.tier) == (False, "reference_held", tier)


def test_lookup_failure_is_held_never_fetched():
    decision = gate.decide("Smith (2020). Mobile money and household savings in Kenya.", "10.1234/a",
                           DownRegistry())
    assert decision.fetch is False and decision.outcome == "reference_held"


@pytest.mark.parametrize("names, expected", [
    (["Ada Smith"], "Smith (2019). Cash transfers and school attendance in Malawi."),
    (["Ada Smith", "Bo Jones"], "Smith and Jones (2019). Cash transfers and school attendance in Malawi."),
    (["Ada Smith", "Bo Jones", "Cy Lee"], "Smith et al. (2019). Cash transfers and school attendance in Malawi."),
    ([], "(2019). Cash transfers and school attendance in Malawi."),
])
def test_build_citation_uses_surnames(names, expected):
    work = Work(openalex_id="W1", doi="10.1234/c", title="Cash transfers and school attendance in Malawi",
                authors=names, year=2019, abstract=None)
    assert gate.build_citation(work) == expected


def test_a_built_citation_for_the_registered_work_is_checked():
    work = Work(openalex_id="W1", doi="10.1234/c", title="Cash transfers and school attendance in Malawi",
                authors=["Ada Smith", "Bo Jones", "Cy Lee"], year=2019, abstract=None)
    decision = gate.decide(gate.build_citation(work), "10.1234/c", RecordedRegistry())
    assert decision.outcome == "checked"


def test_reference_check_file_one_line_per_doi_and_flattened(tmp_path):
    items = [("Smith (2020). A | title\nwith a break.", "10.1234/a"), ("", "10.1234/zz")]
    path = gate.write_reference_check_file(tmp_path, items)
    assert path == tmp_path / ".discovery" / "reference_check.md"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("- ")]
    assert lines == ["- Smith (2020). A / title with a break. https://doi.org/10.1234/a",
                     "- (no citation text) https://doi.org/10.1234/zz"]
    assert "python -m reference_checker.review raise" in path.read_text(encoding="utf-8")


def test_reference_check_file_absent_when_nothing_held(tmp_path):
    stale = tmp_path / ".discovery" / "reference_check.md"
    stale.parent.mkdir()
    stale.write_text("old", encoding="utf-8")
    assert gate.write_reference_check_file(tmp_path, []) is None
    assert not stale.exists()


def test_decide_holds_when_the_check_itself_raises(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(gate, "check", broken)
    decision = gate.decide("Smith (2020). Mobile money and household savings in Kenya.", "10.1234/a",
                           RecordedRegistry())
    assert (decision.fetch, decision.outcome, decision.tier) == (False, "reference_held", None)
    assert decision.reason.startswith("check failed: RuntimeError") and "boom" in decision.reason


class NoYearRegistry(RecordedRegistry):
    """The same Crossref answers with the publication date removed."""

    def get(self, url):
        answer = super().get(url)
        if "api.crossref.org/works/" in url and "?" not in url and answer.get("status") == 200:
            answer["data"]["message"].pop("published", None)
        return answer


def test_a_registry_record_without_a_year_is_fetched_with_a_caveat_when_author_and_title_agree():
    decision = gate.decide("Smith (2020). Mobile money and household savings in Kenya.", "10.1234/a",
                           NoYearRegistry())
    assert (decision.fetch, decision.outcome) == (True, "checked")
    assert "no publication year" in decision.caveat


def test_a_confirmed_work_has_no_caveat():
    decision = gate.decide("Smith (2020). Mobile money and household savings in Kenya.", "10.1234/a",
                           RecordedRegistry())
    assert decision.fetch is True and decision.caveat == ""


def test_a_year_that_disagrees_is_still_held():
    decision = gate.decide("Smith (2014). Mobile money and household savings in Kenya.", "10.1234/a",
                           RecordedRegistry())
    assert (decision.fetch, decision.outcome) == (False, "reference_held")
    assert decision.caveat == ""


def test_a_missing_year_does_not_excuse_a_different_title():
    decision = gate.decide("Smith (2020). Rainfall shocks and conflict in the Sahel.", "10.1234/a",
                           NoYearRegistry())
    assert decision.fetch is False
