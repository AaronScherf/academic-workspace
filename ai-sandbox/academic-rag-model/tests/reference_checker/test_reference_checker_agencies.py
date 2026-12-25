"""DOI registration agencies: Crossref and DataCite have clients; any other agency is read through doi.org content
negotiation, and an agency we have not seen before is announced once."""
import json
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pytest

from reference_checker import checker, lookup
from reference_checker.checker import check, registry_record

JALC_DOI = "10.15017/1500708"
JALC = json.loads((Path(__file__).parent / "fixtures" / "jalc_10.15017_1500708.json").read_text(encoding="utf-8"))
TITLE = "EVALUATION OF DISASTER RESILIENCE ON WASTE MANAGEMENT IN DEVELOPING COUNTRIES"
OTHER_DOI = "10.1234/example"
OTHER_CSL = {"status": 200, "data": {"DOI": OTHER_DOI, "title": "A Work From Another Agency",
                                     "author": [{"family": "Roe", "given": "A."}],
                                     "issued": {"date-parts": [[2017, 5]]}, "container-title": "Journal X",
                                     "volume": "3", "page": "10-20"}}


class NegotiatingClient:
    """doiRA names `agency`; doi.org content negotiation answers `csl`; any other URL is a test error."""

    def __init__(self, agency, doi, csl, cache=None):
        self.agency, self.doi, self.csl, self.cache = agency, doi, csl, cache

    def get(self, url):
        encoded = urllib.parse.quote(self.doi, safe="")
        if url.endswith("/doiRA/" + encoded):
            return {"status": 200, "data": [{"DOI": self.doi, "RA": self.agency}]}
        if url == "https://doi.org/" + encoded:
            if isinstance(self.csl, Exception):
                raise self.csl
            return self.csl
        raise AssertionError("an agency without its own client must only be asked doi.org: " + url)


@pytest.fixture(autouse=True)
def fresh_alerts(monkeypatch):
    monkeypatch.setattr(checker, "_ALERTED_AGENCIES", set())


def test_jalc_doi_resolves_through_doi_org_without_an_alert(capsys):
    registry, record, status = registry_record(JALC_DOI, NegotiatingClient("JaLC", JALC_DOI, JALC["csl"]))
    assert (registry, status) == ("JaLC", "resolved")
    assert record["title"] == TITLE and record["authors"] == ["Maryono"] and record["author"] == "Maryono"
    assert record["year"] == 2015 and record["years"] == [2015] and record["doi"] == JALC_DOI
    assert capsys.readouterr().err == ""


def test_an_answer_about_a_different_doi_is_not_this_dois_record():
    other = {"status": 200, "data": {**OTHER_CSL["data"], "DOI": "10.9999/something-else"}}
    registry, record, status = registry_record(OTHER_DOI, NegotiatingClient("mEDRA", OTHER_DOI, other))
    assert record is None and status.startswith("unsupported registration agency")


@pytest.mark.parametrize("target", ["http://data.example.org/x", "https://localhost/x", "https://127.0.0.1/x",
                                    "https://10.0.0.5/x", "https://169.254.169.254/latest/meta-data"])
def test_doi_org_redirects_to_non_public_or_non_https_targets_are_refused(target):
    handler = checker._PublicHttpsRedirects()
    request = urllib.request.Request("https://doi.org/" + OTHER_DOI)
    with pytest.raises(urllib.error.HTTPError):
        handler.redirect_request(request, None, 302, "Found", {}, target)


def test_doi_org_redirect_to_a_public_https_host_is_followed(monkeypatch):
    monkeypatch.setattr(checker, "_is_public_host", lambda host: True)
    request = urllib.request.Request("https://doi.org/" + OTHER_DOI)
    followed = checker._PublicHttpsRedirects().redirect_request(
        request, None, 302, "Found", {}, "https://data.example.org/csl")
    assert followed is not None and followed.full_url == "https://data.example.org/csl"


def test_a_new_agency_is_read_through_doi_org_and_announced_once(tmp_path, capsys):
    client = NegotiatingClient("mEDRA", OTHER_DOI, OTHER_CSL, cache=tmp_path)
    registry, record, status = registry_record(OTHER_DOI, client)
    assert (registry, status) == ("mEDRA", "resolved")
    assert record["title"] == "A Work From Another Agency" and record["authors"] == ["Roe"]
    assert record["year"] == 2017 and record["venue"] == "Journal X" and record["pages"] == "10-20"
    alert = capsys.readouterr().err
    assert "NEW DOI REGISTRATION AGENCY: mEDRA" in alert and OTHER_DOI in alert and "content negotiation" in alert
    ledger = json.loads((tmp_path / "agencies_seen.json").read_text(encoding="utf-8"))
    assert ledger["medra"]["first_doi"] == OTHER_DOI and ledger["medra"]["resolved_through_doi_org"] is True

    registry_record(OTHER_DOI, client)  # same process: no second alert
    assert capsys.readouterr().err == ""
    checker._ALERTED_AGENCIES.clear()  # a later run reads the ledger: still no alert
    registry_record(OTHER_DOI, client)
    assert capsys.readouterr().err == ""


def test_an_agency_doi_org_cannot_describe_stays_unresolved_and_is_announced(tmp_path, capsys):
    client = NegotiatingClient("mEDRA", OTHER_DOI, {"status": 404, "data": None}, cache=tmp_path)
    assert registry_record(OTHER_DOI, client) == ("medra", None, "unsupported registration agency: medra")
    assert "stays unresolved" in capsys.readouterr().err
    ledger = json.loads((tmp_path / "agencies_seen.json").read_text(encoding="utf-8"))
    assert ledger["medra"]["resolved_through_doi_org"] is False


def test_doi_org_refusing_the_format_is_unsupported_but_an_outage_is_not():
    refused = urllib.error.HTTPError("https://doi.org/x", 406, "Not Acceptable", {}, None)
    assert registry_record(OTHER_DOI, NegotiatingClient("mEDRA", OTHER_DOI, refused))[1] is None
    html_answer = ValueError("Expecting value")  # a landing page instead of JSON
    assert registry_record(OTHER_DOI, NegotiatingClient("mEDRA", OTHER_DOI, html_answer))[1] is None
    outage = urllib.error.HTTPError("https://doi.org/x", 503, "Service Unavailable", {}, None)
    with pytest.raises(urllib.error.HTTPError):
        registry_record(OTHER_DOI, NegotiatingClient("mEDRA", OTHER_DOI, outage))


def test_check_confirms_a_jalc_citation_by_title_author_and_year():
    row = check({"citation": "Maryono (2015). Evaluation of disaster resilience on waste management in "
                             "developing countries.", "identifier": JALC_DOI, "kind": "doi"},
                NegotiatingClient("JaLC", JALC_DOI, JALC["csl"]))
    assert "unsupported registration agency" not in row["reason"]
    assert row["tier"] in {"CONFIRMED", "DESCRIBED", "AUTHOR_YEAR"}


def test_check_leaves_an_undescribable_agency_unresolved():
    row = check({"citation": "Roe (2017). Some title here.", "identifier": OTHER_DOI, "kind": "doi"},
                NegotiatingClient("mEDRA", OTHER_DOI, {"status": 404, "data": None}))
    assert row["tier"] == "UNRESOLVED" and "unsupported registration agency" in row["reason"]


def test_lookup_verifies_a_jalc_doi_and_flags_an_undescribable_one():
    jalc = lookup.lookup_items([{"title": TITLE.capitalize(), "authors": ["Maryono"], "year": 2015,
                                 "doi": JALC_DOI}], NegotiatingClient("JaLC", JALC_DOI, JALC["csl"]))[0]
    assert jalc.status == lookup.VERIFIED and jalc.registry_title == TITLE
    other = lookup.lookup_items([{"title": "Some title here", "authors": ["Roe"], "year": 2017,
                                  "doi": OTHER_DOI}],
                                NegotiatingClient("mEDRA", OTHER_DOI, {"status": 404, "data": None}))[0]
    assert other.status == lookup.FLAGGED and "unsupported registration agency" in other.reason
