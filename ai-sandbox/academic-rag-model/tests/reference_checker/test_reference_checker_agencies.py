"""DOI registration agencies: JaLC resolves, every other unsupported agency stays unresolved."""
import json
import urllib.parse
from pathlib import Path

from reference_checker.checker import check, registry_record

JALC_DOI = "10.15017/1500708"
JALC = json.loads((Path(__file__).parent / "fixtures" / "jalc_10.15017_1500708.json").read_text(encoding="utf-8"))
TITLE = "EVALUATION OF DISASTER RESILIENCE ON WASTE MANAGEMENT IN DEVELOPING COUNTRIES"


class JalcClient:
    """Answers recorded from doi.org/doiRA and api.japanlinkcenter.org on 2026-12-23."""

    def get(self, url):
        encoded = urllib.parse.quote(JALC_DOI, safe="")
        if url.endswith("/doiRA/" + encoded):
            return JALC["agency"]
        if url.endswith("/dois/" + encoded):
            return JALC["answer"]
        raise AssertionError(url)


class MedraClient:
    def get(self, url):
        if "/doiRA/" in url:
            return {"status": 200, "data": [{"DOI": "10.1234/example", "RA": "mEDRA"}]}
        raise AssertionError("an unsupported agency must not be queried further: " + url)


def test_jalc_doi_resolves_through_the_jalc_api():
    registry, record, status = registry_record(JALC_DOI, JalcClient())
    assert (registry, status) == ("JaLC", "resolved")
    assert record["title"] == TITLE
    assert record["authors"] == ["Maryono"] and record["author"] == "Maryono"
    assert record["year"] == 2015 and record["years"] == [2015]
    assert record["doi"] == JALC_DOI


def test_unsupported_agency_stays_unresolved_and_is_not_queried():
    registry, record, status = registry_record("10.1234/example", MedraClient())
    assert (registry, record, status) == ("medra", None, "unsupported registration agency: medra")


def test_check_confirms_a_jalc_citation_by_title_author_and_year():
    row = check({"citation": "Maryono (2015). Evaluation of disaster resilience on waste management in "
                             "developing countries.", "identifier": JALC_DOI, "kind": "doi"}, JalcClient())
    assert "unsupported registration agency" not in row["reason"]
    assert row["tier"] in {"CONFIRMED", "DESCRIBED", "AUTHOR_YEAR"}


def test_check_leaves_an_unsupported_agency_unresolved():
    row = check({"citation": "Roe (2017). Some title here.", "identifier": "10.1234/example", "kind": "doi"},
                MedraClient())
    assert row["tier"] == "UNRESOLVED" and "unsupported registration agency" in row["reason"]


def test_lookup_verifies_a_jalc_doi_and_flags_an_unsupported_one():
    from reference_checker import lookup

    jalc = lookup.lookup_items([{"title": TITLE.capitalize(), "authors": ["Maryono"], "year": 2015,
                                 "doi": JALC_DOI}], JalcClient())[0]
    assert jalc.status == lookup.VERIFIED and jalc.registry_title == TITLE
    medra = lookup.lookup_items([{"title": "Some title here", "authors": ["Roe"], "year": 2017,
                                  "doi": "10.1234/example"}], MedraClient())[0]
    assert medra.status == lookup.FLAGGED and "unsupported registration agency" in medra.reason
