"""Registry author lists that cannot be compared with a cited surname: an organisation named as the only author, and
a surname-first name typed into Crossref's given-name field. Found by the 2026-12-25 live `--check-references` run
(10.55041/ijsrem35371 and 10.35629/5252-0707862869)."""
from reference_checker.checker import compare, registry_record
from discovery.discover_journal_articles.reference_gate import decide

ORG_DOI = "10.55041/ijsrem35371"
ORG_TITLE = "Impact of Indian Rural Road Program on Rural Development Amber"
ORG_CITATION = f"Vyas (2024). {ORG_TITLE}."
SWAPPED_DOI = "10.35629/5252-0707862869"
SWAPPED_TITLE = ("The Role of Rural Roads in Agricultural Development and Food Security in Kaiama Lga, "
                 "Kwara State, Nigeria")
SWAPPED_CITATION = f"Isah and Ogundele (2025). {SWAPPED_TITLE}."


class CrossrefClient:
    def __init__(self, doi, title, authors, year):
        self.doi, self.title, self.authors, self.year = doi, title, authors, year

    def get(self, url):
        if "/doiRA/" in url:
            return {"status": 200, "data": [{"RA": "Crossref"}]}
        return {"status": 200, "data": {"message": {
            "title": [self.title], "author": self.authors, "DOI": self.doi,
            "container-title": ["A Journal"], "published": {"date-parts": [[self.year]]}}}}


def org_client():
    return CrossrefClient(ORG_DOI, ORG_TITLE, [{"name": "School Of Architecture, IPS Academy, Indore"}], 2024)


def swapped_client():
    return CrossrefClient(SWAPPED_DOI, SWAPPED_TITLE, [
        {"given": "Isah, Alhaji", "family": "Ibrahim"},
        {"given": "Ogundele, Olumuyiwa", "family": "Tolulope"}], 2025)


def test_an_organisation_listed_as_the_only_author_is_flagged_in_the_record():
    _, record, _ = registry_record(ORG_DOI, org_client())
    assert record["authors_are_organisations"] is True


def test_a_person_listed_as_author_is_not_an_organisation():
    _, record, _ = registry_record(SWAPPED_DOI, swapped_client())
    assert not record.get("authors_are_organisations")


def test_surname_first_given_names_are_kept_as_alternative_surnames():
    _, record, _ = registry_record(SWAPPED_DOI, swapped_client())
    assert record["authors"] == ["Ibrahim", "Tolulope"]
    assert record["author_given_surnames"] == ["Isah", "Ogundele"]


def test_a_cited_surname_found_in_the_swapped_given_field_is_the_same_work():
    _, record, _ = registry_record(SWAPPED_DOI, swapped_client())
    assert compare(SWAPPED_CITATION, record)[0] == "SAME_WORK"


def test_organisation_only_registry_with_a_matching_title_is_not_a_wrong_work():
    _, record, _ = registry_record(ORG_DOI, org_client())
    assert compare(ORG_CITATION, record)[0] == "SAME_WORK"


def test_organisation_only_registry_with_an_unrelated_title_is_unchecked_not_wrong():
    _, record, _ = registry_record(ORG_DOI, org_client())
    identity, _, _ = compare("Vyas (2024). Quantum Chromodynamics On A Lattice.", record)
    assert identity == "UNCHECKED"


def test_a_person_author_who_matches_nothing_is_still_a_wrong_work():
    record = {"authors": ["Ibrahim", "Tolulope"], "title": SWAPPED_TITLE, "years": [2025]}
    assert compare("Smith and Jones (2025). Some Other Paper Entirely.", record)[0] == "WRONG_WORK"


def test_the_gate_fetches_both_works_it_used_to_call_defective():
    assert decide(ORG_CITATION, ORG_DOI, org_client()).fetch is True
    assert decide(SWAPPED_CITATION, SWAPPED_DOI, swapped_client()).fetch is True


def test_the_reason_does_not_claim_an_author_overlap_when_only_an_organisation_was_registered():
    _, record, _ = registry_record(ORG_DOI, org_client())
    reason = compare(ORG_CITATION, record)[2]
    assert "author overlap" not in reason
    assert "organisation" in reason
