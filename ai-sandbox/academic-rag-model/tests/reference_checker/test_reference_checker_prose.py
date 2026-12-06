"""A DOI written in an ordinary paragraph is a citation, so it is checked like one in a list."""
import urllib.parse

from reference_checker.checker import check_note, coverage, extract

DOI = "10.1000/prose.paper"
TITLE = "Adaptive Assignment in a Field Experiment"
LINK = f"[Rivera, Ana (2023). {TITLE}](https://doi.org/{DOI})"


class ProseClient:
    """Registers one real work; every other DOI is unknown to Crossref."""

    def __init__(self, *args, **kwargs):
        pass

    def get(self, url):
        if "/doiRA/" in url:
            registered = urllib.parse.quote(DOI, safe="") in url or DOI in url
            return {"status": 200, "data": [{"RA": "Crossref"} if registered
                                            else {"status": "DOI does not exist"}]}
        if url.endswith("/works/" + urllib.parse.quote(DOI, safe="")):
            return {"status": 200, "data": {"message": {
                "title": [TITLE], "author": [{"family": "Rivera"}], "DOI": DOI,
                "published-online": {"date-parts": [[2023, 5]]}}}}
        if "/works/" in url or "/dois/" in url:
            return {"status": 404, "data": None}
        raise AssertionError(url)


def _note(body):
    return "# Notes\n\n" + body + "\n"


def test_linked_doi_in_a_paragraph_becomes_a_row():
    text = _note(f"The pilot followed {LINK} closely.")

    row, = extract(text)

    assert row["identifier"] == DOI
    assert row["citation"] == f"Rivera, Ana (2023). {TITLE}"
    assert row["line"] == 3


def test_bare_doi_in_a_paragraph_takes_the_author_year_before_it():
    text = _note(f"Rivera (2023) reported the result (https://doi.org/{DOI}).")

    row, = extract(text)

    assert row["identifier"] == DOI
    assert row["citation"].startswith("Rivera (2023)")


def test_doi_in_a_block_quote_becomes_a_row():
    row, = extract(_note(f"> See {LINK}."))

    assert row["identifier"] == DOI


def test_prose_doi_is_extracted_when_the_note_also_has_a_reference_section():
    text = _note(f"As shown by {LINK}.\n\n## References\n\n- {LINK}")

    assert [r["line"] for r in extract(text)] == [3, 7]


def test_doi_inside_a_code_fence_is_not_a_citation():
    text = _note(f"```text\nrun on https://doi.org/{DOI}\n```")

    assert extract(text) == []


def test_invented_doi_in_a_paragraph_is_not_found():
    text = _note("As shown by [Nobody, A. (2020). An Invented Paper About Nothing]"
                 "(https://doi.org/10.9999/not.a.real.doi) in prose.")

    row, = check_note(text, ProseClient())

    assert row["classification"] == "NOT_FOUND"


def test_real_doi_in_a_paragraph_is_confirmed():
    row, = check_note(_note(f"The pilot followed {LINK} closely."), ProseClient())

    assert row["tier"] == "CONFIRMED"


def test_every_doi_in_a_paragraph_is_attached():
    text = _note(f"Compare {LINK} with [a second study](https://doi.org/10.1000/other.one).")

    report = coverage(text, extract(text))

    assert report["unattached"] == 0 and report["attached"] == 2


def test_prose_without_a_doi_adds_no_rows():
    assert extract(_note("Nothing is cited here (Rivera, 2023).")) == []
