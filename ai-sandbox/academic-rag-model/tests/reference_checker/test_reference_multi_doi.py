"""How a source line with several DOIs is read, and the one-citation-per-DOI rule."""
from pathlib import Path

from reference_checker.checker import extract

FIXTURE = Path(__file__).parent / "fixtures" / "multi_doi.md"


def _rows():
    return {row["identifier"]: row["citation"] for row in extract(FIXTURE.read_text(encoding="utf-8"))}


def test_table_cell_with_two_dois_gives_both_the_same_citation_text():
    rows = _rows()
    assert rows["10.1234/aaa"].rstrip(".") == rows["10.1234/bbb"].rstrip(".") == "Smith (2020). Mobile money and savings"


def test_inline_links_each_keep_their_own_link_text():
    rows = _rows()
    assert rows["10.1234/ccc"] == "Jones (2018). Rainfall and conflict"
    assert rows["10.1234/ddd"] == "Lee (2019). Cash transfers in Malawi"


def test_two_bare_dois_in_a_sentence_second_has_no_citation_text():
    rows = _rows()
    assert rows["10.1234/eee"] == "Kim (2017)"
    assert rows["10.1234/fff"] == "10.1234/fff"
