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


# --- the rule: every DOI needs its own citation text ---------------------------------------------------------------

from reference_checker import review as ledger
from reference_checker.checker import check_note
from tests.reference_checker.test_reference_review_v18 import RecordedClient

SHARED = "| Smith (2020). Sample paper. | https://doi.org/10.1234/sample and https://doi.org/10.1234/other |\n"
OWN_TEXT = ("[Smith (2020). Sample paper](https://doi.org/10.1234/sample) and "
            "[Smith (2020). Sample paper again](https://doi.org/10.1234/other)\n")
SINGLE = "* Smith (2020). Sample paper. https://doi.org/10.1234/sample\n"


def test_shared_text_holds_both_dois_with_the_reason():
    rows = check_note(SHARED, RecordedClient())
    assert {row["identifier"] for row in rows} == {"10.1234/sample", "10.1234/other"}
    assert {row["tier"] for row in rows} == {"TITLE_MISSING"}
    assert all(row["reason"] == "one citation per DOI: name each work" for row in rows)


def test_shared_text_is_a_defect_for_each_doi_in_strict_review(tmp_path):
    note = tmp_path / "note.md"
    note.write_text(SHARED, encoding="utf-8")
    store = tmp_path / "store"
    ledger.raise_items([note], RecordedClient(), store=store, repo_root=tmp_path, strict=True)
    defects = ledger.load_defects(store)
    assert sorted(d["doi"] for d in defects) == ["10.1234/other", "10.1234/sample"]
    assert all(d["reason"] == "one citation per DOI: name each work" for d in defects)


def test_dois_with_their_own_link_text_are_not_held():
    rows = check_note(OWN_TEXT, RecordedClient())
    assert {row["tier"] for row in rows} == {"CONFIRMED"}


def test_a_single_doi_row_is_unchanged():
    rows = check_note(SINGLE, RecordedClient())
    assert [row["tier"] for row in rows] == ["CONFIRMED"]
