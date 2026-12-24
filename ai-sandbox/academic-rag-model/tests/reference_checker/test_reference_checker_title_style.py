"""Which part of a citation counts as the cited title, for the two common italic styles."""
from reference_checker.checker import _cited_title

RECORD = {"title": "Rainfall Shocks and School Attendance", "venue": "Journal of Example Economics"}


def test_italic_article_title_matching_registry_is_returned():
    cite = "Roe (2017). *Rainfall Shocks and School Attendance*. doi:10.1234/abc"
    assert _cited_title(cite, RECORD) == "Rainfall Shocks and School Attendance"


def test_italic_article_title_followed_by_url_or_number_is_returned():
    for tail in ("https://doi.org/10.1234/abc", "12, 3-9"):
        cite = f"Roe (2017). *Rainfall Shocks and School Attendance*. {tail}"
        assert _cited_title(cite, RECORD) == "Rainfall Shocks and School Attendance"


def test_italic_journal_name_before_doi_is_still_not_a_title():
    cite = "Roe (2017). Rainfall shocks. *Journal of Example Economics*. doi:10.1234/abc"
    assert _cited_title(cite, RECORD) == "Rainfall shocks"


def test_italic_journal_name_alone_is_not_a_title():
    cite = "Roe (2017). *Journal of Example Economics*. doi:10.1234/abc"
    assert _cited_title(cite, RECORD) == ""


def test_italic_text_not_near_the_registered_title_is_still_ignored():
    cite = "Roe (2017). *Some Unrelated Heading Words*. 12, 3-9"
    assert _cited_title(cite, RECORD) == ""
