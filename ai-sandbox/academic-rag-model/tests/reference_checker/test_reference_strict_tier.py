"""One strict-tier rule, shared by the review ledger and discovery."""
import pytest

from reference_checker import checker, review as ledger
from reference_checker.checker import check_note, strict_tier
from tests.reference_checker.test_reference_review_v18 import MISSING_REASON, RecordedClient

NOTE_TITLELESS = "* [Smith (2020)](https://doi.org/10.1234/sample)\n"
NOTE_TITLED = "* Smith (2020). Sample paper. https://doi.org/10.1234/sample\n"
NOTE_WRONG_TITLE = "* Smith (2020). A completely different title about fishing. https://doi.org/10.1234/sample\n"


def _selected_outcome(rows):
    """What review._selected does with these rows: the defect tier, 'REVIEW_ITEM', or 'OK'."""
    items, defects = ledger._selected("note.md", rows, set(), strict=True)
    if defects:
        return defects[0]["tier"]
    return "REVIEW_ITEM" if items else "OK"


def _outcome_of_tier(tier):
    if tier in ledger.DEFECT_TIERS:
        return tier
    return "REVIEW_ITEM" if tier in ledger.REVIEW_TIERS else "OK"


def test_titleless_citation_is_title_missing_with_the_review_reason():
    rows = check_note(NOTE_TITLELESS, RecordedClient())
    tier, reason = strict_tier(rows)
    assert tier == "TITLE_MISSING"
    assert reason.startswith(MISSING_REASON)


def test_titled_matching_citation_is_confirmed():
    rows = check_note(NOTE_TITLED, RecordedClient())
    assert strict_tier(rows)[0] == "CONFIRMED"


@pytest.mark.parametrize("note", [NOTE_TITLELESS, NOTE_TITLED, NOTE_WRONG_TITLE])
def test_strict_tier_agrees_with_review_selected(note):
    rows = check_note(note, RecordedClient())
    assert _outcome_of_tier(strict_tier(rows)[0]) == _selected_outcome(rows)


def test_review_and_checker_share_the_rank_table_and_reason():
    assert ledger.TIER_RANK is checker.TIER_RANK
    assert ledger.TITLE_MISSING_REASON is checker.TITLE_MISSING_REASON
