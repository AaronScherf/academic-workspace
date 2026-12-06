from pipelines.transcribe_notes.framed_explainer.score_transcription import (
    char_accuracy, normalize)


def test_identical_text_scores_one():
    assert char_accuracy("MC = MR", "MC = MR") == 1.0


def test_whitespace_case_and_markup_are_ignored():
    assert char_accuracy("MC = MR", "  mc   =  $MR$ ") == 1.0
    assert normalize("**Bold** _it_ `c`") == "bold it c"


def test_one_wrong_char_in_ten_scores_point_nine():
    assert char_accuracy("abcdefghij", "abcdefghiX") == 0.9


def test_empty_against_non_empty_scores_zero():
    assert char_accuracy("abc", "") == 0.0
    assert char_accuracy("", "abc") == 0.0


def test_both_empty_scores_one():
    assert char_accuracy("", "") == 1.0
