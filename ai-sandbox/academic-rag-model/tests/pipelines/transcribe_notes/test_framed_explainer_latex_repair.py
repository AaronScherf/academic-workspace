import json

from pipelines.transcribe_notes.framed_explainer.latex_repair import repair_latex_escapes

# One backslash inside a JSON string is an escape: "\frac" parses as a form feed + "rac".
RAW = r'"slope $\frac{a}{b}$, so $x \to y$, $\theta$, $\beta$, $\rho$, $\nu$"'
GOOD = r"slope $\frac{a}{b}$, so $x \to y$, $\theta$, $\beta$, $\rho$, $\nu$"


def test_json_escapes_eaten_from_latex_are_restored():
    bad = json.loads(RAW)
    assert "\x0c" in bad and bad != GOOD
    result = {"slides": [{"card": {"status": "ok", "paragraphs": [bad, "plain text.\nSecond line"]}}]}
    assert repair_latex_escapes(result) == 6
    p = result["slides"][0]["card"]["paragraphs"]
    assert p[0] == GOOD
    assert p[1] == "plain text.\nSecond line"      # a real newline outside math stays
    assert repair_latex_escapes(result) == 0       # already clean


def test_control_characters_outside_math_are_still_removed_when_never_real_text():
    result = {"note": "a\x0cb"}
    assert repair_latex_escapes(result) == 1
    assert result["note"] == "a\\fb"


def test_clean_text_is_untouched():
    result = {"a": ["Cost is $c(y)$.", "No math here."], "n": 3}
    assert repair_latex_escapes(result) == 0
    assert result == {"a": ["Cost is $c(y)$.", "No math here."], "n": 3}


def test_runbook_tells_the_agent_to_double_backslashes():
    import pathlib
    from pipelines.transcribe_notes.framed_explainer import collect
    text = (pathlib.Path(collect.__file__).parent / "runbook.md").read_text(encoding="utf-8")
    assert "Backslashes in JSON" in text and "json.dump" in text
