import json
import os
import shutil

import pytest

from pipelines.transcribe_notes.agent_work import load_manifest
from pipelines.transcribe_notes.framed_explainer.results import ResultError
from pipelines.transcribe_notes.framed_explainer.submit import submit

FIX = os.path.join(os.path.dirname(__file__), "fixtures", "framed_explainer")


def _run_dir(tmp_path, result_name="result_ok.json"):
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(os.path.join(FIX, "facts_ok.json"), run / "facts.json")
    shutil.copy(os.path.join(FIX, result_name), run / "result.json")
    return str(run)


def test_submit_writes_resolved_state_and_counts(tmp_path):
    run = _run_dir(tmp_path)
    report = submit(run)
    resolved = json.load(open(os.path.join(run, "result.resolved.json"), encoding="utf-8"))
    state = json.load(open(os.path.join(run, "state.json"), encoding="utf-8"))
    assert resolved["coverage"]["fallback_nearest"] == 1
    assert report.counts == {"assigned": 2, "fallback_nearest": 1, "section": 1}
    assert report.needs_review == ["s2"]
    assert state["s1"]["state"] == "validated" and state["s2"]["state"] == "needs_review"
    assert state["s1"]["fingerprint"] == "fp1"


def test_submit_invalid_result_raises_and_writes_nothing(tmp_path):
    run = _run_dir(tmp_path, "result_dup_stroke.json")
    with pytest.raises(ResultError) as exc:
        submit(run)
    assert exc.value.code == "duplicate_stroke"
    assert not os.path.exists(os.path.join(run, "result.resolved.json"))


def test_submit_marks_manifest_submitted(tmp_path):
    from pipelines.transcribe_notes.agent_work import ManifestEntry, save_manifest
    run = _run_dir(tmp_path)
    save_manifest(run, [ManifestEntry("task-0001", "cards", [1, 2], "pending")])
    submit(run)
    assert [e.status for e in load_manifest(run)] == ["submitted"]


REPEAT = "the instrumental variables estimator recovers the causal effect when the instrument is relevant and exogenous in the sample"


def test_repeating_the_parent_card_is_rejected(tmp_path):
    from pipelines.transcribe_notes.framed_explainer.results import card_overlap, check_repetition
    resolved = {"slides": [{"slide_id": "s1", "card": {"status": "ok", "paragraphs": [REPEAT, "x y z"]}}],
                "sections": [{"section_id": "n1", "anchor_slide_id": "s1",
                              "card": {"status": "ok", "paragraphs": [REPEAT + " again", "other"]}}]}
    with pytest.raises(ResultError) as e:
        check_repetition(resolved)
    assert e.value.code == "repetition"
    resolved["sections"][0]["card"]["paragraphs"] = ["a derivation of the first stage by substitution of the structural equation", "b"]
    check_repetition(resolved)
    assert card_overlap(REPEAT, REPEAT) == 1.0
    assert card_overlap(REPEAT, "a derivation of the first stage regression by substitution of the structural equation") < 0.1


def test_over_budget_card_is_reported_not_rejected(tmp_path):
    run = _run_dir(tmp_path)
    facts = json.load(open(os.path.join(run, "facts.json"), encoding="utf-8"))
    facts["slides"][0]["explanation_budget"] = {"max_words": 10, "min_words": 5}
    json.dump(facts, open(os.path.join(run, "facts.json"), "w", encoding="utf-8"))
    report = submit(run)
    assert report.over_budget == ["s1"]


def _cont_facts(run):
    facts = json.load(open(os.path.join(run, "facts.json"), encoding="utf-8"))
    facts["continuations"] = [{"frame_id": "fc", "parent_frame_id": "f1", "parent_slide_id": "s1",
                               "part": 2, "stroke_ids": [], "explanation_budget": {"max_words": 30, "min_words": 5}}]
    facts["targets"].append({"frame_id": "fc", "slide_id": None, "region_id": "cont:fc",
                             "eligibility": "eligible", "fingerprint": "fpc"})
    json.dump(facts, open(os.path.join(run, "facts.json"), "w", encoding="utf-8"))


def _cont_result(run, entry):
    res = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
    res["continuations"] = entry
    json.dump(res, open(os.path.join(run, "result.json"), "w", encoding="utf-8"))


GOOD_CONT = {"frame_id": "fc", "transcription": "a note", "legibility": "legible",
             "card": {"status": "ok", "reason": None,
                      "paragraphs": ["Extra derivation on the second page.", "It extends the first stage."]}}


def test_every_continuation_target_needs_a_card(tmp_path):
    run = _run_dir(tmp_path)
    _cont_facts(run)
    with pytest.raises(ResultError) as e:
        submit(run)
    assert e.value.code == "missing_continuation"


def test_unknown_continuation_frame_is_rejected(tmp_path):
    run = _run_dir(tmp_path)
    _cont_facts(run)
    _cont_result(run, [{**GOOD_CONT, "frame_id": "nope"}])
    with pytest.raises(ResultError) as e:
        submit(run)
    assert e.value.code == "unknown_id"


def test_continuation_card_is_resolved_with_its_fingerprint_and_state(tmp_path):
    run = _run_dir(tmp_path)
    _cont_facts(run)
    _cont_result(run, [GOOD_CONT])
    report = submit(run)
    resolved = json.load(open(os.path.join(run, "result.resolved.json"), encoding="utf-8"))
    state = json.load(open(os.path.join(run, "state.json"), encoding="utf-8"))
    assert resolved["continuations"][0]["frame_id"] == "fc"
    assert resolved["fingerprints"]["cont:fc"] == "fpc"
    assert state["cont:fc"]["state"] == "validated"
    assert report.over_budget == []


def test_continuation_card_repeating_the_parent_is_rejected(tmp_path):
    run = _run_dir(tmp_path)
    _cont_facts(run)
    res = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
    parent = " ".join(res["slides"][0]["card"]["paragraphs"])
    _cont_result(run, [{**GOOD_CONT, "card": {"status": "ok", "reason": None, "paragraphs": [parent, "More."]}}])
    with pytest.raises(ResultError) as e:
        submit(run)
    assert e.value.code == "repetition"


def test_over_budget_continuation_is_reported(tmp_path):
    run = _run_dir(tmp_path)
    _cont_facts(run)
    long = " ".join(["word%d" % i for i in range(60)])
    _cont_result(run, [{**GOOD_CONT, "card": {"status": "ok", "reason": None, "paragraphs": [long, "tail words here"]}}])
    assert submit(run).over_budget == ["cont:fc"]


def test_submit_restores_latex_commands_eaten_by_json(tmp_path):
    run = _run_dir(tmp_path)
    path = os.path.join(run, "result.json")
    with open(path, encoding="utf-8") as f:
        result = json.load(f)
    card = next(s["card"] for s in result["slides"] if (s.get("card") or {}).get("status") == "ok")
    card["paragraphs"][0] += " Slope $" + chr(12) + "rac{a}{b}$."
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    submit(run)
    with open(os.path.join(run, "result.resolved.json"), encoding="utf-8") as f:
        resolved = json.load(f)
    text = " ".join(next(s["card"]["paragraphs"] for s in resolved["slides"] if s["slide_id"] == "s1"))
    assert chr(12) not in text and chr(92) + "frac{a}{b}" in text
