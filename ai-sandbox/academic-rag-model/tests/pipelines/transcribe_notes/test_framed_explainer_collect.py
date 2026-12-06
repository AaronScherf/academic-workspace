import json
import os

from framed_explainer_helpers import MD_C, el, slide, stroke, write_scene
from pipelines.transcribe_notes.framed_explainer.collect import collect


def _scene(tmp_path, elements, name="Econometrics 2026-11-04 t.excalidraw.md"):
    part = tmp_path / "academic_notes" / "econometrics" / "part_2" / "lecture_notes"
    part.mkdir(parents=True, exist_ok=True)
    return write_scene(part / name, elements)


def _framed_slide():
    return [slide("s1", 0, 0), el("f1", "frame", -10, -10, 2200, 700, name="001 Slide 1"),
            stroke("k1", 1000, 50), stroke("k2", 1040, 60)]


def test_empty_scene_is_nothing_to_do_and_writes_nothing(tmp_path):
    scene = _scene(tmp_path, [el("gone", "freedraw", isDeleted=True)])
    res = collect(scene, str(tmp_path), "run1")
    assert res.status == "nothing_to_do" and res.targets == []
    assert not os.path.exists(tmp_path / ".agent_work")


def test_ink_only_scene_stages_sections_mode(tmp_path):
    scene = _scene(tmp_path, [stroke("k1", 0, 0), stroke("k2", 500, 0)])
    res = collect(scene, str(tmp_path), "run1")
    facts = json.load(open(res.facts_path, encoding="utf-8"))
    assert res.status == "staged"
    assert facts["mode"] == "ink_only" and facts["slides"] == []
    assert len(facts["regions"]) == 2
    assert [t.eligibility for t in res.targets] == ["eligible", "eligible"]


def test_slide_with_frame_is_eligible_and_context_written(tmp_path):
    res = collect(_scene(tmp_path, _framed_slide()), str(tmp_path), "run1")
    facts = json.load(open(res.facts_path, encoding="utf-8"))
    assert facts["mode"] == "slides" and facts["slides"][0]["frame_id"] == "f1"
    assert [t.eligibility for t in res.targets] == ["eligible"]
    assert os.path.exists(os.path.join(res.run_dir, "course_context.md"))
    task = open(res.task_path, encoding="utf-8").read()
    assert "result.json" in task and "facts.json" in task
    assert facts["scene_sha1"] and facts["schema"] == 1


def test_existing_explanation_marks_existing_card(tmp_path):
    els = _framed_slide() + [el("e1", "image", 1000, 0, 950, 500, fileId=MD_C, frameId="f1",
                                customData={"markdownImage": {"schemaVersion": 1}})]
    res = collect(_scene(tmp_path, els), str(tmp_path), "run1")
    assert [t.eligibility for t in res.targets] == ["existing_card"]


def test_slide_without_frame_needs_review(tmp_path):
    res = collect(_scene(tmp_path, [slide("s1", 0, 0)]), str(tmp_path), "run1")
    assert [t.eligibility for t in res.targets] == ["needs_review"]


def test_restage_same_input_is_already_staged(tmp_path):
    scene = _scene(tmp_path, _framed_slide())
    first = collect(scene, str(tmp_path), "run1")
    again = collect(scene, str(tmp_path), "run1")
    assert first.status == "staged" and again.status == "already_staged"


def test_facts_json_uses_lf_and_is_deterministic(tmp_path):
    scene = _scene(tmp_path, _framed_slide())
    a = collect(scene, str(tmp_path), "runA")
    b = collect(scene, str(tmp_path), "runB")
    raw = open(a.facts_path, "rb").read()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    assert raw == open(b.facts_path, "rb").read()


def test_scene_never_modified(tmp_path):
    scene = _scene(tmp_path, _framed_slide())
    before = open(scene, "rb").read()
    collect(scene, str(tmp_path), "run1")
    assert open(scene, "rb").read() == before


def _card(fp):
    return el("c1", "image", -1000, 0, 950, 500, fileId=MD_C, frameId="f1",
              customData={"markdownImage": {"schemaVersion": 1},
                          "autoExplainKey": "ns|f1|s1", "autoExplainFingerprint": fp})


def test_auto_card_with_stale_fingerprint_is_eligible_for_replacement(tmp_path):
    res = collect(_scene(tmp_path, _framed_slide() + [_card("old")]), str(tmp_path), "run1")
    assert [t.eligibility for t in res.targets] == ["eligible"]


def test_auto_card_with_current_fingerprint_is_existing(tmp_path):
    first = collect(_scene(tmp_path, _framed_slide()), str(tmp_path), "run1")
    fp = first.targets[0].fingerprint
    res = collect(_scene(tmp_path, _framed_slide() + [_card(fp)]), str(tmp_path), "run2")
    assert [t.eligibility for t in res.targets] == ["existing_card"]


def test_namespace_is_vault_relative_not_absolute(tmp_path):
    a = collect(_scene(tmp_path / "a", _framed_slide()), str(tmp_path / "a"), "r")
    b = collect(_scene(tmp_path / "b", _framed_slide()), str(tmp_path / "b"), "r")
    ns = lambda r: json.load(open(r.facts_path, encoding="utf-8"))["namespace"]
    assert ns(a) == ns(b)


def test_band_assignment_is_staged_per_slide_and_region(tmp_path):
    els = [slide("s1", 0, 0), slide("s2", 20, 1000), stroke("a", 3000, 100), stroke("b", 3000, 1100)]
    res = collect(_scene(tmp_path, els), str(tmp_path), "run1")
    facts = json.load(open(res.facts_path, encoding="utf-8"))
    ink = {s["id"]: s["ink_stroke_ids"] for s in facts["slides"]}
    assert ink == {"s1": ["a"], "s2": ["b"]}
    band = {tuple(r["stroke_ids"]): r["band_slide"] for r in facts["regions"]}
    assert band == {("a",): "s1", ("b",): "s2"}
    assert all("created" in s for s in facts["strokes"])


def _export_dir(tmp_path, scene, y=-10):
    from PIL import Image
    from pipelines.transcribe_notes.framed_explainer.frame_images import content_key
    from pipelines.transcribe_notes.framed_explainer.scene import load_scene
    box = {"id": "f1", "x": -10, "y": -10, "width": 2200, "height": 700}
    d = tmp_path / "export"
    d.mkdir(exist_ok=True)
    Image.new("RGB", (8, 6), "white").save(str(d / "f1.png"))
    Image.new("RGB", (8, 6), "white").save(str(d / "slide-s1.png"))
    manifest = {"schema": 1, "scene": "x", "scale": 1,
                "frames": [{"id": "f1", "name": "001 Slide 1", "x": -10, "y": y, "w": 2200,
                            "h": 700, "png": "f1.png", "px": {"w": 8, "h": 6}, "scale": 1,
                            "content": content_key(box, load_scene(scene).elements)}],
                "slides": [{"id": "s1", "frame_id": "f1", "png": "slide-s1.png"}]}
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return str(d)


def test_collect_with_frame_images_copies_pngs_into_run_images(tmp_path):
    scene = _scene(tmp_path, _framed_slide())
    res = collect(scene, str(tmp_path), "run1", frame_images=_export_dir(tmp_path, scene))
    assert os.path.exists(os.path.join(res.run_dir, "images", "f1.png"))
    assert os.path.exists(os.path.join(res.run_dir, "images", "slide-s1.png"))


def test_collect_with_stale_frame_images_raises_and_writes_nothing(tmp_path):
    import pytest
    from pipelines.transcribe_notes.framed_explainer.frame_images import FrameImageError
    scene = _scene(tmp_path, _framed_slide())
    with pytest.raises(FrameImageError, match="re-export"):
        collect(scene, str(tmp_path), "run1", frame_images=_export_dir(tmp_path, scene, y=400))
    assert not os.path.exists(tmp_path / ".agent_work")


def _paged_slide(slot=True, extra_frame=None):
    f1 = el("f1", "frame", -10, -10, 1500, 1159, name="001 Slide 1")
    if slot:
        f1["customData"] = {"layoutSlot": {"dx": 20, "dy": 20, "w": 400, "h": 700}}
    els = [slide("s1", 0, 0), f1, stroke("k1", 1000, 50)]
    return els + ([extra_frame] if extra_frame else [])


def test_facts_carry_slot_and_explanation_budget(tmp_path):
    res = collect(_scene(tmp_path, _paged_slide()), str(tmp_path), "run1")
    facts = json.load(open(res.facts_path, encoding="utf-8"))
    frame = facts["frames"][0]
    assert frame["slot"] == {"dx": 20, "dy": 20, "w": 400, "h": 700}
    b = facts["slides"][0]["explanation_budget"]
    # 400x700 px on a 1500 px (11 in) page = 15.06 in2 at 0.12 in2 per word
    assert 100 <= b["max_words"] <= 125 and 40 <= b["min_words"] < b["max_words"]


def test_frame_without_slot_has_no_budget(tmp_path):
    res = collect(_scene(tmp_path, _paged_slide(slot=False)), str(tmp_path), "run1")
    facts = json.load(open(res.facts_path, encoding="utf-8"))
    assert facts["frames"][0]["slot"] is None
    assert facts["slides"][0]["explanation_budget"] is None


def test_split_pieces_are_grouped_with_their_parent(tmp_path):
    piece = el("f2", "frame", -10, 1300, 1500, 1159, name="001 Slide 1 (2)",
               customData={"splitOf": "f1", "part": 2, "layoutSlotNone": True})
    res = collect(_scene(tmp_path, _paged_slide(extra_frame=piece)), str(tmp_path), "run1")
    facts = json.load(open(res.facts_path, encoding="utf-8"))
    assert facts["groups"] == [{"parent_frame_id": "f1", "slide_id": "s1",
                                "continuation_frame_ids": ["f2"]}]
    f2 = next(f for f in facts["frames"] if f["id"] == "f2")
    assert f2["part"] == 2 and f2["split_of"] == "f1" and f2["slot"] is None


def _continued():
    """slide s1 with frame f1; its continuation frame f2 holds stroke k2; s2 (own frame f3) is below."""
    f1 = el("f1", "frame", -10, -10, 1000, 540, name="001 Slide 1",
            customData={"layoutSlot": {"dx": 20, "dy": 20, "w": 300, "h": 400}})
    f2 = el("f2", "frame", 1200, 700, 1000, 540, name="001 Slide 1 (2)",
            customData={"splitOf": "f1", "part": 2,
                        "layoutSlot": {"dx": 20, "dy": 20, "w": 300, "h": 400}})
    f3 = el("f3", "frame", -10, 600, 1000, 540, name="002 Slide 2")
    return [slide("s1", 0, 0), slide("s2", 0, 620), f1, f2, f3,
            stroke("k1", 500, 50), stroke("k2", 1300, 760), stroke("k3", 300, 700)]


def test_slide_ink_follows_the_frame_not_the_band(tmp_path):
    res = collect(_scene(tmp_path, _continued()), str(tmp_path), "run1")
    facts = json.load(open(res.facts_path, encoding="utf-8"))
    ink = {s["id"]: s["ink_stroke_ids"] for s in facts["slides"]}
    assert ink == {"s1": ["k1"], "s2": ["k3"]}          # k2 sits in the continuation frame


def test_continuation_frames_become_targets_with_their_own_ink(tmp_path):
    res = collect(_scene(tmp_path, _continued()), str(tmp_path), "run1")
    facts = json.load(open(res.facts_path, encoding="utf-8"))
    (c,) = facts["continuations"]
    assert c["frame_id"] == "f2" and c["parent_frame_id"] == "f1" and c["parent_slide_id"] == "s1"
    assert c["part"] == 2 and c["stroke_ids"] == ["k2"]
    assert c["explanation_budget"]["max_words"] > c["explanation_budget"]["min_words"] >= 40
    t = [x for x in facts["targets"] if x["region_id"] == "cont:f2"]
    assert len(t) == 1 and t[0]["frame_id"] == "f2" and t[0]["eligibility"] == "eligible"
    assert t[0]["fingerprint"]


def test_continuation_without_ink_is_not_a_target(tmp_path):
    els = [e for e in _continued() if e["id"] != "k2"]
    facts = json.load(open(collect(_scene(tmp_path, els), str(tmp_path), "run1").facts_path, encoding="utf-8"))
    assert facts["continuations"] == []
