import json
import os

import pytest
from PIL import Image

from pipelines.transcribe_notes.framed_explainer.frame_images import (
    FrameImageError, content_key, ingest_frame_images)

FRAMES = [{"id": "fA", "name": "001 Slide 1", "x": 0, "y": 0, "width": 400, "height": 300},
          {"id": "fB", "name": "002 Slide 2", "x": 0, "y": 500, "width": 400, "height": 900}]


def _png(path, size=(8, 6)):
    Image.new("RGB", size, "white").save(str(path))


def _export(tmp_path, frames=FRAMES, slides=(("sA", "fA"),), skip_png=(), manifest_edit=None):
    d = tmp_path / "export"
    d.mkdir(exist_ok=True)
    rows = []
    for f in frames:
        png = f"{f['id']}.png"
        if f["id"] not in skip_png:
            _png(d / png)
        rows.append({"id": f["id"], "name": f["name"], "x": f["x"], "y": f["y"],
                     "w": f["width"], "h": f["height"], "png": png,
                     "px": {"w": 8, "h": 6}, "scale": 1,
                     "content": content_key(f, [])})
    srows = []
    for sid, fid in slides:
        _png(d / f"slide-{sid}.png")
        srows.append({"id": sid, "frame_id": fid, "png": f"slide-{sid}.png"})
    manifest = {"schema": 1, "scene": "s.excalidraw.md", "scale": 1,
                "frames": rows, "slides": srows}
    if manifest_edit:
        manifest_edit(manifest)
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return str(d)


def _ingest(tmp_path, d, frames=FRAMES, filtered=False, elements=()):
    return ingest_frame_images(d, frames, str(tmp_path / "out"), filtered=filtered,
                               elements=elements)


def test_copies_frame_and_slide_pngs(tmp_path):
    out = _ingest(tmp_path, _export(tmp_path))
    assert out == {"fA": str(tmp_path / "out" / "fA.png"),
                   "fB": str(tmp_path / "out" / "fB.png")}
    assert os.path.exists(out["fA"]) and os.path.exists(out["fB"])
    assert os.path.exists(tmp_path / "out" / "slide-sA.png")


def test_missing_manifest_raises(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FrameImageError, match="manifest"):
        _ingest(tmp_path, str(tmp_path / "empty"))


def test_bad_json_and_wrong_schema_raise(tmp_path):
    d = _export(tmp_path)
    with open(os.path.join(d, "manifest.json"), "w") as f:
        f.write("{not json")
    with pytest.raises(FrameImageError, match="manifest"):
        _ingest(tmp_path, d)
    d2 = _export(tmp_path, manifest_edit=lambda m: m.update(schema=2))
    with pytest.raises(FrameImageError, match="schema"):
        _ingest(tmp_path, d2)


def test_stale_bounds_raise_and_message_says_re_export(tmp_path):
    moved = [dict(FRAMES[0], y=40), FRAMES[1]]
    with pytest.raises(FrameImageError, match="re-export") as exc:
        _ingest(tmp_path, _export(tmp_path), frames=moved)
    assert "fA" in str(exc.value)


def test_bounds_within_tolerance_pass(tmp_path):
    near = [dict(FRAMES[0], x=0.6, width=400.9), FRAMES[1]]
    assert set(_ingest(tmp_path, _export(tmp_path), frames=near)) == {"fA", "fB"}


def test_missing_frame_in_manifest_raises(tmp_path):
    d = _export(tmp_path, frames=FRAMES[:1], slides=())
    with pytest.raises(FrameImageError, match="fB"):
        _ingest(tmp_path, d)


def test_missing_png_file_raises(tmp_path):
    d = _export(tmp_path, skip_png=("fB",))
    with pytest.raises(FrameImageError, match="fB"):
        _ingest(tmp_path, d)


def test_extra_manifest_frame_raises_unless_filtered(tmp_path):
    d = _export(tmp_path)
    with pytest.raises(FrameImageError, match="fB"):
        _ingest(tmp_path, d, frames=FRAMES[:1])
    assert list(_ingest(tmp_path, d, frames=FRAMES[:1], filtered=True)) == ["fA"]


def test_filtered_run_requires_and_copies_only_listed_frames(tmp_path):
    d = _export(tmp_path, slides=(("sA", "fA"), ("sB", "fB")))
    out = _ingest(tmp_path, d, frames=FRAMES[1:], filtered=True)
    assert list(out) == ["fB"]
    assert os.path.exists(tmp_path / "out" / "slide-sB.png")
    assert not os.path.exists(tmp_path / "out" / "fA.png")
    assert not os.path.exists(tmp_path / "out" / "slide-sA.png")


def test_slide_less_frame_has_no_slide_png(tmp_path):
    out = _ingest(tmp_path, _export(tmp_path, slides=()))
    assert set(out) == {"fA", "fB"}
    assert not [n for n in os.listdir(tmp_path / "out") if n.startswith("slide-")]


def _inside(id, version=1, x=10, y=10, **extra):
    return dict({"id": id, "type": "freedraw", "x": x, "y": y, "width": 20, "height": 20,
                 "version": version}, **extra)


def test_content_key_known_vector_matches_the_vault_script():
    frame = {"id": "f", "x": 0, "y": 0, "width": 100, "height": 100}
    els = [_inside("b", 1), _inside("a", 2)]
    assert content_key(frame, els) == "54a9a1f1"


def test_content_key_ignores_deleted_frames_and_elements_outside():
    frame = {"id": "f", "x": 0, "y": 0, "width": 100, "height": 100}
    base = content_key(frame, [_inside("a", 2)])
    extra = [_inside("a", 2), _inside("gone", 1, isDeleted=True), _inside("far", 1, x=900),
             {"id": "fr", "type": "frame", "x": 0, "y": 0, "width": 50, "height": 50, "version": 3}]
    assert content_key(frame, extra) == base
    assert content_key(frame, [_inside("a", 3)]) != base


def test_new_ink_in_an_unchanged_frame_is_stale(tmp_path):
    with pytest.raises(FrameImageError, match="re-export") as exc:
        _ingest(tmp_path, _export(tmp_path), elements=[_inside("k1", 1, x=100, y=100)])
    assert "fA" in str(exc.value) and "changed" in str(exc.value)


def test_manifest_row_without_content_key_is_stale(tmp_path):
    d = _export(tmp_path, manifest_edit=lambda m: m["frames"][0].pop("content"))
    with pytest.raises(FrameImageError, match="re-export"):
        _ingest(tmp_path, d)


@pytest.mark.parametrize("edit", [
    lambda m: m["frames"][0].pop("id"),
    lambda m: m["frames"][0].update(png=None),
    lambda m: m.update(frames={}),
    lambda m: m.update(frames=["fA"]),
    lambda m: m["slides"][0].pop("png"),
    lambda m: m.update(slides="x"),
])
def test_malformed_manifest_rows_raise_frame_image_error(tmp_path, edit):
    with pytest.raises(FrameImageError, match="re-export"):
        _ingest(tmp_path, _export(tmp_path, manifest_edit=edit))


def test_truncated_png_raises(tmp_path):
    d = _export(tmp_path)
    open(os.path.join(d, "fB.png"), "wb").close()
    with pytest.raises(FrameImageError, match="fB"):
        _ingest(tmp_path, d)


def test_png_size_must_match_manifest_within_one_pixel(tmp_path):
    def edit(m):
        m["frames"][0]["px"] = {"w": 9, "h": 7}      # file is 8x6: within 1 px
        m["frames"][1]["px"] = {"w": 80, "h": 60}    # file is 8x6: far off
    with pytest.raises(FrameImageError, match="fB"):
        _ingest(tmp_path, _export(tmp_path, manifest_edit=edit))
    ok = _export(tmp_path, manifest_edit=lambda m: m["frames"][0].update(px={"w": 9, "h": 7}))
    assert "fA" in _ingest(tmp_path, ok)
