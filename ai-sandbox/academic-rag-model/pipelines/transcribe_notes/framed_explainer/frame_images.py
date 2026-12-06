# pipelines/transcribe_notes/framed_explainer/frame_images.py
"""Ingest the in-vault frame image export (Export Frame Images script).

The export folder holds <frame id>.png per frame, slide-<slide id>.png per slide
and manifest.json. Everything is checked against the scene's current frames so a
stale export is refused instead of fed to the agent."""
from __future__ import annotations

import json
import os
import shutil

from PIL import Image

BOUNDS_TOLERANCE = 1.0
SCHEMA = 1


class FrameImageError(ValueError):
    """The frame image export is missing, malformed or out of date."""


def _fnv1a(text: str) -> str:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def content_key(frame: dict, elements) -> str:
    """Fingerprint of what a frame shows: id:version of every live non-frame element
    whose centre lies in the frame. Must match contentKey() in Export Frame Images.md."""
    x0, y0 = frame["x"], frame["y"]
    x1, y1 = x0 + frame["width"], y0 + frame["height"]
    keys = []
    for e in elements:
        if e.get("isDeleted") or e.get("type") == "frame":
            continue
        cx, cy = e["x"] + e["width"] / 2, e["y"] + e["height"] / 2
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            keys.append(f"{e['id']}:{e.get('version', 1)}")
    return _fnv1a(chr(10).join(sorted(keys)))


def _label(frame: dict) -> str:
    name = frame.get("name")
    return f"{frame['id']} ({name})" if name else frame["id"]


def _load_manifest(images_dir: str) -> dict:
    path = os.path.join(images_dir, "manifest.json")
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            manifest = json.load(f)
    except FileNotFoundError:
        raise FrameImageError(f"no manifest.json in {images_dir}; run Export Frame Images")
    except (OSError, ValueError) as exc:
        raise FrameImageError(f"manifest.json unreadable: {exc}")
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise FrameImageError(f"manifest.json has an unsupported schema "
                              f"(expected {SCHEMA}); re-export with Export Frame Images")
    return manifest


def _is_str(v) -> bool:
    return isinstance(v, str) and bool(v)


def _check_structure(manifest: dict) -> None:
    frames, slides = manifest.get("frames"), manifest.get("slides")
    ok = isinstance(frames, list) and isinstance(slides, list)
    ok = ok and all(isinstance(r, dict) and _is_str(r.get("id")) and _is_str(r.get("png"))
                    and isinstance(r.get("px"), dict) for r in frames)
    ok = ok and all(isinstance(r, dict) and _is_str(r.get("id")) and _is_str(r.get("png"))
                    and _is_str(r.get("frame_id")) for r in slides)
    if not ok:
        raise FrameImageError("manifest.json has malformed frame or slide rows; "
                              "re-export with Export Frame Images")


def _check_png(path: str, name: str, px: dict | None = None) -> None:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            size = im.size
    except Exception as exc:
        raise FrameImageError(f"{name} is not a readable PNG ({exc.__class__.__name__}); "
                              f"re-export with Export Frame Images")
    if px is not None:
        w, h = px.get("w"), px.get("h")
        if not (isinstance(w, (int, float)) and isinstance(h, (int, float))
                and abs(size[0] - w) <= 1 and abs(size[1] - h) <= 1):
            raise FrameImageError(f"{name} is {size[0]}x{size[1]} px but the manifest says "
                                  f"{w}x{h}; re-export with Export Frame Images")


def _bounds_match(row: dict, frame: dict) -> bool:
    pairs = ((row.get("x"), frame["x"]), (row.get("y"), frame["y"]),
             (row.get("w"), frame["width"]), (row.get("h"), frame["height"]))
    return all(isinstance(a, (int, float)) and abs(a - b) <= BOUNDS_TOLERANCE
               for a, b in pairs)


def ingest_frame_images(images_dir: str, frames: list[dict], out_dir: str, *,
                        filtered: bool, elements) -> dict[str, str]:
    """Validate the export against ``frames`` and copy its PNGs into ``out_dir``.

    Returns {frame_id: copied frame png path}. Slide originals go to
    ``slide-<slide id>.png``. ``filtered`` means ``frames`` is a subset on purpose,
    so manifest frames outside it are not an error."""
    manifest = _load_manifest(images_dir)
    _check_structure(manifest)
    rows = {r["id"]: r for r in manifest.get("frames", [])}
    wanted = {f["id"] for f in frames}
    to_copy: dict[str, str] = {}
    for frame in frames:
        row = rows.get(frame["id"])
        if row is None:
            raise FrameImageError(f"frame {_label(frame)} is not in the export; "
                                  f"re-export with Export Frame Images")
        if not _bounds_match(row, frame):
            raise FrameImageError(f"frame {_label(frame)} moved or resized since the "
                                  f"export; re-export with Export Frame Images")
        if row.get("content") != content_key(frame, elements):
            raise FrameImageError(f"frame {_label(frame)} changed since the export (ink or "
                                  f"slide added, edited or removed); re-export with "
                                  f"Export Frame Images")
        src = os.path.join(images_dir, row["png"])
        if not os.path.isfile(src):
            raise FrameImageError(f"frame {_label(frame)}: image {row['png']} is missing "
                                  f"from the export; re-export with Export Frame Images")
        _check_png(src, f"frame {_label(frame)} image {row['png']}", row["px"])
        to_copy[frame["id"]] = src
    if not filtered:
        extra = sorted(set(rows) - wanted)
        if extra:
            raise FrameImageError(f"export has frames not in the scene ({', '.join(extra)}); "
                                  f"re-export with Export Frame Images")
    slide_copies = []
    for s in manifest.get("slides", []):
        if s.get("frame_id") not in wanted:
            continue
        src = os.path.join(images_dir, s["png"])
        if not os.path.isfile(src):
            raise FrameImageError(f"slide image {s['png']} is missing from the export; "
                                  f"re-export with Export Frame Images")
        _check_png(src, f"slide image {s['png']}")
        slide_copies.append((src, os.path.join(out_dir, f"slide-{s['id']}.png")))
    os.makedirs(out_dir, exist_ok=True)
    result: dict[str, str] = {}
    for fid, src in to_copy.items():
        dst = os.path.join(out_dir, f"{fid}.png")
        shutil.copyfile(src, dst)
        result[fid] = dst
    for src, dst in slide_copies:
        shutil.copyfile(src, dst)
    return result
