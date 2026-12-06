# pipelines/transcribe_notes/framed_explainer/collect.py
"""Collector: read one scene (read-only), stage a task card, facts.json, frame
rasters and course context under .agent_work/<run>/<scene-slug>/ for the agent."""
from __future__ import annotations

import hashlib
from collections import Counter
import json
import os
from dataclasses import dataclass
from typing import Literal

from pipelines.transcribe_notes.agent_work import (
    ManifestEntry, doc_slug_for, doc_work_dir, load_manifest, render_worklist, save_manifest)
from pipelines.transcribe_notes.framed_explainer.course_context import build_course_context
from pipelines.transcribe_notes.framed_explainer.identity import input_fingerprint
from pipelines.transcribe_notes.framed_explainer.bands import assign_strokes
from pipelines.transcribe_notes.framed_explainer.ink import Bounds, box_gap, cluster_ink, merge_fragments
from pipelines.transcribe_notes.framed_explainer.frame_images import ingest_frame_images
from pipelines.transcribe_notes.framed_explainer.rasters import rasterize_frame_pdf
from pipelines.transcribe_notes.framed_explainer.review import load_declined
from pipelines.transcribe_notes.framed_explainer.scene import classify, load_scene

PROMPT_VERSION = "explainer-v1"
LETTER_LONG_IN = 11.0       # a layout page is a landscape US-letter page: frame width = 11 in
WORD_AREA_IN2 = 0.12        # printed area per explanation word; mirrors layout-lib.js WORD_AREA_IN2


def explanation_budget(frame: dict | None) -> dict | None:
    """Words that fit the frame's planned card slot, or None when the frame has no slot."""
    slot = ((frame or {}).get("customData") or {}).get("layoutSlot")
    if not slot or not frame.get("width"):
        return None
    inches = LETTER_LONG_IN / frame["width"]
    words = slot["w"] * slot["h"] * inches * inches / WORD_AREA_IN2
    return {"max_words": int(words * 0.9), "min_words": max(40, int(words * 0.5))}
_RUNBOOK = os.path.join(os.path.dirname(__file__), "runbook.md")

Eligibility = Literal["eligible", "ambiguous_match", "missing_asset", "clipped_ink",
                      "existing_card", "needs_review", "declined"]


@dataclass
class Target:
    frame_id: str | None
    slide_id: str | None
    eligibility: Eligibility
    fingerprint: str
    region_id: str | None = None


@dataclass
class CollectResult:
    run_dir: str
    facts_path: str
    task_path: str
    status: Literal["staged", "nothing_to_do", "already_staged"]
    targets: list[Target]


def _b(e: dict) -> Bounds:
    return Bounds(e["x"], e["y"], e["width"], e["height"])


def _inside(inner: Bounds, outer: Bounds) -> bool:
    return (inner.x >= outer.x and inner.y >= outer.y
            and inner.right <= outer.right and inner.bottom <= outer.bottom)


def _frame_for(slide_box: Bounds, frames: list[dict]) -> dict | None:
    for f in sorted(frames, key=lambda f: f["id"]):
        if _inside(slide_box, _b(f)):
            return f
    return None


def _box_json(b: Bounds) -> dict:
    return {"x": b.x, "y": b.y, "w": b.w, "h": b.h}


def _laid_out(frames: list[dict]) -> bool:
    return any((f.get("customData") or {}).get(k) for f in frames
               for k in ("layoutSlot", "layoutSlotNone", "layoutCreated", "splitOf"))


def _centre_in(e: dict, frame: dict | None) -> bool:
    if frame is None:
        return False
    cx, cy = e["x"] + e["width"] / 2, e["y"] + e["height"] / 2
    return (frame["x"] <= cx <= frame["x"] + frame["width"]
            and frame["y"] <= cy <= frame["y"] + frame["height"])


def _continuation_frames(frames: list[dict]) -> list[dict]:
    ids = {f["id"] for f in frames}
    return sorted((f for f in frames if (f.get("customData") or {}).get("splitOf") in ids),
                  key=lambda f: ((f["customData"].get("part") or 0), f["id"]))


def _groups(frames: list[dict], slide_rows: list[dict]) -> list[dict]:
    """Ink-only continuation frames, listed with the slide frame they were split from."""
    pieces: dict[str, list[str]] = {}
    for f in sorted(frames, key=lambda f: ((f.get("customData") or {}).get("part") or 0, f["id"])):
        parent = (f.get("customData") or {}).get("splitOf")
        if parent:
            pieces.setdefault(parent, []).append(f["id"])
    slide_of = {s["frame_id"]: s["id"] for s in slide_rows}
    return [{"parent_frame_id": p, "slide_id": slide_of.get(p), "continuation_frame_ids": ids}
            for p, ids in sorted(pieces.items())]


def collect(scene_path: str, hub_root: str, run_id: str, frame_pdf: str | None = None,
            frames: list[str] | None = None,
            frame_images: str | None = None) -> CollectResult:
    scene = load_scene(scene_path)
    c = classify(scene)
    if not c.slides and not c.ink:
        return CollectResult("", "", "", "nothing_to_do", [])

    rel = os.path.relpath(os.path.abspath(scene_path), os.path.abspath(hub_root))
    slug = doc_slug_for(scene_path, hashlib.sha1(
        rel.replace(os.sep, "/").encode("utf-8")).hexdigest())
    run_dir = doc_work_dir(hub_root, run_id, slug)
    context = build_course_context(scene_path, hub_root)
    declined = load_declined(hub_root, slug)
    regions = merge_fragments(cluster_ink(c.ink))
    mode = "slides" if c.slides else "ink_only"
    wanted = set(frames) if frames else None

    ink_by_id = {e["id"]: e for e in c.ink}
    banded = assign_strokes(c.slides, c.ink)          # band rule, same as the framer
    by_slide = {sid: list(ids) for sid, ids in banded.by_slide.items()}
    cont_frames = _continuation_frames(c.frames)
    if _laid_out(c.frames):         # Lay Out Pages frames hold the ink: the frame decides, not the band
        by_slide = {s["id"]: [e["id"] for e in c.ink if _centre_in(e, _frame_for(_b(s), c.frames))]
                    for s in c.slides if _frame_for(_b(s), c.frames)}
    slide_of = {i: sid for sid, ids in by_slide.items() for i in ids}
    slide_rows, targets = [], []
    for s in sorted(c.slides, key=lambda e: (e["y"], e["x"], e["id"])):
        frame = _frame_for(_b(s), c.frames)
        fid = frame["id"] if frame else None
        link = scene.registry.get(s.get("fileId"), "")
        existing = [x["id"] for x in c.explanations
                    if frame and (x.get("frameId") == fid or _inside(_b(x), _b(frame)))]
        near_ink = [ink_by_id[i] for i in by_slide.get(s["id"], [])]
        if wanted is not None and fid not in wanted:
            continue
        fp = input_fingerprint(s.get("fileId"), near_ink, fid, PROMPT_VERSION, context.version)
        current_card = any(x.get("customData", {}).get("autoExplainKey", "").endswith("|" + s["id"])
                           and x["customData"].get("autoExplainFingerprint") == fp
                           for x in c.cards if fid and x.get("frameId") == fid)
        if not link:
            elig: Eligibility = "missing_asset"
        elif fid is None:
            elig = "needs_review"
        elif existing or current_card:
            elig = "existing_card"
        else:
            elig = "eligible"
        if declined.get(s["id"]) == fp:
            elig = "declined"
        slide_rows.append({"id": s["id"], "file_id": s.get("fileId"), "link": link,
                           "frame_id": fid, "box": _box_json(_b(s)),
                           "explanation_budget": explanation_budget(frame),
                           "ink_stroke_ids": sorted(by_slide.get(s["id"], [])),
                           "existing_explanation_ids": sorted(existing)})
        targets.append(Target(fid, s["id"], elig, fp))

    cont_rows = []
    for f in cont_frames:
        members = [e for e in c.ink if _centre_in(e, f)]
        if not members:
            continue
        parent = f["customData"]["splitOf"]
        key = "cont:" + f["id"]
        fp = input_fingerprint(None, members, f["id"], PROMPT_VERSION, context.version)
        done = any(x.get("customData", {}).get("autoExplainKey", "").endswith("|" + key)
                   and x["customData"].get("autoExplainFingerprint") == fp
                   for x in c.cards if x.get("frameId") == f["id"])
        elig: Eligibility = "declined" if declined.get(key) == fp else (
            "existing_card" if done else "eligible")
        cont_rows.append({"frame_id": f["id"], "parent_frame_id": parent,
                          "parent_slide_id": next((s["id"] for s in slide_rows if s["frame_id"] == parent), None),
                          "part": f["customData"].get("part"),
                          "stroke_ids": sorted(e["id"] for e in members),
                          "explanation_budget": explanation_budget(f)})
        targets.append(Target(f["id"], None, elig, fp, key))

    region_rows = []
    for r in regions:
        near = sorted(((box_gap(r.bounds, _b(s)), s["id"]) for s in c.slides))[:2]
        votes = Counter(slide_of[i] for i in r.stroke_ids if i in slide_of)
        region_rows.append({"region_id": r.region_id, "bounds": _box_json(r.bounds),
                            "stroke_ids": sorted(r.stroke_ids),
                            "band_slide": votes.most_common(1)[0][0] if votes else None,
                            "candidate_slides": [{"id": i, "distance": round(d, 1)}
                                                 for d, i in near]})
        if mode == "ink_only":
            members = [ink_by_id[i] for i in r.stroke_ids]
            rfp = input_fingerprint(None, members, None, PROMPT_VERSION, context.version)
            targets.append(Target(None, None, "declined" if declined.get(r.region_id) == rfp
                                  else "eligible", rfp, r.region_id))

    facts = {
        "schema": 1, "scene": os.path.basename(scene_path), "namespace": slug,
        "scene_sha1": scene.sha1, "mode": mode, "prompt_version": PROMPT_VERSION,
        "context_version": context.version, "slides": slide_rows, "regions": region_rows,
        "frames": [{"id": f["id"], "name": f.get("name"), "box": _box_json(_b(f)),
                    "slot": (f.get("customData") or {}).get("layoutSlot"),
                    "split_of": (f.get("customData") or {}).get("splitOf"),
                    "part": (f.get("customData") or {}).get("part")}
                   for f in sorted(c.frames, key=lambda f: f["id"])],
        "groups": _groups(c.frames, slide_rows),
        "continuations": cont_rows,
        "strokes": [{"id": e["id"], "version": e.get("version", 1), "x": e["x"], "y": e["y"],
                     "created": e.get("created"),
                     "width": e["width"], "height": e["height"]}
                    for e in sorted(c.ink, key=lambda e: e["id"])],
        "targets": [{"frame_id": t.frame_id, "slide_id": t.slide_id, "region_id": t.region_id,
                     "eligibility": t.eligibility, "fingerprint": t.fingerprint}
                    for t in targets],
    }
    facts_text = json.dumps(facts, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    facts_path = os.path.join(run_dir, "facts.json")
    task_path = os.path.join(run_dir, "task.md")
    if os.path.exists(facts_path):
        with open(facts_path, "r", encoding="utf-8", newline="") as f:
            if f.read() == facts_text:
                return CollectResult(run_dir, facts_path, task_path, "already_staged", targets)

    if frame_images:  # validate before anything is written to the run dir
        listed = [f for f in c.frames if wanted is None or f["id"] in wanted]
        ingest_frame_images(frame_images, listed, os.path.join(run_dir, "images"),
                            filtered=wanted is not None, elements=scene.elements)
    os.makedirs(run_dir, exist_ok=True)
    with open(facts_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(facts_text)
    with open(os.path.join(run_dir, "course_context.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(context.text + "\n")
    if frame_pdf:
        listed = [f for f in c.frames if wanted is None or f["id"] in wanted]
        rasterize_frame_pdf(frame_pdf, listed, os.path.join(run_dir, "images"))
    with open(_RUNBOOK, "r", encoding="utf-8") as f:
        runbook = f.read()
    with open(task_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"# Explainer task: {facts['scene']}\n\nRun directory: this folder. "
                f"Read `facts.json`, `course_context.md` and `images/`; write "
                f"`result.json` here.\n\n{runbook}")
    entries = load_manifest(run_dir)
    entries.append(ManifestEntry(task_id=f"task-{len(entries) + 1:04d}", tier="cards",
                                 pages=list(range(1, len(targets) + 1)) or [1],
                                 status="pending"))
    save_manifest(run_dir, entries)
    render_worklist(run_dir, entries)
    return CollectResult(run_dir, facts_path, task_path, "staged", targets)
