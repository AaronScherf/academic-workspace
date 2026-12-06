# pipelines/transcribe_notes/framed_explainer/submit.py
"""Submit: validate and resolve result.json, write result.resolved.json and
state.json, and mark the manifest entry submitted. Never touches the scene."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from pipelines.transcribe_notes.agent_work import load_manifest, render_worklist, save_manifest
from pipelines.transcribe_notes.framed_explainer.identity import State
from pipelines.transcribe_notes.framed_explainer.latex_repair import repair_latex_escapes
from pipelines.transcribe_notes.framed_explainer.results import (
    check_repetition, resolve_result, validate_result)


@dataclass
class SubmitReport:
    counts: dict[str, int]
    needs_review: list[str]
    placement_risks: list[str]
    over_budget: list[str] = field(default_factory=list)


def _load(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _dump(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def submit(run_dir: str) -> SubmitReport:
    facts = _load(os.path.join(run_dir, "facts.json"))
    result = _load(os.path.join(run_dir, "result.json"))
    repair_latex_escapes(result)     # "\frac" written with one backslash in JSON arrives as a form feed
    validate_result(result, facts)
    resolved = resolve_result(result, facts)
    check_repetition(resolved)

    fingerprints = {t["slide_id"] or t["region_id"]: t["fingerprint"] for t in facts["targets"]}
    strokes = {s["id"]: s for s in facts["strokes"]}
    frames = {f["id"]: f["box"] for f in facts["frames"]}
    state: dict[str, dict] = {}
    needs_review: list[str] = []
    over_budget: list[str] = []
    budgets = {s["id"]: s.get("explanation_budget") for s in facts["slides"]}
    risks: list[str] = []
    for s in resolved["slides"]:
        card = s.get("card") or {}
        key = s["slide_id"]
        st = State.needs_review if card.get("status") == "needs_review" else State.validated
        if st is State.needs_review:
            needs_review.append(key)
        state[key] = {"state": st.value, "fingerprint": fingerprints.get(key)}
        budget = budgets.get(key)
        if budget and card.get("status") == "ok" and                 sum(len(p.split()) for p in card.get("paragraphs", [])) > budget["max_words"] * 1.15:
            over_budget.append(key)     # reported, not rejected: the card may overflow its slot
        box = frames.get(s["frame_id"] or "")
        for ink in s["ink"]:
            for i in ink["stroke_ids"]:
                e = strokes[i]
                if box and not (e["x"] >= box["x"] and e["y"] >= box["y"]
                                and e["x"] + e["width"] <= box["x"] + box["w"]
                                and e["y"] + e["height"] <= box["y"] + box["h"]):
                    if key not in risks:
                        risks.append(key)
    for sec in resolved["sections"]:
        card = sec.get("card") or {}
        if card.get("status") == "needs_review":
            needs_review.append(sec["section_id"])
        if card:
            state[sec["section_id"]] = {
                "state": (State.needs_review if card.get("status") == "needs_review"
                          else State.validated).value,
                "fingerprint": fingerprints.get(sec.get("region_id"))}
    for cont in resolved.get("continuations", []):
        card = cont.get("card") or {}
        key = "cont:" + cont["frame_id"]
        st = State.needs_review if card.get("status") == "needs_review" else State.validated
        if st is State.needs_review:
            needs_review.append(key)
        state[key] = {"state": st.value, "fingerprint": resolved["fingerprints"].get(key)}
        budget = next((c["explanation_budget"] for c in facts.get("continuations", [])
                       if c["frame_id"] == cont["frame_id"]), None)
        if budget and card.get("status") == "ok" and                 sum(len(p.split()) for p in card.get("paragraphs", [])) > budget["max_words"] * 1.15:
            over_budget.append(key)
    _dump(os.path.join(run_dir, "result.resolved.json"), resolved)
    _dump(os.path.join(run_dir, "state.json"), state)
    entries = load_manifest(run_dir)
    for e in entries:
        e.status = "submitted"
    if entries:
        save_manifest(run_dir, entries)
        render_worklist(run_dir, entries)
    return SubmitReport(counts=resolved["coverage"], needs_review=needs_review,
                        placement_risks=risks, over_budget=over_budget)
