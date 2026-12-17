"""Carries the discovery sidecar's OpenAlex identity onto a paper's index card (spec section 7)."""
from __future__ import annotations

import json
from pathlib import Path

import os

from core.indexer.index_card import PUBLICATION_KINDS, compute_file_id, find_card_by_file_id, set_card_fields
from core.indexer.research_profile import set_research_profile


def _sidecar(pdf_path) -> Path:
    # Same rule as discovery's metadata_sidecar.sidecar_path (a test pins them equal); kept local so the
    # converter does not import the discovery package at runtime.
    return Path(pdf_path).with_suffix(".meta.json")


def identity_fields(pdf_path) -> dict | None:
    """Card fields from the paper's discovery sidecar, or None when there is nothing usable (no sidecar,
    unreadable or malformed JSON, or no identity keys). Never raises."""
    try:
        data = json.loads(_sidecar(pdf_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    topics = [t for t in (data.get("topics") or []) if isinstance(t, dict) and t.get("id")]
    fields = {
        "openalex_id": data.get("openalex_id"), "doi": data.get("doi"),
        "publication_year": data.get("year"), "openalex_topics": topics or None,
        "publication_kind": data.get("kind") if data.get("kind") in PUBLICATION_KINDS else None,
    }
    fields = {k: v for k, v in fields.items() if v is not None}
    return fields or None


def sidecar_projects(pdf_path) -> list[str]:
    """Project slugs in the paper's sidecar (see discovery projects.py); [] when none or unreadable."""
    try:
        data = json.loads(_sidecar(pdf_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    projects = data.get("projects") if isinstance(data, dict) else None
    return [p for p in projects if isinstance(p, str) and p] if isinstance(projects, list) else []


def _stamp_projects(pdf_path, index_root) -> bool:
    """Adds the sidecar's project slugs to the card's research_profile.projects (never removes any)."""
    slugs = sidecar_projects(pdf_path)
    if not slugs:
        return False
    found = find_card_by_file_id(str(index_root), compute_file_id(str(pdf_path)))
    if found is None:
        return False
    have = list((found[1].get("research_profile") or {}).get("projects") or [])
    merged = have + [s for s in slugs if s not in have]
    return set_research_profile(str(index_root), found[1]["file_id"], {"projects": merged})


def attach_identity(pdf_path, index_root) -> bool:
    """Stamps the sidecar's identity onto this PDF's index card. False when there is no sidecar or no card yet."""
    projects_stamped = _stamp_projects(pdf_path, index_root)
    fields = identity_fields(pdf_path) or {}
    if "publication_kind" not in fields:
        from pipelines.convert_journal_articles import oversize

        rel = os.path.relpath(str(pdf_path), str(index_root)).replace(os.sep, "/")
        if oversize.choice_for(str(index_root), rel) == "report":  # the owner called this long PDF a report
            fields["publication_kind"] = "report"
    if not fields:
        return projects_stamped
    return set_card_fields(str(index_root), compute_file_id(str(pdf_path)), fields) or projects_stamped
