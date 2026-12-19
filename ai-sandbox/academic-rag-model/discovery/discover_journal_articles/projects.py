"""
projects.py
Project slugs for journal papers. A slug is the name of a folder under independent-research/projects/ (for example
`evidence-map`, `transferability`), the same vocabulary the literature profile uses for `research_profile.projects`
(agent/literature/profile: `project <folder> <slug>`). A paper's sidecar and manifest entry carry `projects: [slug]`;
the converter copies it onto the card's research_profile, so the folder layout command leaves the paper where it is.

A slug that matches no folder is allowed (the profile README also allows "the old folder name", and a project may be
named before its folder exists); `check_slug` says so, and the caller prints it.
"""
from __future__ import annotations

from pathlib import Path


def projects_dir(articles_dir) -> Path:
    """independent-research/projects beside the journal-articles folder (both live under research/)."""
    return Path(articles_dir).resolve().parent / "independent-research" / "projects"


def known_slugs(articles_dir) -> list[str]:
    """Project folders on disk. Worktree copies (`*-wt`) are not projects."""
    root = projects_dir(articles_dir)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.endswith("-wt")
                  and not p.name.startswith("."))


def folder_project(pdf_path) -> str | None:
    """The project slug of a PDF that sits in a listed project folder: the folder's own name, when
    .discovery/project_folders.json lists that folder and independent-research/projects has a project of the same
    name. None otherwise (a project folder named differently from its project is tagged with `--project SLUG`)."""
    from discovery.discover_journal_articles.manifest import load_project_folders

    pdf = Path(pdf_path).resolve()
    articles_dir, folder = pdf.parent.parent, pdf.parent.name
    if folder not in load_project_folders(articles_dir):
        return None
    return folder if folder in known_slugs(articles_dir) else None


def check_slug(articles_dir, slug: str) -> str | None:
    """None when `slug` names a project folder (or no projects folder is present to check against); otherwise a
    warning line listing the known slugs."""
    known = known_slugs(articles_dir)
    if not known or slug in known:
        return None
    return f"WARNING: project {slug!r} is not a folder under {projects_dir(articles_dir)}; known: {', '.join(known)}"


def tag_sidecar(pdf_path, slugs: list[str]) -> bool:
    """Adds `slugs` to the paper's existing sidecar `projects`. False when there is no readable sidecar."""
    import json

    from discovery.discover_journal_articles.atomic_io import write_json_atomic

    side = Path(pdf_path).with_suffix(".meta.json")
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    data["projects"] = merge_projects(data.get("projects"), slugs)
    write_json_atomic(side, data)
    return True


def merge_projects(existing, new) -> list[str]:
    """`existing` plus the `new` slugs, in order, without duplicates."""
    out = list(existing or [])
    out.extend(s for s in (new or []) if s not in out)
    return out
