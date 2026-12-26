"""
metadata_sidecar.py
Per spec S3: a <paper>.meta.json sidecar carrying OpenAlex bibliographic
data forward for Zotero sync and dedup, deliberately separate from
convert_journal_articles.py's own frontmatter schema (routing/model/tags),
which this subproject never touches.
"""
from __future__ import annotations

from pathlib import Path

from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work


def sidecar_path(pdf_path) -> Path:
    return Path(pdf_path).with_suffix(".meta.json")


def write_sidecar(pdf_path, work: Work | Candidate, relevance_score: float | None, source_tier: str | None,
                  projects: list[str] | None = None, reference_note: str | None = None,
                  topic_match_score: float | None = None) -> None:
    data = {
        "title": work.title,
        "authors": work.authors,
        "year": work.year,
        "doi": work.doi,
        "openalex_id": work.openalex_id,
        "concepts": work.concepts,
        "topics": [{"id": t.id, "display_name": t.display_name, "score": t.score} for t in work.topics],
        "source_tier": source_tier,
        "relevance_score": relevance_score,
        "page_count": work.page_count,
    }
    # Only a Candidate has these; an empty one is left out.
    for name in ("source", "source_id", "kind", "issuer"):
        value = getattr(work, name, None)
        if value:
            data[name] = value
    if topic_match_score is not None:
        data["topic_match_score"] = topic_match_score
    from discovery.discover_journal_articles.projects import folder_project, merge_projects

    slug = folder_project(pdf_path)  # a paper written into a project folder belongs to that project
    projects = merge_projects(projects, [slug] if slug else [])
    if projects:
        data["projects"] = list(projects)
    if reference_note:
        data["reference_check_note"] = reference_note
    write_json_atomic(sidecar_path(pdf_path), data)
