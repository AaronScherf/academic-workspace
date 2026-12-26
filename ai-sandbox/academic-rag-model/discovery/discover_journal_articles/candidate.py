"""
candidate.py
Candidate: one possible document from any discovery source. Attribute names
match discovery.Work, so the access, sidecar, routing and citation code
accepts either.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from discovery.discover_journal_articles.discovery import Topic, Work


@dataclass
class Candidate:
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    abstract: str | None = None
    doi: str | None = None
    openalex_id: str | None = None
    urls: list[str] = field(default_factory=list)
    source: str = ""
    source_id: str | None = None
    issuer: str | None = None
    issuer_doc_id: str | None = None
    kind: str = "journal_article"
    oa_url: str | None = None
    is_oa: bool = False
    arxiv_id: str | None = None
    page_count: int | None = None
    concepts: list[str] = field(default_factory=list)
    topics: list[Topic] = field(default_factory=list)
    query_label: str | None = None
    found_at: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Candidate:
        data = dict(d)
        data["topics"] = [Topic(**t) for t in data.get("topics") or []]
        return cls(**data)

    @classmethod
    def from_work(cls, work: Work, query_label: str | None = None) -> Candidate:
        return cls(
            title=work.title,
            authors=list(work.authors),
            year=work.year,
            abstract=work.abstract,
            doi=work.doi,
            openalex_id=work.openalex_id,
            source="openalex",
            source_id=work.openalex_id,
            oa_url=work.oa_url,
            is_oa=work.is_oa,
            arxiv_id=work.arxiv_id,
            page_count=work.page_count,
            concepts=list(work.concepts),
            topics=list(work.topics),
            query_label=query_label,
        )
