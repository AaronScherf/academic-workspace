"""
crossref.py
The Crossref source: authors, then topics, through GET /works with cursor
paging. Abstracts are only there when the publisher deposited one, and may be
under its copyright.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterator

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.http_utils import fetch_with_retries
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources.registry_common import names_match, plain_text

_WORKS_URL = "https://api.crossref.org/works"
# Record types that are documents; the others are skipped.
_KINDS = {
    "journal-article": "journal_article", "proceedings-article": "journal_article",
    "posted-content": "working_paper", "report": "report", "book": "report", "monograph": "report",
    "book-chapter": "report", "dissertation": "report",
}
# Asked for too, so that pages are not filled with the tables and figures Crossref also registers.
_TYPE_FILTER = ",".join(f"type:{name}" for name in _KINDS)
_HEADING_RE = re.compile(r"<jats:title>\s*abstract\s*</jats:title>", re.IGNORECASE)
# Seconds between pages: Crossref allows 1 search a second without a contact address and 3 with one.
_PAUSE_PUBLIC, _PAUSE_POLITE = 1.0, 0.4
# An author search is fuzzy and runs on into other people's records, which the run's ceilings never see.
_MAX_PAGES_WITHOUT_MATCH = 3


class CrossrefAdapter:
    name = "crossref"
    supports = frozenset({"topic", "author"})
    returns_abstracts = True
    has_citation_graph = False

    def __init__(self, mailto: str | None):
        self.mailto = mailto
        self._requested = False

    def search(self, query: Query, batch_size: int) -> Iterator[Candidate]:
        for name in query.authors:
            yield from self._works("query.author", name, batch_size,
                                   keep=lambda c, name=name: names_match(name, c.authors))
        for keywords in query.topics:
            yield from self._works("query", keywords, batch_size)

    def _works(self, parameter: str, value: str, batch_size: int,
               keep: Callable[[Candidate], bool] = lambda candidate: True) -> Iterator[Candidate]:
        cursor, empty_pages = "*", 0
        while True:
            params = {parameter: value, "rows": batch_size, "cursor": cursor, "filter": _TYPE_FILTER,
                      "sort": "relevance", "order": "desc"}
            if self.mailto:
                params["mailto"] = self.mailto
            if self._requested:
                time.sleep(_PAUSE_POLITE if self.mailto else _PAUSE_PUBLIC)
            self._requested = True
            message = fetch_with_retries("GET", _WORKS_URL, params=params).json().get("message") or {}
            items = message.get("items") or []
            kept = [c for c in (_candidate(item, value) for item in items) if c is not None and keep(c)]
            yield from kept
            empty_pages = 0 if kept else empty_pages + 1
            cursor = message.get("next-cursor")
            if len(items) < batch_size or not cursor or empty_pages >= _MAX_PAGES_WITHOUT_MATCH:
                return


def _candidate(item: dict, query_label: str) -> Candidate | None:
    kind = _KINDS.get(item.get("type") or "")
    doi = (item.get("DOI") or "").lower()
    title = plain_text((item.get("title") or [""])[0])
    if not (kind and doi and title):
        return None
    authors = [
        plain_text(" ".join(p for p in (a.get("given"), a.get("family")) if p) or a.get("name"))
        for a in item.get("author") or []
    ]
    date = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
    abstract = plain_text(_HEADING_RE.sub(" ", item.get("abstract") or ""))
    return Candidate(
        title=title, authors=[a for a in authors if a], year=date[0] if date else None,
        abstract=abstract or None, doi=doi, urls=[item["URL"]] if item.get("URL") else [],
        source="crossref", source_id=doi, issuer=item.get("publisher"), kind=kind, query_label=query_label,
    )
