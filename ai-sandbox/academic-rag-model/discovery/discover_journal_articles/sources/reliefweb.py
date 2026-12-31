"""
reliefweb.py
The ReliefWeb reports source: topics only, through POST /v2/reports with offset paging. Every request needs
an appname that ReliefWeb has approved (RELIEFWEB_APPNAME in ai-sandbox/.env); the limits are 1,000 entries a
call and 10,000 calls a day (https://apidoc.reliefweb.int/). The field shapes and the filter were checked against
live answers on 2026-12-30. Results are limited to evaluations, assessments and analyses in English; without that,
about a third of a topic search is news releases.

The terms allow personal, non-commercial use, without redistributing or compiling the materials, and they may
belong to their original sources: https://reliefweb.int/terms-conditions. Only the start of a report's text is
kept, as its abstract.
"""
from __future__ import annotations

import os
import time
from collections.abc import Iterator

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.http_utils import fetch_with_retries
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources.registry_common import plain_text

_REPORTS_URL = "https://api.reliefweb.int/v2/reports"
_FIELDS = ["title", "body", "date.original", "date.created", "source.name", "url", "url_alias", "origin",
           "file.url", "file.mimetype"]
_FILTER = {"operator": "AND", "conditions": [
    {"field": "format.name", "operator": "OR", "value": ["Evaluation and Lessons Learned", "Assessment", "Analysis"]},
    {"field": "language.code", "value": "en"},  # the relevance model is English
]}
_ABSTRACT_CHARS = 2000  # relevance scoring reads less than this
_MAX_LIMIT = 1000
_PAUSE_SECONDS = 1.0  # no published rate limit beyond the daily one


class ReliefWebAdapter:
    name = "reliefweb"
    supports = frozenset({"topic"})
    returns_abstracts = True
    has_citation_graph = False

    def __init__(self, mailto: str | None):
        self._requested = False  # the address is taken like the other sources' but never sent

    def search(self, query: Query, batch_size: int) -> Iterator[Candidate]:
        appname = os.environ.get("RELIEFWEB_APPNAME")
        if not appname:
            raise ValueError("RELIEFWEB_APPNAME is not set; ReliefWeb refuses requests without an approved appname")
        limit = min(batch_size, _MAX_LIMIT)
        for keywords in query.topics:
            offset = 0
            while True:
                body = {"query": {"value": keywords}, "filter": _FILTER, "fields": {"include": _FIELDS},
                        "offset": offset, "limit": limit}
                if self._requested:
                    time.sleep(_PAUSE_SECONDS)
                self._requested = True
                answer = fetch_with_retries("POST", _REPORTS_URL, params={"appname": appname}, json=body).json()
                records = answer.get("data") or []
                for record in records:
                    candidate = _candidate(record, keywords)
                    if candidate is not None:
                        yield candidate
                offset += limit
                if not records or offset >= int(answer.get("totalCount") or 0):
                    break


def _candidate(record: dict, query_label: str) -> Candidate | None:
    fields = record.get("fields") or {}
    doc_id = str(record.get("id") or "")
    title = plain_text(fields.get("title"))
    if not (doc_id and title):
        return None
    dates = fields.get("date") or {}
    year = (dates.get("original") or dates.get("created") or "")[:4]
    names = [plain_text(s.get("name")) for s in fields.get("source") or []]
    pdf = next((f.get("url") for f in fields.get("file") or [] if f.get("mimetype") == "application/pdf"), None)
    abstract = plain_text(fields.get("body"))[:_ABSTRACT_CHARS]
    return Candidate(
        title=title, authors=[n for n in names if n], year=int(year) if year.isdigit() else None,
        abstract=abstract or None, urls=[u for u in (fields.get("url_alias") or fields.get("url"),
                                                     fields.get("origin")) if u],
        oa_url=pdf, is_oa=bool(pdf), source="reliefweb", source_id=doc_id, issuer="ReliefWeb",
        issuer_doc_id=doc_id, kind="report", query_label=query_label,
    )
