"""
worldbank.py
The World Bank Documents & Reports source: topics only, through GET /api/v3/wds
with offset paging, limited to publications and research (the rest is project
paperwork) and leaving out briefs. The documentation shows no answer layout; the field shapes here are
those the API returned on 2026-12-29. Non-commercial use only, with attribution:
https://www.worldbank.org/en/about/legal/terms-and-conditions
"""
from __future__ import annotations

import time
from collections.abc import Iterator

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.http_utils import fetch_with_retries
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources.registry_common import plain_text

_SEARCH_URL = "https://search.worldbank.org/api/v3/wds"
_KINDS = {
    "Policy Research Working Paper": "working_paper", "Working Paper": "working_paper",
    "Journal Article": "journal_article",
}
# Two or three page web summaries of a project or study, not the study itself.
_EXCLUDED_DOCTYPES = frozenset({"Brief"})
_PAUSE_SECONDS = 1.0  # no published limit beyond "reasonable request volume"


class WorldBankAdapter:
    name = "worldbank"
    supports = frozenset({"topic"})
    returns_abstracts = True
    has_citation_graph = False

    def __init__(self, mailto: str | None):
        self._requested = False  # the address is taken like the other sources' but never sent

    def search(self, query: Query, batch_size: int) -> Iterator[Candidate]:
        for keywords in query.topics:
            offset = 0
            while True:
                # No field list: asking for fields by name leaves the authors out of the answer.
                params = {"format": "json", "qterm": keywords, "majdocty_exact": "Publications & Research",
                          "rows": batch_size, "os": offset}
                if self._requested:
                    time.sleep(_PAUSE_SECONDS)
                self._requested = True
                answer = fetch_with_retries("GET", _SEARCH_URL, params=params).json()
                records = [v for k, v in (answer.get("documents") or {}).items() if k != "facets"]
                for record in records:
                    candidate = _candidate(record, keywords)
                    if candidate is not None:
                        yield candidate
                offset += batch_size
                if not records or offset >= int(answer.get("total") or 0):
                    break


def _author(name: str) -> str:
    last, comma, first = plain_text(name).partition(", ")
    return f"{first} {last}" if comma else last


def _candidate(record: dict, query_label: str) -> Candidate | None:
    doc_id = str(record.get("id") or "")
    title = plain_text(record.get("display_title"))
    if not (doc_id and title) or record.get("docty") in _EXCLUDED_DOCTYPES:
        return None
    authors = [_author(a.get("author") or "") for a in (record.get("authors") or {}).values()]
    abstract = plain_text((record.get("abstracts") or {}).get("cdata!"))
    dois = (record.get("dois") or "").replace(",", " ").split()
    year = (record.get("docdt") or "")[:4]
    pdf = record.get("pdfurl")
    return Candidate(
        title=title, authors=[a for a in authors if a], year=int(year) if year.isdigit() else None,
        abstract=abstract or None, doi=dois[0].lower() if dois else None,
        urls=[record["url"]] if record.get("url") else [], oa_url=pdf, is_oa=bool(pdf),
        source="worldbank", source_id=doc_id, issuer="World Bank", issuer_doc_id=doc_id,
        kind=_KINDS.get(record.get("docty"), "report"), query_label=query_label,
    )
