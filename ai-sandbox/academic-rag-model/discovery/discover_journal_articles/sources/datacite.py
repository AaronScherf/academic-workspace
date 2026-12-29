"""
datacite.py
The DataCite source: authors, then topics, through GET /dois with cursor
paging. It holds DOIs of repositories, so most hits are reports, preprints
and theses. Datasets and software are not asked for.
"""
from __future__ import annotations

import re
import time
from collections.abc import Iterator

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.http_utils import fetch_with_retries
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources.registry_common import names_match, plain_text

_DOIS_URL = "https://api.datacite.org/dois"
_TYPES = "journal-article,conference-paper,preprint,report,text,book,book-chapter,dissertation"
# resourceTypeGeneral of an answer; "Text" is what repositories use for working papers.
_KINDS = {
    "journalarticle": "journal_article", "conferencepaper": "journal_article", "preprint": "working_paper",
    "text": "working_paper",
}
# The limit is 500 requests in 5 minutes without a contact address, 1000 with one.
_PAUSE_SECONDS = 0.7


class DataCiteAdapter:
    name = "datacite"
    supports = frozenset({"topic", "author"})
    returns_abstracts = True
    has_citation_graph = False

    def __init__(self, mailto: str | None):
        self.mailto = mailto
        self._requested = False

    def search(self, query: Query, batch_size: int) -> Iterator[Candidate]:
        for name in query.authors:
            words = _words(name)
            if not words:
                continue
            for candidate in self._dois(f"creators.name:({' AND '.join(words)})", name, batch_size):
                if names_match(name, candidate.authors):
                    yield candidate
        for keywords in query.topics:
            words = _words(keywords)
            if words:
                # Lower-cased, so a keyword "OR" or "NOT" is not read as an operator.
                yield from self._dois(" ".join(words).lower(), keywords, batch_size)

    def _dois(self, query_string: str, query_label: str, batch_size: int) -> Iterator[Candidate]:
        url = _DOIS_URL
        params = {"query": query_string, "resource-type-id": _TYPES, "page[size]": batch_size, "page[cursor]": 1}
        if self.mailto:
            params["mailto"] = self.mailto
        while url:
            if self._requested:
                time.sleep(_PAUSE_SECONDS)
            self._requested = True
            answer = fetch_with_retries("GET", url, **({"params": params} if params else {})).json()
            records = answer.get("data") or []
            for record in records:
                candidate = _candidate(record.get("attributes") or {}, query_label)
                if candidate is not None:
                    yield candidate
            url = (answer.get("links") or {}).get("next") if records else None
            if url and not url.startswith(_DOIS_URL):
                url = None
            params = None  # links.next carries them


def _words(text: str) -> list[str]:
    """The words of `text`, without anything the query string syntax would read as an operator."""
    return re.findall(r"[\w'-]*\w", text)


def _name(creator: dict) -> str:
    if creator.get("givenName") and creator.get("familyName"):
        return plain_text(f"{creator['givenName']} {creator['familyName']}")
    name = plain_text(creator.get("name"))
    last, comma, first = name.partition(", ")
    if comma and creator.get("nameType") != "Organizational":
        return f"{first} {last}"
    return name


def _candidate(attributes: dict, query_label: str) -> Candidate | None:
    doi = (attributes.get("doi") or "").lower()
    title = plain_text(next((t.get("title") for t in attributes.get("titles") or [] if t.get("title")), ""))
    if not (doi and title):
        return None
    authors = [_name(c) for c in attributes.get("creators") or []]
    abstract = plain_text(next((d.get("description") for d in attributes.get("descriptions") or []
                                if d.get("descriptionType") == "Abstract"), ""))
    publisher = attributes.get("publisher")
    resource_type = ((attributes.get("types") or {}).get("resourceTypeGeneral") or "").lower()
    return Candidate(
        title=title, authors=[a for a in authors if a], year=attributes.get("publicationYear"),
        abstract=abstract or None, doi=doi, urls=[attributes["url"]] if attributes.get("url") else [],
        source="datacite", source_id=doi,
        issuer=publisher.get("name") if isinstance(publisher, dict) else publisher,
        kind=_KINDS.get(resource_type, "report"), query_label=query_label,
    )
