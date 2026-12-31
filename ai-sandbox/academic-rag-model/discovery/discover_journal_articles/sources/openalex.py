"""
openalex.py
The OpenAlex source: authors, then topics, then forward citations of seeds.
All OpenAlex requests go through discovery.py.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from itertools import islice

from discovery.discover_journal_articles import discovery
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.query import Query

_OPENALEX_ID_RE = re.compile(r"(?:https?://openalex\.org/)?W\d+", re.IGNORECASE)
_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", re.IGNORECASE)


class OpenAlexAdapter:
    name = "openalex"
    supports = frozenset({"topic", "author", "seed"})
    returns_abstracts = True
    has_citation_graph = True

    def __init__(self, mailto: str):
        self.mailto = mailto

    def search(self, query: Query, batch_size: int) -> Iterator[Candidate]:
        # One resolve_works call per item, so each candidate can be labelled with what found it.
        for name in query.authors:
            for work in discovery.resolve_works([name], [], self.mailto, batch_size):
                yield Candidate.from_work(work, query_label=name)
        for keywords in query.topics:
            for work in discovery.resolve_works([], [keywords], self.mailto, batch_size):
                yield Candidate.from_work(work, query_label=keywords)
        for seed in query.seeds:
            openalex_id = self._seed_openalex_id(seed)
            if openalex_id is None:
                continue
            for work in discovery.iter_citing_works(openalex_id, self.mailto, batch_size):
                yield Candidate.from_work(work, query_label=seed)

    def _seed_openalex_id(self, seed: str) -> str | None:
        value = seed.strip()
        if _OPENALEX_ID_RE.fullmatch(value):
            return value
        doi = _DOI_PREFIX_RE.sub("", value)
        work = discovery.resolve_work_by_doi(doi, self.mailto)
        if work is None:
            print(f"WARNING: could not resolve seed DOI {doi!r}; skipping.")
            return None
        return work.openalex_id

    def references(self, paper_id: str, limit: int) -> Iterator[Candidate]:
        """The works `paper_id` (an OpenAlex ID or DOI) cites. Nothing if the paper cannot be resolved."""
        openalex_id = self._seed_openalex_id(paper_id)
        if openalex_id is None:
            return
        works = discovery.iter_referenced_works(openalex_id, self.mailto, 50)
        for work in islice(works, limit):
            yield Candidate.from_work(work, query_label=paper_id)

    def citations(self, paper_id: str, limit: int) -> Iterator[Candidate]:
        """The works that cite `paper_id`, the forward half of what `search` does for a seed."""
        openalex_id = self._seed_openalex_id(paper_id)
        if openalex_id is None:
            return
        for work in islice(discovery.iter_citing_works(openalex_id, self.mailto, 50), limit):
            yield Candidate.from_work(work, query_label=paper_id)

