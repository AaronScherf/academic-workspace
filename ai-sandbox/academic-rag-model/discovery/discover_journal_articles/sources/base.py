"""
base.py
What a discovery source has to offer for search_all (sources/__init__.py)
to run a Query against it.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.query import Query


class SourceAdapter(Protocol):
    name: str
    supports: frozenset[str]  # any of "topic", "author", "seed"
    returns_abstracts: bool
    has_citation_graph: bool

    def search(self, query: Query, batch_size: int) -> Iterator[Candidate]:
        """Lazily yields candidates for the query parts named in `supports`."""
        ...
