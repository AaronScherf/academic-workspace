"""
graph.py
What a citation-graph provider offers the chaser. A source adapter that declares
`has_citation_graph` and implements `references` and/or `citations` is one; the
chaser asks each for the directions it supports and logs any it lacks.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Literal, Protocol

from discovery.discover_journal_articles.candidate import Candidate

Direction = Literal["backward", "forward", "both"]


class CitationGraph(Protocol):
    name: str

    def references(self, paper_id: str, limit: int) -> Iterator[Candidate]:
        """The works `paper_id` cites (backward)."""
        ...

    def citations(self, paper_id: str, limit: int) -> Iterator[Candidate]:
        """The works that cite `paper_id` (forward)."""
        ...


def graphs_for(adapters: Sequence, direction: Direction) -> list[tuple[CitationGraph, str]]:
    """(graph, method name) pairs for the adapters that have a citation graph and offer the direction. An adapter
    missing one direction is left out for it; the caller logs the skip."""
    wanted = {"backward": ["references"], "forward": ["citations"], "both": ["references", "citations"]}
    if direction not in wanted:
        raise ValueError(f"unknown direction {direction!r}")
    pairs = []
    for method in wanted[direction]:
        for adapter in adapters:
            if getattr(adapter, "has_citation_graph", False) and callable(getattr(adapter, method, None)):
                pairs.append((adapter, method))
    return pairs


def paper_id_of(candidate: Candidate) -> str | None:
    """The identifier a graph is asked about: the OpenAlex ID, else the DOI."""
    return candidate.openalex_id or candidate.doi or None
