"""
Source adapters for journal discovery. search_all runs one Query across
several of them; see base.py for what an adapter provides.
"""
from __future__ import annotations

from collections.abc import Iterator

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.funnel import scrub
from discovery.discover_journal_articles.query import Query
from discovery.discover_journal_articles.sources.base import SourceAdapter


def search_all(query: Query, adapters: list[SourceAdapter], batch_size: int, funnel=None) -> Iterator[Candidate]:
    """Lazily chains every adapter's results. A failing adapter is reported
    and the next one still runs; what it already yielded stands. `funnel`,
    if given, is any object with skipped(source, part) and
    failure(source, reason)."""
    parts = {"author": query.authors, "topic": query.topics, "seed": query.seeds}
    for adapter in adapters:
        if funnel is not None:
            for part, values in parts.items():
                if values and part not in adapter.supports:
                    funnel.skipped(adapter.name, part)
        try:
            yield from adapter.search(query, batch_size)
        except Exception as exc:  # one broken source must not end the run
            reason = scrub(f"{type(exc).__name__}: {exc}")
            print(f"WARNING: source {adapter.name!r} failed: {reason}")
            if funnel is not None:
                funnel.failure(adapter.name, reason)
