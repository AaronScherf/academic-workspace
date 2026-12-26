"""
relevance.py
Local (sentence-transformers, no Gemini API spend) relevance scoring for
discovery candidates against a user-supplied prompt, plus the two-layer
volume control from spec S1/S3: a similarity threshold as the primary
filter, a numeric ceiling as backstop.

Deliberately does not import indexer.index_card.cosine_similarity even
though an equivalent function exists there -- journal_discovery never
imports from indexer/ (spec S2), and this embedding space is private to
this one scoring step, never compared against anything indexer/ produces
(spec S3, S9).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Iterator

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.funnel import Funnel
from discovery.discover_journal_articles.manifest import canonical_url, manifest_key

_DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalize_title(title: str) -> str:
    """Confirmed real 2026-09-02: the same paper legitimately appears
    under multiple DOIs (an SSRN working-paper revision vs. its journal
    version) -- normalizing catches an exact title match regardless of
    case or punctuation, without the false-positive risk a fuzzy/edit-
    distance match would carry between genuinely different papers."""
    return _NON_ALNUM_RE.sub("", title.lower())


@dataclass
class ScoredWork:
    work: Work
    score: float | None  # None only if neither an abstract nor a title was available to score
    scored_from: str = "abstract"  # "title" flags a weaker, title-only signal


@dataclass
class ScoredCandidate:
    candidate: Candidate | Work
    score: float | None
    scored_from: str = "abstract"  # "title", or "none" when there was nothing to score


def source_of(candidate: Candidate | Work) -> str:
    """A Candidate names its source; a Work from resolve_works came from OpenAlex."""
    return getattr(candidate, "source", "") or "openalex"


def _funnel_key(candidate: Candidate | Work) -> str:
    """manifest_key, or whatever else identifies a candidate that has neither a DOI nor an OpenAlex id."""
    key = manifest_key(candidate)
    if key:
        return key
    if candidate.urls:
        return canonical_url(candidate.urls[0])
    return candidate.issuer_doc_id or candidate.source_id or ""


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def load_relevance_model(model_name: str = _DEFAULT_MODEL_NAME):
    """Import is local to this function (not module-level) so importing
    journal_discovery.relevance never requires sentence-transformers to be
    installed unless this is actually called -- matches common/gemini_utils.py's
    own get_gemini_client() pattern of deferring the heavy import."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_text(model, text: str) -> list[float]:
    return model.encode(text, normalize_embeddings=True).tolist()


def score_work(model, prompt_embedding: list[float], work: Work) -> tuple[float, str] | tuple[None, None]:
    """Falls back to the title when there's no abstract to score --
    confirmed real 2026-09-02 that closed-access Elsevier articles often
    have no abstract_inverted_index in OpenAlex at all (a publisher
    licensing gap, not a parsing bug); a title-based score is a real,
    if weaker, signal, flagged via the returned scored_from so callers
    can show reduced confidence rather than treating it as unscorable."""
    if work.abstract:
        return cosine_similarity(prompt_embedding, embed_text(model, work.abstract)), "abstract"
    if work.title:
        return cosine_similarity(prompt_embedding, embed_text(model, work.title)), "title"
    return None, None


def score_candidates(
    candidates: Iterable[Candidate | Work], model, relevance_prompt: str
) -> Iterator[ScoredCandidate]:
    """Scores lazily and yields every candidate; filtering and ceilings belong to select_relevant."""
    prompt_embedding = embed_text(model, relevance_prompt)
    for candidate in candidates:
        score, scored_from = score_work(model, prompt_embedding, candidate)
        yield ScoredCandidate(candidate=candidate, score=score, scored_from=scored_from or "none")


def select_relevant(
    scored: Iterable[ScoredCandidate],
    threshold: float,
    max_results: int,
    max_examined: int,
    funnel: Funnel | None = None,
) -> tuple[list[ScoredCandidate], int]:
    """Applies the threshold and both ceilings (spec S4 step 2), returning the accepted items and how many were
    examined. Nothing more is pulled from `scored` once either ceiling is reached. Every candidate, abstract- or
    title-scored, meets the same threshold; nothing is admitted just because it couldn't be scored well
    (confirmed real 2026-09-02: letting no-abstract candidates fill leftover slots flooded the worklist with
    off-topic ones). A repeat of an accepted title takes no max_results slot."""
    selected: list[ScoredCandidate] = []
    seen_titles: set[str] = set()
    examined = 0
    if max_results <= 0 or max_examined <= 0:
        return selected, examined

    for item in scored:
        examined += 1
        candidate = item.candidate
        normalized_title = _normalize_title(candidate.title)
        if not normalized_title or normalized_title not in seen_titles:
            if item.score is not None and item.score >= threshold:
                selected.append(item)
                seen_titles.add(normalized_title)
            elif funnel is not None:
                funnel.below_threshold(source_of(candidate), _funnel_key(candidate), candidate.title, item.score)
        if len(selected) >= max_results or examined >= max_examined:
            break

    return selected, examined


def select_relevant_works(
    works: Iterable[Work],
    model,
    relevance_prompt: str,
    threshold: float,
    max_results: int,
    max_examined: int,
    funnel: Funnel | None = None,
) -> tuple[list[ScoredWork], int]:
    """score_candidates then select_relevant, for callers that work with ScoredWork."""
    selected, examined = select_relevant(
        score_candidates(works, model, relevance_prompt), threshold, max_results, max_examined, funnel=funnel,
    )
    return [ScoredWork(work=s.candidate, score=s.score, scored_from=s.scored_from) for s in selected], examined
