"""
identity.py
Which document a candidate is, and what the manifest records about it. A
document can be known by its DOI, OpenAlex id, (issuer, document number) or
any of its URLs; matching lives in manifest.py, which never imports this
module.
"""
from __future__ import annotations

import difflib
import re
import uuid

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work, doi_url
from discovery.discover_journal_articles.manifest import (
    canonical_url,
    entry_identifiers,
    find_by_ids,
    free_key,
    identifiers_of,
    record_outcome,
    title_key,
)
from discovery.discover_journal_articles.reference_gate import GateDecision, build_citation, decide

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_DUPLICATE_RATIO = 0.92
_CARRIED_FIELDS = (
    "entry_id", "identifiers", "aliases", "candidate", "relevance_score", "scored_from", "projects", "kind",
    "issuer", "issuer_doc_id", "cites_seed", "reference_check_note", "folder_kind",
)


def normalize_title(title: str) -> str:
    """Confirmed real 2026-09-02: the same paper legitimately appears
    under multiple DOIs (an SSRN working-paper revision vs. its journal
    version) -- normalizing catches an exact title match regardless of
    case or punctuation, without the false-positive risk a fuzzy/edit-
    distance match would carry between genuinely different papers."""
    return _NON_ALNUM_RE.sub("", title.lower())


class TitleDeduper:
    """Repeats of an exact normalised title within one run. An empty title is never a repeat."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def is_duplicate(self, title: str) -> bool:
        return normalize_title(title) in self._seen

    def add(self, title: str) -> None:
        normalized = normalize_title(title)
        if normalized:
            self._seen.add(normalized)


def new_entry_id() -> str:
    return f"e_{uuid.uuid4().hex[:12]}"


def key_for(candidate: Candidate | Work) -> str:
    """The manifest key for a document not yet recorded. A DOI is kept as given."""
    if candidate.doi:
        return candidate.doi
    if candidate.openalex_id:
        return candidate.openalex_id
    issuer, doc_id = getattr(candidate, "issuer", None), getattr(candidate, "issuer_doc_id", None)
    if issuer and doc_id:
        return f"{issuer.strip()}:{doc_id.strip()}".lower()
    url = _first_url(candidate)
    if url:
        return url
    key = title_key(candidate.title, candidate.year, candidate.authors)
    if key:
        return key
    raise ValueError("no DOI, OpenAlex id, document number, URL or title")


def _first_url(candidate: Candidate | Work) -> str | None:
    """The canonical form of the first of its URLs that can be parsed."""
    return next((u for u in map(canonical_url, getattr(candidate, "urls", None) or []) if u), None)


def find_by_identifiers(manifest: dict, candidate: Candidate | Work) -> str | None:
    return find_by_ids(manifest, identifiers_of(candidate),
                       getattr(candidate, "issuer", None), getattr(candidate, "issuer_doc_id", None))


def ensure_entry_id(manifest: dict, key: str) -> str:
    return manifest[key].setdefault("entry_id", new_entry_id())


def _merge_identifiers(entry: dict, identifiers: list[str]) -> None:
    known = entry.setdefault("identifiers", [])
    known.extend(i for i in identifiers if i not in known)


def record_relevant(
    manifest: dict, candidate: Candidate, score: float | None, scored_from: str,
    reference_check_note: str | None = None, key: str | None = None,
) -> str:
    """Records a candidate that passed relevance, and returns its key. An entry already holding the document only
    gains identifiers (and the note): its status is never changed. `key` is the preferred key for a new entry,
    for a route that names its documents differently from key_for."""
    identifiers = identifiers_of(candidate)
    existing = find_by_identifiers(manifest, candidate)
    if existing is not None:
        ensure_entry_id(manifest, existing)
        _merge_identifiers(manifest[existing], identifiers)
        if reference_check_note:
            manifest[existing]["reference_check_note"] = reference_check_note
        return existing

    key = free_key(manifest, key or key_for(candidate), candidate.issuer, candidate.issuer_doc_id)
    link = doi_url(candidate) or _first_url(candidate)
    optional = {"doi_url": link, "kind": candidate.kind, "issuer": candidate.issuer,
                "issuer_doc_id": candidate.issuer_doc_id, "reference_check_note": reference_check_note}
    record_outcome(manifest, key, "relevant", metadata={
        "entry_id": new_entry_id(),
        "identifiers": identifiers,
        "candidate": candidate.to_dict(),
        "relevance_score": score,
        "scored_from": scored_from,
        "title": candidate.title,
        "authors": candidate.authors,
        "year": candidate.year,
        **{k: v for k, v in optional.items() if v},
    })
    return key


def transition(
    manifest: dict, key: str, status: str, folder: str | None = None, metadata: dict | None = None
) -> None:
    """record_outcome for a status change: it replaces the entry, so what identifies and scores the document is
    carried over. `metadata` wins."""
    old = manifest.get(key) or {}
    carried = {k: old[k] for k in _CARRIED_FIELDS if k in old}
    if old.get("url"):  # `url` is not carried, so keep it matchable
        carried["identifiers"] = list(carried.get("identifiers") or [])
        _merge_identifiers(carried, [u for u in (canonical_url(old["url"]),) if u])
    merged = {**carried, **(metadata or {})}
    merged.setdefault("entry_id", new_entry_id())
    record_outcome(manifest, key, status, folder=folder, metadata=merged)


def _field(entry: dict, name: str):
    return entry.get(name) or (entry.get("candidate") or {}).get(name)


def suspected_duplicates(manifest: dict) -> list[tuple[str, str]]:
    """Pairs from one issuer and year with near-identical titles and no shared identifier. Flags only."""
    groups: dict[tuple, list[tuple[str, str, set[str]]]] = {}
    for key, entry in manifest.items():
        issuer, year, title = _field(entry, "issuer"), _field(entry, "year"), normalize_title(_field(entry, "title") or "")
        if issuer and year and title:
            groups.setdefault((issuer.strip().lower(), year), []).append((key, title, entry_identifiers(key, entry)))

    pairs: list[tuple[str, str]] = []
    for members in groups.values():
        found = []
        for j, (other_key, other_title, other_ids) in enumerate(members):
            matcher = difflib.SequenceMatcher(None, "", other_title)  # caches its work on the second title
            for i, (key, title, ids) in enumerate(members[:j]):
                if not ids.isdisjoint(other_ids):
                    continue
                matcher.set_seq1(title)
                # The two quick ratios are cheap upper bounds of ratio().
                if (matcher.real_quick_ratio() >= _DUPLICATE_RATIO and matcher.quick_ratio() >= _DUPLICATE_RATIO
                        and matcher.ratio() >= _DUPLICATE_RATIO):
                    found.append((i, j, key, other_key))
        pairs.extend((key, other_key) for _, _, key, other_key in sorted(found))
    return pairs


def identity_decision(
    candidate: Candidate | Work, client, check_references: bool
) -> tuple[str, GateDecision | None]:
    """("confirmed" | "held" | "unchecked", the gate's decision when it ran). The decision tells a defective
    reference from a held one and carries the caveat."""
    if not check_references or not candidate.doi:
        return "unchecked", None
    decision = decide(build_citation(candidate), candidate.doi, client)
    return ("confirmed" if decision.fetch else "held"), decision


def check_identity(candidate: Candidate | Work, client, check_references: bool) -> str:
    return identity_decision(candidate, client, check_references)[0]
