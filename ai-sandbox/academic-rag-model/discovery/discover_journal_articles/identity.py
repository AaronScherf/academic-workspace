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
    DUPLICATE_RATIO,
    canonical_url,
    entry_identifiers,
    find_by_ids,
    fold_title,
    free_key,
    identifiers_of,
    record_outcome,
    title_key,
)
from discovery.discover_journal_articles.reference_gate import GateDecision, build_citation, decide

# Words that make up titles many documents share ("Introduction", "Project Completion Report 2019").
_GENERIC_TITLE_WORDS = frozenset(
    "a an and annex annual appendix as at baseline book brief by case chapter comment commentary completion conclusion "
    "conclusions contents correction corrigendum country data discussion document editor editorial editors endline "
    "erratum evaluation evaluations executive final for foreword from impact implementation in index interim "
    "introduction issue letter letters mid midterm monthly news no note notes number of on overview paper papers part "
    "performance policy preface program programme progress project quarterly reply report reports research response "
    "results review reviews s strategy studies study summary survey table technical term the to volume working".split()
)
_ONE_WORD_TITLE_CHARS = 12  # a one-word title no longer than this is generic too
_CARRIED_FIELDS = (
    "entry_id", "identifiers", "aliases", "candidate", "relevance_score", "scored_from", "projects", "kind",
    "issuer", "issuer_doc_id", "cites_seed", "reference_check_note", "folder_kind", "pdf_name",
)


def is_generic_title(title: str) -> bool:
    """True for a title that does not identify a document by itself."""
    words = re.findall(r"[^\W\d_]+", title.casefold())
    return all(w in _GENERIC_TITLE_WORDS for w in words) or (len(words) == 1 and len(words[0]) <= _ONE_WORD_TITLE_CHARS)


class TitleDeduper:
    """Repeats of an exact folded title within one run. Confirmed real 2026-09-02: the same paper legitimately
    appears under multiple DOIs (an SSRN working-paper revision vs. its journal version), so differing identifiers
    do not keep two apart; a fuzzy match would risk joining genuinely different papers. A generic title counts only
    for records that share an identifier, and an empty one never."""

    def __init__(self) -> None:
        self._seen: dict[str, list[Candidate | Work]] = {}

    def duplicate_of(self, candidate: Candidate | Work) -> Candidate | Work | None:
        """The record already added that this one repeats."""
        same_title = self._seen.get(fold_title(candidate.title), [])
        if same_title and not is_generic_title(candidate.title):
            return same_title[0]
        return next((kept for kept in same_title if _same_document(kept, candidate)), None)

    def add(self, candidate: Candidate | Work) -> None:
        folded = fold_title(candidate.title)
        if folded:
            self._seen.setdefault(folded, []).append(candidate)


def _same_document(a: Candidate | Work, b: Candidate | Work) -> bool:
    """Whether the manifest would hold both as one entry."""
    return find_by_identifiers({key_for(a): {
        "identifiers": identifiers_of(a), "title": a.title,
        "issuer": getattr(a, "issuer", None), "issuer_doc_id": getattr(a, "issuer_doc_id", None),
    }}, b) is not None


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
    """The canonical form of the first of its URLs that is a web address, `oa_url` last."""
    urls = (*(getattr(candidate, "urls", None) or []), getattr(candidate, "oa_url", None))
    return next((u for u in (canonical_url(url) for url in urls if url) if u), None)


def find_by_identifiers(manifest: dict, candidate: Candidate | Work) -> str | None:
    return find_by_ids(manifest, identifiers_of(candidate),
                       getattr(candidate, "issuer", None), getattr(candidate, "issuer_doc_id", None), candidate.title)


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
        issuer, year, title = _field(entry, "issuer"), _field(entry, "year"), fold_title(_field(entry, "title"))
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
                if (matcher.real_quick_ratio() >= DUPLICATE_RATIO and matcher.quick_ratio() >= DUPLICATE_RATIO
                        and matcher.ratio() >= DUPLICATE_RATIO):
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
