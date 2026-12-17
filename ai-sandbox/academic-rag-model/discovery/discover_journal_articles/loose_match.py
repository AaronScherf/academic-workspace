"""
loose_match.py
Identifies PDFs that no manifest entry claims (see tools.audit_metadata.find_loose_papers), so the audit can adopt
the ones it can identify with certainty and queue the rest for the owner.

A paper is matched by its own text, never by a guess:
1. a DOI printed in the opening of the converted text, resolved in OpenAlex; or
2. the title the converter put at the top of the text, searched in OpenAlex.
A candidate counts as a MATCH only when the registry's title appears in the paper's opening and one registry author's
surname does too (the same identity test manual_identity uses). A candidate that fails that test is shown to the
owner as a PROPOSAL, never adopted. Nothing is sent to OpenAlex except a DOI or a title of a paper already on disk.

Owner decisions live in <articles>/.discovery/loose_review.json (a ledger for the code; the review itself is an
Artifact built from `open_items`): `accept` the proposal, `identify:<doi>` to name the paper, or `leave` (keep the
file, stop listing it). `apply_decisions` carries them out.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.discovery import (
    Work, doi_url, resolve_work_by_doi, resolve_work_by_openalex_id, resolve_work_by_title,
)
from discovery.discover_journal_articles.manifest import load_manifest, manifest_key, manifest_path, record_outcome, save_manifest
from discovery.discover_journal_articles.metadata_sidecar import write_sidecar
from discovery.discover_journal_articles.text_match import normalize

HEAD_CHARS = 6000
_MIN_TITLE_CHARS = 25
_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\]\[{}\"'<>]+", re.IGNORECASE)
_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
SOURCE_TIER = "loose_match"


def ledger_path(articles_dir) -> Path:
    return Path(articles_dir) / ".discovery" / "loose_review.json"


def load_ledger(articles_dir) -> dict:
    path = ledger_path(articles_dir)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_ledger(articles_dir, ledger: dict) -> None:
    write_json_atomic(ledger_path(articles_dir), ledger)


def open_items(articles_dir) -> dict[str, dict]:
    return {rel: e for rel, e in load_ledger(articles_dir).items() if not e.get("choice")}


def head_text(md_text: str) -> str:
    return _FRONTMATTER_RE.sub("", md_text.replace("\r\n", "\n"), count=1)[:HEAD_CHARS]


def printed_dois(head: str) -> list[str]:
    """DOIs printed in the opening, trailing prose punctuation trimmed, in order, without repeats."""
    found: list[str] = []
    for m in _DOI_RE.finditer(head):
        doi = m.group().rstrip(".,;:)").lower()
        if doi not in found:
            found.append(doi)
    return found


def title_guess(head: str) -> str | None:
    """The first Markdown heading, else the first non-empty line, of the opening (the converter puts the title there)."""
    for line in head.splitlines():
        line = line.strip().lstrip("#").strip()
        if len(line) >= _MIN_TITLE_CHARS and len(line) <= 300:
            return line
    return None


def verifies(work: Work, head: str) -> bool:
    """The registry's title is in the paper's opening and, when it lists authors, one surname is too."""
    normalized_head = normalize(head)
    if not work.title or len(work.title) < _MIN_TITLE_CHARS or normalize(work.title) not in normalized_head:
        return False
    surnames = [a.split()[-1] for a in work.authors if a and a.split()]
    return not surnames or any(normalize(s) in normalized_head for s in surnames)


def identify(md_text: str, mailto: str, resolve_doi=resolve_work_by_doi, resolve_title=resolve_work_by_title,
             ) -> tuple[Work | None, Work | None, str]:
    """(match, proposal, reason). `match` is verified; `proposal` is an unverified candidate for the owner."""
    head = head_text(md_text)
    proposal: Work | None = None
    reason = "no DOI or title found in the opening of the text"
    for doi in printed_dois(head)[:3]:
        work = resolve_doi(doi, mailto)
        if work is None:
            continue
        if verifies(work, head):
            return work, None, f"DOI {doi} printed in the text; registry title and an author are in the opening"
        proposal, reason = proposal or work, f"DOI {doi} is printed, but the registry record does not match the opening"
    title = title_guess(head)
    if title:
        work = resolve_title(title, mailto)
        if work is not None:
            if verifies(work, head):
                return work, None, "title search; registry title and an author are in the opening"
            proposal, reason = proposal or work, "title search found a different or unconfirmed paper"
        elif proposal is None:
            reason = f'no OpenAlex record for the title "{title[:80]}"'
    return None, proposal, reason


def proposal_summary(work: Work | None) -> dict | None:
    if work is None:
        return None
    return {"title": work.title, "year": work.year, "doi": work.doi, "openalex_id": work.openalex_id,
            "authors": work.authors[:4]}


def register(articles_dir, rel: str, proposal: Work | None, reason: str) -> None:
    """Records an open review item (an existing owner choice is kept)."""
    ledger = load_ledger(articles_dir)
    entry = ledger.setdefault(rel, {"choice": None})
    if not entry.get("choice"):
        entry.update({"proposal": proposal_summary(proposal), "reason": reason})
    _save_ledger(articles_dir, ledger)


def adopt(manifest: dict, articles_dir, pdf_path: Path, md_path: Path, work: Work, how: str) -> str | None:
    """Claims a loose paper for `work`: a `downloaded` manifest entry pointing at its transcript, plus a sidecar if it
    has none. Returns the manifest key, or None (nothing changed) when that key already holds another paper's files."""
    key = manifest_key(work)
    existing = manifest.get(key)
    if existing and existing.get("status") in ("fetched", "downloaded"):
        return None
    root = Path(articles_dir).resolve()
    folder = None if pdf_path.resolve().parent == root else pdf_path.parent.name
    metadata = {
        "title": work.title, "authors": work.authors, "year": work.year, "doi_url": doi_url(work),
        "matched_md_path": str(md_path), "matched_by": "loose_audit", "match_basis": how,
        **({"folder": folder} if folder else {}),
    }
    # An earlier needs_manual entry for the same paper keeps its other fields (relevance, projects, aliases...).
    kept = {k: v for k, v in (existing or {}).items() if k not in ("status", "fetched_at")}
    record_outcome(manifest, key, "downloaded", folder=folder, metadata={**kept, **metadata})
    if not pdf_path.with_suffix(".meta.json").exists():
        write_sidecar(pdf_path, work, None, SOURCE_TIER, projects=(existing or {}).get("projects"))
    return key


def apply_decisions(articles_dir, decisions: dict[str, str], mailto: str) -> dict[str, str]:
    """Applies {relative pdf path: choice}. Returns what happened per path; an unknown choice raises first."""
    for rel, choice in decisions.items():
        if choice not in ("accept", "leave") and not choice.startswith("identify:"):
            raise ValueError(f"{rel}: unknown choice {choice!r}; use accept, identify:<doi> or leave")
    ledger = load_ledger(articles_dir)
    manifest_file = manifest_path(articles_dir)
    manifest = load_manifest(manifest_file)
    root = Path(articles_dir)
    result: dict[str, str] = {}
    for rel, choice in decisions.items():
        pdf = root / rel
        md = pdf.parent / "processed_outputs" / f"{pdf.stem}.md"
        entry = ledger.setdefault(rel, {"choice": None})
        if choice == "leave":
            entry["choice"] = "leave"
            result[rel] = "left"
            continue
        if not pdf.exists() or not md.exists():
            result[rel] = "missing: PDF or transcript not found"
            continue
        if choice == "accept":
            proposal = entry.get("proposal") or {}
            work = (resolve_work_by_openalex_id(proposal["openalex_id"], mailto) if proposal.get("openalex_id")
                    else None)
            if work is None:
                result[rel] = "refused: no proposal to accept"
                continue
        else:
            work = resolve_work_by_doi(choice.split(":", 1)[1].strip(), mailto)
            if work is None:
                result[rel] = "refused: that DOI is not in OpenAlex"
                continue
        key = adopt(manifest, articles_dir, pdf, md, work, f"owner decision ({choice.split(':')[0]})")
        if key is None:
            result[rel] = "refused: that paper already has files in the corpus (a duplicate?)"
            continue
        entry["choice"] = choice.split(":")[0]
        result[rel] = f"adopted as {key}"
    save_manifest(manifest_file, manifest)
    _save_ledger(articles_dir, ledger)
    return result
