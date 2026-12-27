"""
loose_match.py
Identifies PDFs that no manifest entry claims (see tools.audit_metadata.find_loose_papers), so the audit can adopt
the ones it can identify with certainty and queue the rest for the owner.

A paper is matched by its own text, never by a guess:
1. a DOI printed in the opening of the converted text, resolved in OpenAlex (one request, seconds); or
2. only with `search_titles=True` (the audit's `--deep-match`): the title the converter put at the top of the text,
   searched in OpenAlex and then Crossref. Title searches are slow (a failing request can take over a minute with its
   retries, and a paper may try three titles in two registries), so they are OFF by default, bounded by a per-paper
   time budget and an optional deadline for the whole run, and meant for an overnight run. A paper that prints no DOI
   and gets no title search goes straight to the review queue.
A candidate counts as a MATCH only when the registry's title appears in the paper's opening and one registry author's
surname does too (the same identity test manual_identity uses). A candidate that fails that test is shown to the
owner as a PROPOSAL, never adopted. Nothing is sent to OpenAlex except a DOI or a title of a paper already on disk.

Owner decisions live in <articles>/.discovery/loose_review.json (a ledger for the code; the review itself is an
Artifact built from `open_items`): `accept` the proposal, `identify:<doi>` to name the paper, `source:<kind>|<issuer>|
<url or document name>[|<year>]` (issuer may be empty when a link is given) for a report, evaluation or web page that has no DOI (the owner names it; nothing is
looked up), or `leave` (keep the file, stop listing it). `apply_decisions` carries them out.
"""
from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path

from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.discovery import (
    Work, doi_url, resolve_work_by_doi, resolve_work_by_openalex_id, resolve_work_by_title,
)
from core.indexer.index_card import PUBLICATION_KINDS
from discovery.discover_journal_articles.manifest import (
    canonical_url, entry_identifiers, find_by_ids, free_key, load_manifest, manifest_key, manifest_path, record_outcome, save_manifest,
)
from discovery.discover_journal_articles.metadata_sidecar import write_sidecar
from discovery.discover_journal_articles.projects import folder_project, merge_projects, tag_sidecar
from discovery.discover_journal_articles.text_match import normalize

HEAD_CHARS = 6000
_MIN_TITLE_CHARS = 25
_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\]\[{}\"'<>]+", re.IGNORECASE)
_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
SOURCE_TIER = "loose_match"
_HEADER_LINE_RE = re.compile(r"www\.|https?:|@|\b(?:vol|volume|issn|isbn|doi|pp)\b\.?|\bcopyright\b|\bdownloaded from\b", re.IGNORECASE)


def ledger_path(articles_dir) -> Path:
    return Path(articles_dir) / ".discovery" / "loose_review.json"


def load_ledger(articles_dir) -> dict:
    path = ledger_path(articles_dir)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_ledger(articles_dir, ledger: dict) -> None:
    write_json_atomic(ledger_path(articles_dir), ledger)


def open_items(articles_dir) -> dict[str, dict]:
    return {rel: e for rel, e in load_ledger(articles_dir).items() if not e.get("choice")}


def review_rows(articles_dir, folder: str | None = None) -> list[dict]:
    """The open ledger items as rows for a review page, one per paper, in path order: `id`, `order`, `path`, the
    opening's title `guesses` and printed `dois`, the `proposal` (only a registry-resolved one, which `accept` needs),
    the `reason` it is queued, and `choice` (None). `folder` limits the rows to one folder of the articles tree."""
    rows = []
    for rel, entry in sorted(open_items(articles_dir).items()):
        if folder and not rel.startswith(folder.rstrip("/") + "/"):
            continue
        pdf = Path(articles_dir) / rel
        md = pdf.parent / "processed_outputs" / f"{pdf.stem}.md"
        head = head_text(md.read_text(encoding="utf-8", errors="ignore")) if md.exists() else ""
        proposal = entry.get("proposal")
        rows.append({"id": f"i{len(rows) + 1:02d}", "order": len(rows) + 1, "path": rel,
                     "guesses": title_guesses(head), "dois": printed_dois(head),
                     "proposal": proposal if proposal and proposal.get("openalex_id") else None,
                     "reason": entry.get("reason") or "", "choice": None})
    return rows


def _fold(text: str) -> str:
    """NFKC, so a ligature in the converted text ("con\ufb02ict") compares equal to the registry's "conflict"."""
    return unicodedata.normalize("NFKC", text)


def head_text(md_text: str) -> str:
    return _fold(_FRONTMATTER_RE.sub("", md_text.replace("\r\n", "\n"), count=1))[:HEAD_CHARS]


def printed_dois(head: str) -> list[str]:
    """DOIs printed in the opening, trailing prose punctuation trimmed, in order, without repeats."""
    found: list[str] = []
    for m in _DOI_RE.finditer(head):
        doi = m.group().rstrip(".,;:)").lower()
        if doi not in found:
            found.append(doi)
    return found


def title_guesses(head: str, limit: int = 3) -> list[str]:
    """Up to `limit` candidate title lines from the opening, in order: long enough, at least four words, no
    unreadable characters, mostly letters (a running header such as "J. Health Econ. 18 1999 341-364" is not one)."""
    out: list[str] = []
    for line in head.splitlines():
        line = line.strip().lstrip("#").strip()
        letters = sum(c.isalpha() for c in line)
        if (_MIN_TITLE_CHARS <= len(line) <= 300 and len(line.split()) >= 4 and "\ufffd" not in line
                and letters >= 0.6 * len(line) and not line.lower().startswith(("page ", "<!--", "abstract"))
                and not _HEADER_LINE_RE.search(line)):
            out.append(line)
            if len(out) == limit:
                break
    return out


def title_guess(head: str) -> str | None:
    guesses = title_guesses(head, 1)
    return guesses[0] if guesses else None


def verifies(work: Work, head: str) -> bool:
    """The registry's title is in the paper's opening and, when it lists authors, one surname is too."""
    normalized_head = normalize(_fold(head))
    title = _fold(work.title or "")
    if len(title) < _MIN_TITLE_CHARS or normalize(title) not in normalized_head:
        return False
    surnames = [_fold(a).split()[-1] for a in work.authors if a and a.split()]
    return not surnames or any(normalize(s) in normalized_head for s in surnames)


def _similar(a: str, b: str) -> bool:
    """At least half the words of the shorter title appear in the other (a proposal must look like the paper)."""
    words = lambda t: set(re.findall(r"[a-z0-9]{3,}", _fold(t).lower()))
    wa, wb = words(a), words(b)
    return bool(wa and wb) and len(wa & wb) / min(len(wa), len(wb)) >= 0.5


DEFAULT_PAPER_BUDGET_SECONDS = 60.0


def identify(md_text: str, mailto: str, resolve_doi=resolve_work_by_doi, resolve_title=resolve_work_by_title,
             resolve_title_registry=None, *, search_titles: bool = False,
             budget_seconds: float | None = DEFAULT_PAPER_BUDGET_SECONDS,
             deadline: float | None = None) -> tuple[Work | None, Work | None, str]:
    """(match, proposal, reason). `match` is verified; `proposal` is an unverified candidate for the owner.

    A printed DOI is always tried. Title searches run only when `search_titles` is true, and stop at the first of
    `budget_seconds` spent on this paper or `deadline` (a `time.monotonic()` value for the whole run). The budget is
    checked between lookups, so one slow lookup can overrun it by its own retries (a minute or two). When searches
    stop early the reason says so, so the owner can tell "not found" from "not searched"."""
    head = head_text(md_text)
    proposal: Work | None = None
    reason = "no DOI or title found in the opening of the text"
    started = time.monotonic()

    def out_of_time() -> bool:
        now = time.monotonic()
        return (deadline is not None and now >= deadline) or (budget_seconds is not None and now - started >= budget_seconds)

    for doi in printed_dois(head)[:3]:
        work = resolve_doi(doi, mailto)
        if work is None:
            continue
        if verifies(work, head):
            return work, None, f"DOI {doi} printed in the text; registry title and an author are in the opening"
        proposal, reason = proposal or work, f"DOI {doi} is printed, but the registry record does not match the opening"
    if not search_titles:
        if proposal is None and title_guesses(head):
            reason = "no DOI printed in the opening; title search is off (run the audit with --deep-match, ideally overnight)"
        return None, proposal, reason
    for title in title_guesses(head):
        if out_of_time():
            return None, proposal, (reason if proposal else "title search stopped: out of time for this paper or run; "
                                    "it is retried on the next --deep-match run")
        work = resolve_title(title, mailto)
        if work is not None:
            if verifies(work, head):
                return work, None, "title search; registry title and an author are in the opening"
            if _similar(title, work.title or ""):
                proposal, reason = proposal or work, "title search found a similar but unconfirmed paper"
            elif proposal is None:
                reason = f'title search for "{title[:80]}" found nothing that resembles this paper'
        elif proposal is None:
            reason = f'no OpenAlex record for the title "{title[:80]}"'
    if resolve_title_registry is not None:  # a second registry for papers OpenAlex lacks (Crossref)
        for title in title_guesses(head):
            if out_of_time():
                return None, proposal, (reason if proposal else "Crossref search stopped: out of time for this paper "
                                        "or run; it is retried on the next --deep-match run")
            work = resolve_title_registry(title, mailto)
            if work is None:
                continue
            if verifies(work, head):
                return work, None, "Crossref title search; registry title and an author are in the opening"
            if proposal is None and _similar(title, work.title or ""):
                proposal, reason = work, "Crossref title search found a similar but unconfirmed paper"
    return None, proposal, reason


def proposal_summary(work: Work | None) -> dict | None:
    if work is None:
        return None
    return {"title": (work.title or "")[:200], "year": work.year, "doi": work.doi, "openalex_id": work.openalex_id,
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
    slug = folder_project(pdf_path)  # the sidecar writer tags it too; the manifest entry must agree
    if slug:
        manifest[key]["projects"] = merge_projects(manifest[key].get("projects"), [slug])
    if not pdf_path.with_suffix(".meta.json").exists():
        write_sidecar(pdf_path, work, None, SOURCE_TIER, projects=(existing or {}).get("projects"))
    elif slug:  # a sidecar written earlier (identity stamping) must carry the tag the manifest entry just got
        tag_sidecar(pdf_path, [slug])
    return key


_SYNTHETIC_HOST = "https://owner-named.invalid"  # reserved TLD: never resolves, never mistaken for a real link


def parse_source_choice(choice: str) -> dict:
    """`source:<kind>|<issuer>|<url or document name>[|<year>]` -> {kind, issuer, url, doc, year}. Raises ValueError."""
    parts = [p.strip() for p in choice.split(":", 1)[1].split("|")]
    if len(parts) not in (3, 4) or not parts[0] or not parts[2]:
        raise ValueError(f"{choice!r}: use source:<kind>|<issuer>|<url or document name>[|<year>]")
    kind, issuer, doc = parts[:3]
    if not issuer and not doc.lower().startswith(("http://", "https://")):
        raise ValueError(f"{choice!r}: a document named without a link needs an issuer (the issuer may be left empty "
                         f"only when a link is given)")
    if kind not in PUBLICATION_KINDS:
        raise ValueError(f"{choice!r}: kind must be one of {', '.join(PUBLICATION_KINDS)}")
    year = None
    if len(parts) == 4 and parts[3]:
        if not re.fullmatch(r"(19|20)\d{2}", parts[3]):
            raise ValueError(f"{choice!r}: the year must be four digits")
        year = int(parts[3])
    is_url = doc.lower().startswith(("http://", "https://"))
    return {"kind": kind, "issuer": issuer or None, "url": canonical_url(doc) if is_url else None,
            "doc": None if is_url else doc, "year": year}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "x"


def adopt_source(manifest: dict, articles_dir, pdf_path: Path, md_path: Path, spec: dict) -> str | None:
    """Claims a loose paper as a document without a DOI the owner has named. The key is the canonical URL, or for a
    document with no link a reserved-host URL built from the issuer and document name. Returns the key, or None
    (nothing changed) when that key already holds another paper's files."""
    from discovery.discover_journal_articles.manual_identity import sidecar_data  # avoids a load-time cycle
    key = spec["url"] or f"{_SYNTHETIC_HOST}/{_slug(spec['issuer'])}/{_slug(spec['doc'])}"
    head = head_text(md_path.read_text(encoding="utf-8", errors="ignore"))
    guess = title_guess(head)
    existing_key = find_by_ids(manifest, [key], spec["issuer"], spec["doc"], guess)
    wanted = entry_identifiers(key, {})
    if not guess and sum(not wanted.isdisjoint(entry_identifiers(k, e)) for k, e in manifest.items()) > 1:
        pair = (spec["issuer"].lower(), spec["doc"].lower())  # with no title, only the document number can tell
        if existing_key and pair != tuple((manifest[existing_key].get(f) or "").lower()
                                          for f in ("issuer", "issuer_doc_id")):
            existing_key = None
    existing = manifest.get(existing_key) if existing_key else None
    if existing and existing.get("status") in ("fetched", "downloaded"):
        return None
    key = existing_key or free_key(manifest, key, spec["issuer"], spec["doc"])  # never another document's
    root = Path(articles_dir).resolve()
    folder = None if pdf_path.resolve().parent == root else pdf_path.parent.name
    metadata = {
        "title": guess or pdf_path.stem, "authors": [], "year": spec["year"], "kind": spec["kind"],
        **({"issuer": spec["issuer"]} if spec["issuer"] else {}), "doi_url": spec["url"] or "",
        **({"url": spec["url"]} if spec["url"] else {"issuer_doc_id": spec["doc"]}),
        "matched_md_path": str(md_path), "matched_by": "loose_audit", "match_basis": "owner decision (source)",
        **({"folder": folder} if folder else {}),
    }
    kept = {k: v for k, v in (existing or {}).items() if k not in ("status", "fetched_at")}
    record_outcome(manifest, key, "downloaded", folder=folder, metadata={**kept, **metadata})
    sidecar = pdf_path.with_suffix(".meta.json")
    slug = folder_project(pdf_path)
    if slug:
        manifest[key]["projects"] = merge_projects(manifest[key].get("projects"), [slug])
    if not sidecar.exists():
        write_json_atomic(sidecar, {**sidecar_data(key, manifest[key]), "source_tier": SOURCE_TIER})
    if slug:
        tag_sidecar(pdf_path, [slug])
    return key


def apply_decisions(articles_dir, decisions: dict[str, str], mailto: str) -> dict[str, str]:
    """Applies {relative pdf path: choice}. Returns what happened per path; an unknown choice raises first."""
    for rel, choice in decisions.items():
        if choice.startswith("source:"):
            parse_source_choice(choice)  # raises ValueError for a malformed choice before anything is applied
        elif choice not in ("accept", "leave") and not choice.startswith("identify:"):
            raise ValueError(f"{rel}: unknown choice {choice!r}; use accept, identify:<doi>, source:<kind>|<issuer>|<url or "
                             f"document name> or leave")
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
        if choice.startswith("source:"):
            key = adopt_source(manifest, articles_dir, pdf, md, parse_source_choice(choice))
            if key is None:
                result[rel] = "refused: that document already has files in the corpus (a duplicate?)"
                continue
            entry["choice"] = "source"
            result[rel] = f"adopted as {key}"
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
