"""
reference_gate.py
Optional pre-fetch check for discovery (--check-references): before a DOI is downloaded, compare the
citation that names it with the registry that issued the DOI, using the reference checker's own strict
rule (reference_checker.checker.strict_tier). Identity only: author, year and title, never claim support.
A DOI is fetched only when its citation names a work the registry confirms.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work
from reference_checker.checker import DEFAULT_CACHE, RegistryClient, check, citation_text, strict_tier

NO_CITATION_REASON = "no citation text: name the work"
NO_TITLE_REASON = "no title: name the work"
NO_YEAR_CAVEAT = "registry gives no publication year; author and title agree"
_FETCH_TIERS = {"CONFIRMED", "DESCRIBED"}
_DEFECT_TIERS = {"NOT_FOUND", "WRONG_WORK", "TITLE_WRONG"}


@dataclass(frozen=True)
class GateDecision:
    fetch: bool
    outcome: str  # "checked", "reference_defect" or "reference_held"
    tier: str | None
    reason: str
    registry_title: str
    caveat: str = ""  # a fetched work's unconfirmed detail, kept in its sidecar so a reader can weigh it


def make_client() -> RegistryClient:
    """The checker's shared cache and default pacing; nothing identifying is passed."""
    return RegistryClient(DEFAULT_CACHE)


def build_citation(work: Work | Candidate) -> str:
    """'Smith et al. (2019). Title.' from an OpenAlex work."""
    return citation_text(work.authors, work.year, work.title)


def decide(citation: str, doi: str, client) -> GateDecision:
    """Decide fetch, defect or hold for one DOI before anything is downloaded."""
    citation = (citation or "").strip()
    if not citation:
        return GateDecision(False, "reference_held", None, NO_CITATION_REASON, "")
    try:
        row = check({"citation": citation, "identifier": doi, "kind": "doi"}, client)
    except Exception as exc:  # one unexpected failure must hold this DOI, not abort the whole run
        return GateDecision(False, "reference_held", None, f"check failed: {type(exc).__name__}: {exc}", "")
    tier, reason = strict_tier([row])
    registry_title = ((row.get("registry_answer") or {}).get("record") or {}).get("title") or ""
    if tier == "REVIEW" and row.get("identity") == "SAME_WORK" and row.get("text_fidelity") == ["YEAR_UNKNOWN"]:
        # Author and title agree and the registry simply has no year: fetch it, and say what was not confirmed.
        return GateDecision(True, "checked", tier, reason, registry_title, NO_YEAR_CAVEAT)
    if tier in _FETCH_TIERS:
        return GateDecision(True, "checked", tier, reason, registry_title)
    if tier in _DEFECT_TIERS:
        return GateDecision(False, "reference_defect", tier, reason, registry_title)
    if tier == "TITLE_MISSING":
        reason = NO_TITLE_REASON
    return GateDecision(False, "reference_held", tier, reason, registry_title)


def _one_line(text: str) -> str:
    return " ".join(text.replace("|", "/").split())


def write_reference_check_file(articles_dir, items: list[tuple[str, str]]) -> Path | None:
    """Write .discovery/reference_check.md, one list item per held or defective DOI, in the shape
    `python -m reference_checker.review raise` reads. With nothing to list, remove a stale file and return None."""
    path = Path(articles_dir) / ".discovery" / "reference_check.md"
    if not items:
        path.unlink(missing_ok=True)
        return None
    lines = ["# DOIs not fetched: held or defective references", "",
             "Turn these into review items and defects on the review page with:", "",
             f"    python -m reference_checker.review raise \"{path}\"", ""]
    for citation, doi in items:
        lines.append(f"- {_one_line(citation) or '(no citation text)'} https://doi.org/{doi}")
    lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path
