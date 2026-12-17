"""
text_match.py
Plain-text normalization shared by reconcile_needs_manual.py and
audit_metadata.py -- promoted out to a small standalone module (rather
than one importing it from the other) specifically because
reconcile_needs_manual.py's own main() now calls into audit_metadata.py
(spec S2), which would otherwise create an import cycle.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize(text: str) -> str:
    """Lower-case letters and digits only. NFKC first, so a ligature in converted text ("con\ufb02ict") still
    matches the plain word."""
    return _NON_ALNUM_RE.sub("", unicodedata.normalize("NFKC", text).lower())


def find_converted_md_files(articles_dir) -> list[Path]:
    """processed_outputs/*.md only -- excludes the *_pages_cache.json
    sidecars process_pdf() writes alongside them."""
    return sorted(Path(articles_dir).glob("**/processed_outputs/*.md"))


def is_confirmed_downloaded(doi: str | None, title: str, md_files: list[Path],
                            doc_ids: tuple[str, ...] = ()) -> Path | None:
    """Returns the matching .md path if this paper's real content is
    found among the converted files -- a DOI substring match first
    (unambiguous when present), a normalized-title substring match as
    fallback for papers that don't print their DOI in the visible text.
    `doc_ids` are issuer document numbers (e.g. "GAO-21-140") for entries with no DOI; one printed in the text
    counts like a DOI. None means still needs a manual download."""
    normalized_title = normalize(title) if title else None
    for md_path in md_files:
        content = md_path.read_text(encoding="utf-8", errors="ignore")
        if doi and doi.lower() in content.lower():
            return md_path
        if any(d and d.lower() in content.lower() for d in doc_ids):
            return md_path
        if normalized_title and normalized_title in normalize(content):
            return md_path
    return None
