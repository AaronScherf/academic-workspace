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


_PAGE_MARKER_RE = re.compile(r"<!--\s*page\s+\d+\s*-->", re.IGNORECASE)
FRONT_MATTER_PAGES = 2
FRONT_MATTER_CHARS = 6000  # for a transcript with no page markers


def front_matter_text(content: str) -> str:
    """The part of a transcript that says what the document is: its frontmatter and first two pages. A title
    or DOI further in is a citation of another work (reference lists, footnotes), not the document itself."""
    markers = list(_PAGE_MARKER_RE.finditer(content))
    if not markers:
        return content[:FRONT_MATTER_CHARS]
    if len(markers) <= FRONT_MATTER_PAGES:
        return content
    return content[:markers[FRONT_MATTER_PAGES].start()]


def is_confirmed_downloaded(doi: str | None, title: str, md_files: list[Path],
                            doc_ids: tuple[str, ...] = ()) -> Path | None:
    """Returns the matching .md path if a converted file IS this paper: its front matter (frontmatter plus the
    first two pages, see `front_matter_text`) carries the DOI, or an issuer document number, or the normalized
    title. Matching anywhere in the text confirmed papers that another paper merely cites. `doc_ids` are issuer
    document numbers (e.g. "GAO-21-140") for entries with no DOI. None means still needs a manual download."""
    normalized_title = normalize(title) if title else None
    for md_path in md_files:
        content = front_matter_text(md_path.read_text(encoding="utf-8", errors="ignore"))
        lowered = content.lower()
        if doi and doi.lower() in lowered:
            return md_path
        if any(d and d.lower() in lowered for d in doc_ids):
            return md_path
        if normalized_title and normalized_title in normalize(content):
            return md_path
    return None
