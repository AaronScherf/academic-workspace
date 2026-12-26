"""Links manually downloaded papers to their needs-manual list entries: sidecar plus card identity.

Auto-fetched papers get a `<paper>.meta.json` sidecar at fetch time, and the converter stamps its DOI, year and
OpenAlex topics onto the paper's index card from that sidecar. A paper the owner downloads by hand has no sidecar,
and reconciliation only marked its list entry "downloaded", so its card never got an identity (38 of 49 papers in
voi-trial-design, 2026-12-16). This writes the missing sidecar from the list entry, and optionally stamps the card.

The pairing is deliberately stricter than reconciliation's "downloaded" check. That check accepts a DOI or title
anywhere in the converted text, so a paper that cites another paper matches the cited one (19 Markdown files were
claimed by several entries). Here the DOI or title must appear in the paper's opening, and exactly one list entry
may match; anything else is reported, never guessed.

    python -m discovery.discover_journal_articles.manual_identity --articles-dir <journal-articles> --plan
    python -m discovery.discover_journal_articles.manual_identity --articles-dir <journal-articles> --index-root <research>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.manifest import entry_kind, is_dataset_entry, is_title_key, load_manifest, manifest_path
from discovery.discover_journal_articles.text_match import find_converted_md_files, normalize

HEADER_CHARS = 6000
_MIN_TITLE_CHARS = 25  # shorter titles are too generic to identify a paper by
_MANUAL_STATUSES = ("needs_manual", "downloaded")
SOURCE_TIER = "manual_download"


_SPECIFIC_TITLE_WORDS = 6  # a title this long is specific enough to identify a paper wherever it appears
_COVER_BLOCKS = 8  # a shorter title must stand alone as one of the first blocks of the text


def _title_matches(title: str, text: str, head: str) -> bool:
    """A long title found anywhere in the opening identifies the paper. A short one ("The Humanitarian-Development-
    Peace Nexus") also turns up inside other papers on the topic, so it counts only as its own block on the cover
    (the whole block, wrapped over lines), never inside a longer title or running prose."""
    wanted = normalize(title)
    if len(title.split()) >= _SPECIFIC_TITLE_WORDS:
        return wanted in normalize(head)
    body = text.split("\n---", 1)[1] if text.startswith("---") and "\n---" in text else text
    blocks = [b for b in re.split(r"\n\s*\n", body) if b.strip() and not b.lstrip().startswith("<!--")]
    for line in body[:HEADER_CHARS].splitlines():  # JSTOR-style "Chapter Title: ..." line
        labelled = re.match(r"^\s*[\w ]*title\s*:\s*(.+)$", line, re.IGNORECASE)
        if labelled and normalize(labelled.group(1)) == wanted:
            return True
    for block in blocks[:_COVER_BLOCKS]:
        found = normalize(block)
        if wanted in found and len(wanted) / len(found) >= 0.9:
            return True
    return False


def header_match(doi: str | None, title: str | None, text: str) -> bool:
    """True when the DOI or the title appears in the opening of the paper's text."""
    head = text[:HEADER_CHARS]
    if doi and doi.lower() in head.lower():
        return True
    return bool(title) and len(title) > _MIN_TITLE_CHARS and _title_matches(title, text, head)


def _doi_of(key: str, entry: dict) -> str | None:
    if not key.startswith("http") and not is_title_key(key):
        return key
    url = entry.get("doi_url") or ""
    return url.split("doi.org/", 1)[1] if "doi.org/" in url else None


def unique_entry(text: str, manifest: dict) -> tuple[str, dict] | None:
    """The one needs-manual/downloaded list entry whose DOI or title opens this paper, else None."""
    hits = [(k, e) for k, e in manifest.items()
            if e.get("status") in _MANUAL_STATUSES and e.get("work_type") != "dataset"
            and not is_dataset_entry(e) and header_match(_doi_of(k, e), e.get("title"), text)]
    return hits[0] if len(hits) == 1 else None


def pdf_for(md_path: Path) -> Path | None:
    pdf = md_path.parent.parent / f"{md_path.stem}.pdf"
    return pdf if pdf.is_file() else None


def sidecar_data(key: str, entry: dict) -> dict:
    """Same shape metadata_sidecar.write_sidecar writes for an auto-fetched paper."""
    return {
        "title": entry.get("title"), "authors": entry.get("authors") or [], "year": entry.get("year"),
        "doi": _doi_of(key, entry), "openalex_id": entry.get("openalex_id"), "concepts": [], "topics": [],
        "source_tier": SOURCE_TIER, "relevance_score": None, "page_count": None,
        "kind": entry_kind(key, entry),
        **{k: entry[k] for k in ("issuer", "issuer_doc_id", "url", "projects", "reference_check_note") if entry.get(k)},
    }


def stamp_manual_downloads(articles_dir, manifest: dict, index_root=None, plan: bool = False) -> dict:
    """Writes a missing sidecar for each converted paper that matches exactly one list entry; an existing sidecar
    is never overwritten. With `index_root` (caller holds the corpus write lock) it also stamps each paper's card
    from its sidecar. `plan=True` counts without writing. Returns counts only."""
    from pipelines.convert_journal_articles.identity import attach_identity

    counts = {"written": 0, "existing": 0, "ambiguous": 0, "unmatched": 0, "no_pdf": 0, "stamped": 0, "no_card": 0}
    for md in find_converted_md_files(articles_dir):
        pdf = pdf_for(md)
        if pdf is None:
            counts["no_pdf"] += 1
            continue
        side = pdf.with_suffix(".meta.json")
        if side.exists():
            counts["existing"] += 1
        else:
            text = md.read_text(encoding="utf-8", errors="ignore")
            found = unique_entry(text, manifest)
            if found is None:
                head_hits = sum(1 for k, e in manifest.items() if e.get("status") in _MANUAL_STATUSES
                                and not is_dataset_entry(e) and header_match(_doi_of(k, e), e.get("title"), text))
                counts["ambiguous" if head_hits > 1 else "unmatched"] += 1
                continue
            counts["written"] += 1
            if not plan:
                write_json_atomic(side, sidecar_data(*found))
        if index_root is not None and not plan and side.exists():
            counts["stamped" if attach_identity(pdf, index_root) else "no_card"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Write sidecars for manually downloaded papers and stamp their cards.")
    parser.add_argument("--articles-dir", required=True, help="The journal-articles folder (holds .discovery/seen.json).")
    parser.add_argument("--index-root", default=None, help="The research folder holding .index/. Omit to write sidecars only.")
    parser.add_argument("--plan", action="store_true", help="Count what would be written. No writes.")
    args = parser.parse_args()
    manifest = load_manifest(manifest_path(args.articles_dir))
    if args.plan or args.index_root is None:
        print(json.dumps(stamp_manual_downloads(args.articles_dir, manifest, plan=args.plan), indent=2))
        return
    from core.env.corpus_write_lock import corpus_write_lock

    with corpus_write_lock([args.index_root], "manual download identity"):
        print(json.dumps(stamp_manual_downloads(args.articles_dir, manifest, index_root=args.index_root), indent=2))


if __name__ == "__main__":
    main()
