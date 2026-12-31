"""
worklist.py
Generates a clickable Markdown worklist of needs_manual papers from the
dedup manifest, per user request 2026-09-02: after a discovery run, a
scannable list of what still needs a manual browser download -- with a
real link, a checkbox to track progress, and exactly which auto-created
topic folder to save each PDF into, so convert_journal_articles.py picks
it up automatically afterward without the user needing to guess or
re-derive it.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from discovery.discover_journal_articles.datasets import mark_downloaded, write_datasets_registry
from discovery.discover_journal_articles.manifest import (
    entry_kind, is_dataset_entry, is_doi_key, manifest_path, save_manifest)
from discovery.discover_journal_articles.text_match import find_converted_md_files, is_confirmed_downloaded

_CHECKBOX_LINE_RE = re.compile(r"^- \[(x|u| )\] \[(.*?)\]\((\S+)\)")


def _link_for(key: str, entry: dict) -> str:
    if entry.get("doi_url"):
        return entry["doi_url"]
    if key.startswith("http"):
        return key
    if is_doi_key(key):
        return f"https://doi.org/{key}"
    return quote(key, safe=":/#")  # no page: the link only tells rows apart


def _one_line(text) -> str:
    """Text from a registry or a paper, kept to its own line so it cannot forge a row of the worklist."""
    return " ".join(str(text).split())


def _fragment(key: str) -> str:
    return f"#row-{hashlib.sha1(key.encode('utf-8')).hexdigest()[:10]}"


def _row_links(manifest: dict) -> dict[str, str]:
    """key -> the link of its row. Entries that share an address (reports on one landing page) get a fragment each,
    made from the key, so a mark belongs to one row. Every entry counts, listed or not, so a link does not change
    when a neighbour leaves the list."""
    links = {key: _link_for(key, entry) for key, entry in manifest.items()}
    uses = Counter(links.values())
    return {key: link if uses[link] == 1 else link + _fragment(key) for key, link in links.items()}


def _identity_lines(key: str, entry: dict) -> list[str]:
    """Which kind of source a row is. A row with no DOI, or that is not a journal article, says so, with its issuer
    and document number when known, so a mixed list shows what each link is."""
    kind = entry_kind(key, entry)
    no_doi = not is_doi_key(key)
    if not no_doi and kind == "journal_article":
        return []
    parts = (["No DOI"] if no_doi else []) + [kind.replace("_", " ")]
    issuer = " ".join(p for p in (entry.get("issuer"), entry.get("issuer_doc_id")) if p)
    if issuer:
        parts.append(issuer)
    lines = ["  - " + _one_line(" \u00b7 ".join(parts))]
    if no_doi and not key.startswith("http") and not entry.get("doi_url"):
        lines.append("  - No link recorded: search for the title")
    if entry.get("access_note"):
        lines.append(f"  - Access: {_one_line(entry['access_note'])}")
    return lines


def read_marks(manifest: dict, path) -> dict[str, str]:
    """key -> the owner's mark on its row of a worklist file: "x" (ticked) or "u" (decided not relevant). Unmarked
    rows are left out. Regenerating a file must not silently wipe these.

    A row whose plain link now belongs to several entries (written before they shared it) is matched on its title
    too; if that does not settle whose it is, the mark is dropped rather than given to the wrong document."""
    path = Path(path)
    if not path.exists():
        return {}
    by_link: dict[str, str] = {}
    by_title: dict[tuple[str, str], list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = _CHECKBOX_LINE_RE.match(line)
        if match:
            mark, title, link = match.groups()
            by_title.setdefault((link, _one_line(title)), []).append(mark)
            if mark != " ":
                by_link[link] = mark

    links = _row_links(manifest)
    rows = {key: (_link_for(key, entry), _one_line(entry.get("title") or key)) for key, entry in manifest.items()}
    same_row = Counter(rows.values())
    marks: dict[str, str] = {}
    for key, link in links.items():
        if link in by_link:
            marks[key] = by_link[link]
        elif link == rows[key][0] and link + _fragment(key) in by_link:  # written while the link was shared
            marks[key] = by_link[link + _fragment(key)]
        elif link != rows[key][0]:
            found = by_title.get(rows[key], [])
            if len(found) >= same_row[rows[key]] and set(found) in ({"x"}, {"u"}):
                marks[key] = found[0]
    return marks


def _settle_marks(manifest: dict, articles_dir) -> set[str]:
    """Apply the owner's marks on needs_manual_downloads.md to the manifest, and save it when anything changed.

    `[u]` -> status skipped_irrelevant (kept in the manifest, so discovery never offers it again).
    `[x]` confirmed in a converted paper -> status downloaded (a dataset has no transcript: ticking it is enough). An unconfirmed `[x]` stays listed; its key is
    returned so the row can say so."""
    marks = read_marks(manifest, Path(articles_dir) / "needs_manual_downloads.md")
    unconfirmed: set[str] = set()
    changed = False
    md_files = None
    for key, entry in manifest.items():
        if entry.get("status") != "needs_manual" or entry.get("work_type") == "dataset":
            continue
        mark = marks.get(key)
        if mark == "u":
            entry["status"] = "skipped_irrelevant"
            changed = True
        elif mark == "x" and is_dataset_entry(entry):  # a data file has no transcript to confirm it
            mark_downloaded(entry, _link_for(key, entry))
            changed = True
        elif mark == "x":
            if md_files is None:
                md_files = find_converted_md_files(articles_dir)
            match = is_confirmed_downloaded(key if is_doi_key(key) else None, entry.get("title", ""), md_files,
                                            (entry.get("issuer_doc_id") or "",))
            if match:
                entry["status"] = "downloaded"
                entry["matched_md_path"] = str(match)
                changed = True
            else:
                unconfirmed.add(key)
    if changed:
        save_manifest(manifest_path(articles_dir), manifest)
    return unconfirmed


def _write_checkbox_worklist(
    manifest: dict, articles_dir, filename: str, heading_lines: list[str], status_filter: str,
    unconfirmed: set[str] = frozenset(),
) -> Path:
    entries = [
        (key, entry) for key, entry in manifest.items()
        if entry.get("status") == status_filter and entry.get("work_type") != "dataset"
    ]
    entries.sort(key=lambda kv: kv[1].get("title") or kv[0])

    path = Path(articles_dir) / filename
    marks, links = read_marks(manifest, path), _row_links(manifest)

    lines = list(heading_lines) + [""]
    for key, entry in entries:
        title = _one_line(entry.get("title") or key)
        link = links[key]
        folder = entry.get("folder")
        checkbox = "x" if marks.get(key) == "x" else " "
        lines.append(f"- [{checkbox}] [{title}]({link})")
        lines.extend(_identity_lines(key, entry))
        if key in unconfirmed:
            lines.append("  - Ticked, but not found in converted papers yet")
        if folder:
            lines.append(f"  - Save to: `research/journal-articles/{folder}/`")
        else:
            lines.append("  - Save to: `research/journal-articles/misc/` (no folder recorded yet)")
        if entry.get("relevance_score") is not None:
            note = " (scored from title only, no abstract)" if entry.get("scored_from") == "title" else ""
            lines.append(f"  - Relevance score: {entry['relevance_score']:.2f}{note}")
        if "cites_seed" in entry:
            seeds = entry["cites_seed"]
            seeds = ", ".join(map(str, seeds)) if isinstance(seeds, (list, tuple)) else seeds
            lines.append(f"  - Cites: {_one_line(seeds)}")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_needs_manual_worklist(manifest: dict, articles_dir) -> Path:
    heading = [
        "# Papers needing manual download",
        "",
        "Auto-fetch couldn't reach these (gated, bot-blocked, or otherwise",
        "unavailable to a scripted request). Open each link in your own",
        "authenticated browser, download the PDF, and save it into the",
        "folder listed underneath -- `convert_journal_articles.py` picks up",
        "anything sitting there automatically. Check a box to track your own",
        "progress (x = downloaded, u = not relevant, skip it for good); once a",
        "ticked download is confirmed in a converted paper, or a row is marked",
        "u, the entry leaves this list on the next regeneration.",
    ]
    unconfirmed = _settle_marks(manifest, articles_dir)
    write_datasets_registry(manifest, articles_dir)
    try:  # sidecars only (no index writes); best effort, never blocks the worklist
        from discovery.discover_journal_articles.manual_identity import stamp_manual_downloads

        stamp_manual_downloads(articles_dir, manifest)
    except Exception as err:
        print(f"WARNING: manual-download identity step failed ({err}); the worklist is unaffected.")
    return _write_checkbox_worklist(manifest, articles_dir, "needs_manual_downloads.md", heading, "needs_manual",
                                    unconfirmed)


def write_snowball_candidates_worklist(manifest: dict, articles_dir) -> Path:
    heading = [
        "# Snowball-sampled candidates awaiting review",
        "",
        "Found by following citations from papers already in your corpus,",
        "via OpenAlex's own citation graph, then narrowed by your",
        "--relevance-prompt. Nothing here has been downloaded yet. Check the",
        "papers you actually want, then run:",
        "",
        "    python -m discovery.discover_journal_articles.snowball confirm",
        "",
        "to fetch just those.",
    ]
    return _write_checkbox_worklist(manifest, articles_dir, "snowball_candidates.md", heading, "proposed")


def write_metadata_audit_flags_worklist(manifest: dict, articles_dir) -> Path:
    entries = [(key, entry) for key, entry in manifest.items() if entry.get("audit_flags")]
    entries.sort(key=lambda kv: kv[1].get("title") or kv[0])

    path = Path(articles_dir) / "metadata_audit_flags.md"
    marks, links = read_marks(manifest, path), _row_links(manifest)

    lines = [
        "# Papers flagged by the metadata/folder audit",
        "",
        "audit_metadata.py found a mismatch it can't safely auto-correct --",
        "each needs a human look. Resolve by hand (fix the sidecar, re-file,",
        "whatever's right), then run `python -m tools.audit_metadata --recheck-all`",
        "to clear the flag once it no longer reproduces. Checking a box here",
        "only tracks your own review progress; it does not clear the flag.",
        "",
    ]
    for key, entry in entries:
        title = _one_line(entry.get("title") or key)
        link = links[key]
        checkbox = "x" if marks.get(key) == "x" else " "
        lines.append(f"- [{checkbox}] [{title}]({link})")
        for flag in entry["audit_flags"]:
            lines.append(f"  - **{flag['type']}**: {_one_line(flag['detail'])}")
    lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
