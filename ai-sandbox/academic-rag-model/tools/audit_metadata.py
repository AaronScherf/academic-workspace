#!/usr/bin/env python3
"""
audit_metadata.py
Re-checks each converted journal article's folder, tags, title, and
authors against its real full text and fresh OpenAlex data -- the gap
flagged in docs/status/2026-09-01-journal-discovery-status.md point 6:
.meta.json sidecars are written once at discovery time and never
revisited, and reconcile_needs_manual.py's folder/content preview was
read-only. Design: docs/superpowers/specs/2026-09-02-metadata-folder-audit-design.md.

Folder policy. The corpus mixes topic folders (economics/) and project folders (abca-benefit-cost/), and neither
is "correct", so by default the audit never moves a paper. A mismatch between a paper's folder and its top OpenAlex
topic is recorded as `folder_suggestion` on its manifest entry and counted. Moving is opt-in:
    python -m tools.audit_metadata --reorganize topic     # move unpinned papers to their topic folder
    python -m tools.audit_metadata --move FOLDER KEY... [--project SLUG]   # move papers anywhere; tag them with a project
A converted paper loose in the articles root (no folder) is always filed under its topic folder ("misc" when none).
Papers in a folder listed in .discovery/project_folders.json, with `projects` on their manifest entry, or with
`research_profile.projects` on their card (the literature profile's project tag), are pinned: never
suggested or moved by --reorganize.

Loose papers (PDFs no manifest entry claims): by default only a DOI printed in the paper is looked up. Title search
(OpenAlex, then Crossref) is slow and often finds nothing, so it needs `--deep-match` (run it overnight; it is bounded
per paper and by `--loose-max-minutes`). Papers not identified go to the review queue (.discovery/loose_review.json).

Two ways to run this: automatically, chained onto the end of
reconcile_needs_manual.py's own run (the normal way this runs day to
day); or standalone for a forced full re-audit:
    python -m tools.audit_metadata --recheck-all
"""
from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from core.env.gemini_utils import load_dotenv_override
from reference_checker.checker import DOI as _DOI_RE, check, clean_identifier, strict_tier
from discovery.discover_journal_articles import loose_match
from discovery.discover_journal_articles.discovery import (
    resolve_work_by_doi, resolve_work_by_title, resolve_work_by_title_crossref,
)
from discovery.discover_journal_articles.reference_gate import make_client
from discovery.discover_journal_articles.manifest import (
    is_journal_like, is_pinned, is_title_key, load_manifest, load_project_folders, manifest_path, project_folders_path,
    save_manifest,
)
from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.projects import check_slug, folder_project, merge_projects, tag_sidecar
from discovery.discover_journal_articles.text_match import normalize
from discovery.discover_journal_articles.topic_routing import sanitize_topic_name
from discovery.discover_journal_articles.worklist import write_metadata_audit_flags_worklist
from core.indexer.index_card import compute_file_id, find_card_by_file_id, move_card

# Mirrors indexer/retag.py's own _FRONTMATTER_RE/_TAGS_LINE_RE exactly -- a
# deliberate small duplication rather than importing private names from
# retag.py, matching the pattern this module already follows for
# reconcile_needs_manual.py's own regex constants.
_FRONTMATTER_RE = re.compile(r"\A(---\n.*?\n---\n)", re.DOTALL)
_TAGS_LINE_RE = re.compile(r"(?m)^tags:.*$")


def select_audit_targets(manifest: dict, recheck_all: bool) -> list[tuple[str, dict]]:
    targets = []
    for key, entry in manifest.items():
        if entry.get("status") not in ("fetched", "downloaded"):
            continue
        if not recheck_all and entry.get("audited_at"):
            continue
        targets.append((key, entry))
    return targets


def resolve_paper_paths(articles_dir, key: str, entry: dict) -> tuple[Path | None, Path | None]:
    """Returns (pdf_path, md_path) for a paper already known to be
    fetched/downloaded. A fetched entry's paths are deterministic from
    its manifest key (mirrors topic_routing.pdf_filename()'s own
    derivation, since the manifest key is already
    `work.doi or work.openalex_id`, the same precedence pdf_filename()
    uses). A downloaded (manually-placed) entry's PDF filename is
    arbitrary, so its path is derived from matched_md_path, which
    reconcile_needs_manual.py's content-matching already recorded --
    process_pdf() names a manually-downloaded file's .md after that
    PDF's own (arbitrary) stem, so the relationship is recoverable."""
    if entry.get("status") == "downloaded":
        matched = entry.get("matched_md_path")
        if not matched:
            return None, None
        md_path = Path(matched)
        pdf_path = md_path.parent.parent / f"{md_path.stem}.pdf"
        return pdf_path, md_path

    folder = entry.get("folder")
    if not folder:
        return None, None
    stem = sanitize_topic_name(key)[:80] or "paper"
    pdf_path = Path(articles_dir) / folder / f"{stem}.pdf"
    md_path = Path(articles_dir) / folder / "processed_outputs" / f"{stem}.md"
    return pdf_path, md_path


def check_title(entry: dict, text: str) -> dict | None:
    title = entry.get("title")
    if not title:
        return None
    if normalize(title) in normalize(text):
        return None
    excerpt = " ".join(text.split())[:200]
    return {"type": "title_mismatch",
            "detail": f'stored title "{title}" not found in text (excerpt: "{excerpt}")'}


def check_authors(entry: dict, text: str) -> dict | None:
    authors = entry.get("authors") or []
    if not authors:
        return None
    normalized_text = normalize(text)
    for author in authors:
        surname = author.strip().split()[-1] if author.strip() else ""
        if surname and normalize(surname) in normalized_text:
            return None
    return {"type": "author_mismatch", "detail": f"none of {authors} found in text"}


_MD_DOI_WINDOW = 3000


def registry_identity_flag(doi: str, authors: list[str], year, title: str, client) -> str | None:
    """None when the registry that issued `doi` confirms this title and these authors; otherwise a flag line.
    The citation is built from the paper's own stored metadata, so this tests whether the DOI belongs to the
    paper it was filed under -- identity only, never claim support."""
    if not title:
        return None
    surnames = [name.split()[-1] for name in authors if name.split()]
    who = (f"{surnames[0]} et al. " if len(surnames) >= 3 else " and ".join(surnames) + " ") if surnames else ""
    citation = f"{who}({year or 'n.d.'}). {title}."
    row = check({"citation": citation, "identifier": doi, "kind": "doi"}, client)
    tier, reason = strict_tier([row])
    if tier in ("CONFIRMED", "DESCRIBED"):
        return None
    registered = ((row.get("registry_answer") or {}).get("record") or {}).get("title") or ""
    return f"registry check {tier}: {reason}" + (f' (registered title: "{registered}")' if registered else "")


def md_doi_flag(manifest_doi: str, md_text: str) -> str | None:
    """Advisory: the converted text prints DOI(s) near its start and none is the manifest's DOI."""
    found = {clean_identifier(m.group()).lower() for m in _DOI_RE.finditer(md_text[:_MD_DOI_WINDOW])}
    if found and manifest_doi.lower() not in found:
        return f"converted text prints {', '.join(sorted(found))} but the manifest DOI is {manifest_doi} (advisory)"
    return None


def _stored_metadata(entry: dict, pdf_path) -> tuple[str, list[str], object]:
    """Title, authors and year from the manifest entry, falling back to the paper's .meta.json sidecar."""
    title, authors, year = entry.get("title"), entry.get("authors"), entry.get("year")
    if not (title and authors) and pdf_path is not None:
        sidecar = Path(pdf_path).with_suffix(".meta.json")
        if sidecar.exists():
            try:
                data = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {}
            title, authors, year = title or data.get("title"), authors or data.get("authors"), year or data.get("year")
    return title or "", authors or [], year


def check_folder(key: str, entry: dict, mailto: str) -> dict:
    if key.startswith("http") or is_title_key(key):
        return {"mismatch": False, "new_folder": None, "error": "non-DOI key, folder check skipped"}
    work = resolve_work_by_doi(key, mailto)
    if work is None:
        return {"mismatch": False, "new_folder": None, "error": "resolve_work_by_doi failed"}
    top_concept = work.concepts[0] if work.concepts else None
    new_folder = sanitize_topic_name(top_concept)
    current_folder = entry.get("folder")
    return {"mismatch": new_folder != current_folder, "new_folder": new_folder, "error": None}


def apply_folder_correction(
    articles_dir, index_root, entry: dict, pdf_path: Path, md_path: Path, new_folder: str,
) -> tuple[Path, Path]:
    """Moves every file belonging to this paper into its corrected
    folder and relocates its index card to match. Lets any filesystem
    or index-update exception propagate -- audit()'s caller (Task 8) is
    responsible for catching it and leaving audited_at unset so the
    paper is retried on the next run, rather than silently left
    half-migrated."""
    dest_folder = Path(articles_dir) / new_folder
    dest_folder.mkdir(parents=True, exist_ok=True)

    file_id = compute_file_id(str(pdf_path))

    new_pdf_path = dest_folder / pdf_path.name
    pdf_path.rename(new_pdf_path)

    meta_path = pdf_path.with_suffix(".meta.json")
    if meta_path.exists():
        meta_path.rename(dest_folder / meta_path.name)

    new_processed_dir = dest_folder / "processed_outputs"
    new_processed_dir.mkdir(exist_ok=True)
    new_md_path = new_processed_dir / md_path.name
    md_path.rename(new_md_path)

    cache_path = md_path.parent / f"{md_path.stem}_pages_cache.json"
    if cache_path.exists():
        cache_path.rename(new_processed_dir / cache_path.name)

    move_card(index_root, file_id, new_folder)
    entry["folder"] = new_folder
    if entry.get("matched_md_path"):  # a downloaded entry finds its transcript through this path
        entry["matched_md_path"] = str(new_md_path)
    return new_pdf_path, new_md_path


def _current_frontmatter_tags(content: str) -> list[str] | None:
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return None
    tags_match = _TAGS_LINE_RE.search(match.group(1))
    if not tags_match:
        return None
    bracket_match = re.search(r"\[(.*)\]", tags_match.group(0))
    if not bracket_match:
        return []
    inner = bracket_match.group(1).strip()
    if not inner:
        return []
    return [t.strip() for t in inner.split(",")]


def check_tag_sync(index_root, pdf_path: Path, md_path: Path) -> dict:
    file_id = compute_file_id(str(pdf_path))
    found = find_card_by_file_id(index_root, file_id)
    if found is None:
        return {"mismatch": False, "index_tags": None, "found_card": False}
    _, card = found
    index_tags = card.get("tags") or []

    content = md_path.read_text(encoding="utf-8")
    current_tags = _current_frontmatter_tags(content)
    if current_tags is None:
        return {"mismatch": False, "index_tags": index_tags, "found_card": True}

    return {"mismatch": sorted(current_tags) != sorted(index_tags), "index_tags": index_tags, "found_card": True}


def apply_tag_sync(md_path: Path, tags: list[str]) -> None:
    content = md_path.read_text(encoding="utf-8")
    match = _FRONTMATTER_RE.match(content)
    if not match:
        return
    rendered = "[" + ", ".join(tags) + "]"
    new_frontmatter = _TAGS_LINE_RE.sub(f"tags: {rendered}", match.group(1), count=1)
    md_path.write_text(new_frontmatter + content[match.end():], encoding="utf-8")


def _card_has_projects(index_root, pdf_path) -> bool:
    """True when the paper's card carries a project tag (set by the literature profile's `project` command)."""
    found = find_card_by_file_id(index_root, compute_file_id(str(pdf_path)))
    return bool(found and (found[1].get("research_profile") or {}).get("projects"))


def known_pdf_paths(articles_dir, manifest: dict) -> set[Path]:
    """Resolved paths of every PDF a fetched or downloaded manifest entry accounts for."""
    known: set[Path] = set()
    for key, entry in manifest.items():
        if entry.get("status") in ("fetched", "downloaded"):
            pdf_path, _ = resolve_paper_paths(articles_dir, key, entry)
            if pdf_path is not None:
                known.add(pdf_path.resolve())
    return known


def find_loose_papers(articles_dir, manifest: dict) -> list[dict]:
    """PDFs under the articles folder that no manifest entry claims (dropped in by hand, or not yet reconciled).
    Each row: path (relative), `where` ("root" or its folder), and `state`: "not_transcribed" (convert it, then
    reconcile) or "needs_categorizing" (transcribed, but no list entry matches, so the audit cannot file it)."""
    from pipelines.convert_journal_articles.convert_journal_articles import discover_pdf_files

    root = Path(articles_dir).resolve()
    known = known_pdf_paths(articles_dir, manifest)
    rows = []
    for pdf in discover_pdf_files(str(articles_dir)):
        pdf = Path(pdf).resolve()
        if pdf in known:
            continue
        transcribed = (pdf.parent / "processed_outputs" / f"{pdf.stem}.md").exists()
        rel = pdf.relative_to(root)
        rows.append({"path": rel.as_posix(), "where": "root" if pdf.parent == root else pdf.parent.name,
                     "state": "needs_categorizing" if transcribed else "not_transcribed"})
    return rows


def write_loose_papers_report(articles_dir, rows: list[dict]) -> Path:
    path = Path(articles_dir) / "loose_papers.md"
    ledger = loose_match.load_ledger(articles_dir)
    rows = [r for r in rows if ledger.get(r["path"], {}).get("choice") != "leave"]
    todo = {"not_transcribed": [r for r in rows if r["state"] == "not_transcribed"],
            "needs_categorizing": [r for r in rows if r["state"] == "needs_categorizing"]}
    lines = ["# Loose papers", "",
             "PDFs in the journal-articles folder that no discovery list entry claims. Regenerated by every audit.", ""]
    lines += [f"## Not transcribed yet ({len(todo['not_transcribed'])})", "",
              "Run `convert_journal_articles`, then `reconcile_needs_manual`; a paper matching a list entry is then",
              "claimed, and a paper in the folder root is filed under its topic. Papers in a folder keep that folder.", ""]
    lines += [f"- `{r['path']}` ({r['where']})" for r in todo["not_transcribed"]] or ["- (none)"]
    lines += ["", f"## Transcribed, needs your review ({len(todo['needs_categorizing'])})", "",
              "The audit read each paper's own text and could not identify it with certainty. Each is queued for a",
              "review (accept the proposal, name the DOI, or leave it); until then it is not filed or checked.", ""]
    for r in todo["needs_categorizing"]:
        item = ledger.get(r["path"], {})
        prop = item.get("proposal")
        guess = f" Proposal: \"{prop['title']}\" ({prop['year']}), DOI {prop['doi']}." if prop else ""
        lines.append(f"- `{r['path']}` ({r['where']}): {item.get('reason', 'not examined (no contact email)')}.{guess}")
    if not todo["needs_categorizing"]:
        lines.append("- (none)")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def move_paper(articles_dir, index_root, key: str, new_folder: str, project: str | None = None) -> tuple[Path, Path]:
    """Moves one converted paper (PDF, sidecar, output, card) to `new_folder` and records it in the manifest.
    The explicit way to reorganize by project or by topic; apart from filing a paper that has no folder, nothing
    else moves a paper by default. `project` is a project slug: the paper is tagged with it (manifest, sidecar, card) and the folder is
    listed as a project folder."""
    manifest_file = manifest_path(articles_dir)
    manifest = load_manifest(manifest_file)
    entry = manifest[key]
    pdf_path, md_path = resolve_paper_paths(articles_dir, key, entry)
    if pdf_path is None or md_path is None or not md_path.exists():
        raise FileNotFoundError(f"{key}: converted .md not found, nothing to move")
    new_folder = sanitize_topic_name(new_folder)
    moved = apply_folder_correction(articles_dir, index_root, entry, pdf_path, md_path, new_folder)
    entry.pop("folder_suggestion", None)
    if project:
        entry["projects"] = merge_projects(entry.get("projects"), [project])
        write_json_atomic(project_folders_path(articles_dir), sorted(load_project_folders(articles_dir) | {new_folder}))
        tag_sidecar(moved[0], [project])
    save_manifest(manifest_file, manifest)
    if project:  # after the manifest is saved: the card update is best effort
        from pipelines.convert_journal_articles.identity import attach_identity

        attach_identity(moved[0], index_root)
    return moved


def match_loose_papers(articles_dir, manifest: dict, mailto: str, deep: bool = False,
                       max_seconds: float | None = None) -> dict:
    """Adopts each transcribed loose paper the registry identifies from the paper's own text (loose_match.identify);
    queues the rest for review. Mutates `manifest` (the caller saves it).

    By default only a DOI printed in the paper is looked up (seconds per paper). `deep=True` also searches titles in
    OpenAlex and Crossref, which is slow: each paper gets a time budget (loose_match.DEFAULT_PAPER_BUDGET_SECONDS)
    and the whole run stops searching after `max_seconds`; papers not reached are retried on the next deep run."""
    import time

    counts = {"loose_matched": 0, "loose_for_review": 0}
    deadline = time.monotonic() + max_seconds if (deep and max_seconds) else None
    ledger = loose_match.load_ledger(articles_dir)
    for row in find_loose_papers(articles_dir, manifest):
        pdf = Path(articles_dir) / row["path"]
        md = pdf.parent / "processed_outputs" / f"{pdf.stem}.md"
        if row["state"] != "needs_categorizing" or ledger.get(row["path"], {}).get("choice"):
            continue
        try:
            work, proposal, reason = loose_match.identify(
                md.read_text(encoding="utf-8", errors="ignore"), mailto,
                resolve_doi=resolve_work_by_doi, resolve_title=resolve_work_by_title,
                resolve_title_registry=resolve_work_by_title_crossref, search_titles=deep, deadline=deadline)
        except Exception as exc:  # a lookup failure must not stop the audit; the paper is retried next run
            print(f"  [warn] loose paper {row['path']}: lookup failed ({exc}); will retry next run")
            continue
        if work is not None and loose_match.adopt(manifest, articles_dir, pdf, md, work, reason) is not None:
            print(f"  [loose] {row['path']}: identified as {work.title!r} ({reason})")
            counts["loose_matched"] += 1
        else:
            loose_match.register(articles_dir, row["path"], proposal or work,
                                 reason if work is None else "that paper already has files in the corpus (a duplicate?)")
            counts["loose_for_review"] += 1
    return counts


def audit(articles_dir, index_root, mailto: str, recheck_all: bool = False, client=None,
          folder_policy: str = "report", match_loose: bool = True, deep_match: bool = False,
          loose_max_seconds: float | None = None) -> dict:
    """`client` (a reference_checker RegistryClient) switches on the registry identity check; without it no
    registry is contacted. `folder_policy`: "report" (default) records a topic-folder mismatch as
    `folder_suggestion` and moves nothing; "topic" moves unpinned papers to their topic folder."""
    project_folders = load_project_folders(articles_dir)
    manifest_file = manifest_path(articles_dir)
    manifest = load_manifest(manifest_file)
    loose_counts = {"loose_matched": 0, "loose_for_review": 0}
    if match_loose and mailto:
        loose_counts = match_loose_papers(articles_dir, manifest, mailto, deep=deep_match,
                                          max_seconds=loose_max_seconds)
        if loose_counts["loose_matched"]:
            save_manifest(manifest_file, manifest)
    targets = select_audit_targets(manifest, recheck_all)

    counts = {"audited": 0, "folder_corrections": 0, "folder_suggestions": 0, "tag_syncs": 0, "flagged": 0,
              "skipped": 0, **loose_counts}

    for key, entry in targets:
        pdf_path, md_path = resolve_paper_paths(articles_dir, key, entry)
        label = entry.get("title") or key
        if pdf_path is None or md_path is None or not md_path.exists():
            print(f"  [skip] {label}: converted .md not found")
            counts["skipped"] += 1
            continue

        try:
            # The folder the files are really in (a hand-downloaded paper's manifest folder can be stale).
            on_disk_folder = pdf_path.parent.name
            # A paper loose in the articles root has no folder yet: that one the audit always files.
            unassigned = pdf_path.parent.resolve() == Path(articles_dir).resolve()
            pinned = is_pinned(entry, on_disk_folder, project_folders) or _card_has_projects(index_root, pdf_path)
            if pinned and not unassigned:
                entry.pop("folder_suggestion", None)
                folder_result = {"error": None, "mismatch": False}
            else:
                folder_result = check_folder(key, {**entry, "folder": None if unassigned else on_disk_folder}, mailto)
                if unassigned and folder_result["error"]:  # no topic to file it under (non-DOI key, lookup failed)
                    folder_result = {"error": None, "mismatch": True, "new_folder": "misc"}
            if folder_result["error"]:
                print(f"  [warn] {label}: folder check skipped ({folder_result['error']})")
            elif folder_result["mismatch"] and (folder_policy == "topic" or unassigned):
                pdf_path, md_path = apply_folder_correction(
                    articles_dir, index_root, entry, pdf_path, md_path, folder_result["new_folder"],
                )
                entry.pop("folder_suggestion", None)
                print(f"  [folder] {label}: {'(no folder)' if unassigned else on_disk_folder} -> "
                      f"{folder_result['new_folder']}")
                counts["folder_corrections"] += 1
            elif folder_result["mismatch"]:
                entry["folder_suggestion"] = folder_result["new_folder"]
                counts["folder_suggestions"] += 1
            else:
                entry.pop("folder_suggestion", None)
        except Exception as exc:
            # Broad on purpose: a failure anywhere in apply_folder_correction
            # (a file-move permission error, or move_card() failing after
            # files already moved) must never crash the whole run or leave
            # audited_at set on a half-migrated paper -- it just gets
            # retried on the next run, whatever the exact exception type.
            print(f"  [error] {label}: folder correction failed ({exc}); will retry next run")
            counts["skipped"] += 1
            continue

        slug = folder_project(pdf_path)  # a paper sitting in a project folder carries that project's tag
        if slug and slug not in (entry.get("projects") or []):
            from pipelines.convert_journal_articles.identity import attach_identity

            entry["projects"] = merge_projects(entry.get("projects"), [slug])
            tag_sidecar(pdf_path, [slug])
            attach_identity(pdf_path, index_root)  # copies the sidecar's projects onto the card
            print(f"  [project] {label}: tagged {slug}")

        if entry.get("matched_by") == "loose_audit" and not entry.get("identity_stamped"):
            from pipelines.convert_journal_articles.identity import attach_identity

            entry["identity_stamped"] = bool(attach_identity(pdf_path, index_root))

        tag_result = check_tag_sync(index_root, pdf_path, md_path)
        if not tag_result["found_card"]:
            print(f"  [warn] {label}: no index card found, tag-sync check skipped")
        elif tag_result["mismatch"]:
            apply_tag_sync(md_path, tag_result["index_tags"])
            print(f"  [tags] {label}: synced to {tag_result['index_tags']}")
            counts["tag_syncs"] += 1

        text = md_path.read_text(encoding="utf-8", errors="ignore")
        flags = [f for f in (check_title(entry, text), check_authors(entry, text)) if f]
        if not key.startswith("http") and not is_title_key(key) and is_journal_like(key, entry):
            if client is not None:
                title, authors, year = _stored_metadata(entry, pdf_path)
                detail = registry_identity_flag(key, authors, year, title, client)
                if detail:
                    flags.append({"type": "registry_identity", "detail": detail})
            detail = md_doi_flag(key, text)
            if detail:
                flags.append({"type": "md_doi_mismatch", "detail": detail})

        entry["audited_at"] = datetime.now(timezone.utc).isoformat()
        if flags:
            entry["audit_flags"] = flags
            counts["flagged"] += 1
            print(f"  [flag] {label}: {', '.join(f['type'] for f in flags)}")
        elif "audit_flags" in entry:
            del entry["audit_flags"]
        counts["audited"] += 1

    save_manifest(manifest_file, manifest)
    write_metadata_audit_flags_worklist(manifest, articles_dir)
    loose = find_loose_papers(articles_dir, manifest)
    write_loose_papers_report(articles_dir, loose)
    counts["loose_papers"] = len(loose)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_articles_dir = Path(__file__).resolve().parent.parent.parent / "research" / "journal-articles"
    default_index_root = Path(__file__).resolve().parent.parent.parent / "research"
    parser.add_argument("--articles-dir", default=str(default_articles_dir))
    parser.add_argument("--index-root", default=str(default_index_root))
    parser.add_argument("--recheck-all", action="store_true")
    parser.add_argument("--reorganize", choices=["topic"],
                        help="Move unpinned papers whose folder differs from their top topic into the topic folder. "
                             "Without this the audit only records a folder_suggestion.")
    parser.add_argument("--skip-loose-match", action="store_true",
                        help="Do not try to identify loose papers (no OpenAlex lookups for them).")
    parser.add_argument("--deep-match", action="store_true",
                        help="Also search titles in OpenAlex and Crossref for loose papers that print no DOI. Slow "
                             "(minutes per paper); run it overnight. Without it, only printed DOIs are looked up.")
    parser.add_argument("--loose-max-minutes", type=float, default=120.0, metavar="N",
                        help="With --deep-match: stop title searches after N minutes in total (default 120); papers not "
                             "reached are retried on the next deep run.")
    parser.add_argument("--loose-decisions", metavar="FILE",
                        help="Apply owner decisions to loose papers, then exit: a JSON object {relative pdf path: "
                             "\"accept\" | \"identify:<doi>\" | \"leave\"}.")
    parser.add_argument("--move", nargs="+", metavar=("FOLDER", "KEY"),
                        help="Move converted papers (manifest keys) into FOLDER, then exit: --move FOLDER KEY [KEY ...].")
    parser.add_argument("--project", metavar="SLUG",
                        help="With --move: tag the papers with this project (an independent-research/projects folder "
                             "name), list FOLDER as a project folder, and pin them.")
    args = parser.parse_args()

    load_dotenv_override()
    mailto = os.environ.get("OPENALEX_CONTACT_EMAIL")
    if not mailto:
        print("ERROR: OPENALEX_CONTACT_EMAIL must be set in .env (required by OpenAlex).")
        return

    if args.loose_decisions:
        decisions = json.loads(Path(args.loose_decisions).read_text(encoding="utf-8"))
        for rel, outcome in loose_match.apply_decisions(args.articles_dir, decisions, mailto).items():
            print(f"{outcome:60} {rel}")
        return

    if args.move:
        if len(args.move) < 2:
            parser.error("--move needs a FOLDER and at least one KEY")
        folder, keys = args.move[0], args.move[1:]
        if args.project and check_slug(args.articles_dir, args.project):
            print(check_slug(args.articles_dir, args.project))
        for key in keys:
            try:
                _, new_md = move_paper(args.articles_dir, args.index_root, key, folder, project=args.project)
                print(f"Moved {key} -> {new_md.parent.parent}")
            except (KeyError, FileNotFoundError) as err:
                print(f"  [skip] {key}: {err}")
        return

    result = audit(args.articles_dir, args.index_root, mailto, recheck_all=args.recheck_all, client=make_client(),
                   folder_policy="topic" if args.reorganize == "topic" else "report",
                   match_loose=not args.skip_loose_match, deep_match=args.deep_match,
                   loose_max_seconds=args.loose_max_minutes * 60)
    print(f"\nAudited {result['audited']} paper(s): "
          f"{result['folder_corrections']} folder correction(s), "
          f"{result['folder_suggestions']} folder suggestion(s), {result['loose_papers']} loose paper(s) "
          f"({result['loose_matched']} identified, {result['loose_for_review']} for review; see loose_papers.md), "
          f"{result['tag_syncs']} tag sync(s), {result['flagged']} flagged, "
          f"{result['skipped']} skipped.")


if __name__ == "__main__":
    main()
