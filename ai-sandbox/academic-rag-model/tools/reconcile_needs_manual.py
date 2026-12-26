#!/usr/bin/env python3
"""
reconcile_needs_manual.py
Cross-cutting reconciliation between journal_discovery's dedup manifest
and journal_articles' converted output. Neither subproject calls the
other directly (journal_discovery never invokes conversion; conversion
knows nothing about the discovery manifest) -- this script is the
explicit, human-run bridge between them, per user request 2026-09-02:
confirm which needs_manual papers actually got downloaded and converted
by searching their *real content* (a manually-downloaded PDF's filename
almost never matches anything this pipeline would have generated, so
filename matching isn't viable), mark those resolved, and regenerate
the worklist so it's a living reflection of current status. Also runs
audit_metadata.py's metadata/folder audit automatically as its last
step (skipped with a warning if OPENALEX_CONTACT_EMAIL isn't set) --
see docs/superpowers/specs/2026-09-02-metadata-folder-audit-design.md.

Run after convert_journal_articles.py, from the academic-rag-model root:
    python -m tools.reconcile_needs_manual
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

from tools import audit_metadata
from core.env.gemini_utils import load_dotenv_override
from discovery.discover_journal_articles.manifest import (
    is_dataset_entry, is_title_key, load_manifest, manifest_path, save_manifest)
from discovery.discover_journal_articles.reference_gate import make_client
from discovery.discover_journal_articles.text_match import (  # noqa: F401  (re-exported for callers and tests)
    find_converted_md_files, is_confirmed_downloaded, normalize)
from discovery.discover_journal_articles.manual_identity import stamp_manual_downloads
from discovery.discover_journal_articles.worklist import write_needs_manual_worklist

_FRONTMATTER_RE = re.compile(r"^---\n.*?\n---\n", re.DOTALL)
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def extract_preview(md_path: Path, max_chars: int = 200) -> str:
    """Strips frontmatter and HTML comments (page markers, image
    placeholders) so a human reviewing folder-appropriateness sees real
    paper content, not pipeline bookkeeping."""
    text = md_path.read_text(encoding="utf-8", errors="ignore")
    text = _FRONTMATTER_RE.sub("", text, count=1)
    text = _HTML_COMMENT_RE.sub("", text)
    text = "\n".join(line for line in text.splitlines() if line.strip())
    return text.strip()[:max_chars]


def reconcile(articles_dir) -> dict:
    manifest_file = manifest_path(articles_dir)
    manifest = load_manifest(manifest_file)
    md_files = find_converted_md_files(articles_dir)

    confirmed = []
    still_pending = []
    for key, entry in manifest.items():
        if (entry.get("status") != "needs_manual" or entry.get("work_type") == "dataset"
                or is_dataset_entry(entry)):
            continue
        doi = None if key.startswith("http") or is_title_key(key) else key
        match = is_confirmed_downloaded(doi, entry.get("title", ""), md_files)
        if match:
            entry["status"] = "downloaded"
            entry["matched_md_path"] = str(match)
            confirmed.append((key, entry.get("title"), str(match)))
        else:
            still_pending.append((key, entry.get("title")))

    save_manifest(manifest_file, manifest)
    write_needs_manual_worklist(manifest, articles_dir)
    # Link each manual download to its list entry: sidecar next to the PDF (no index writes here; main() stamps cards).
    identity = stamp_manual_downloads(articles_dir, manifest)
    return {"confirmed": confirmed, "still_pending": still_pending, "md_files_scanned": len(md_files),
            "identity": identity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_articles_dir = Path(__file__).resolve().parent.parent.parent / "research" / "journal-articles"
    default_index_root = Path(__file__).resolve().parent.parent.parent / "research"
    parser.add_argument("--articles-dir", default=str(default_articles_dir))
    parser.add_argument("--index-root", default=str(default_index_root))
    args = parser.parse_args()

    result = reconcile(args.articles_dir)
    identity = result["identity"]
    if Path(args.index_root).is_dir():  # stamp each paper's index card too, under the corpus write lock
        from core.env.corpus_write_lock import corpus_write_lock

        with corpus_write_lock([args.index_root], "manual download identity"):
            identity = stamp_manual_downloads(args.articles_dir, load_manifest(manifest_path(args.articles_dir)),
                                              index_root=args.index_root)

    print(f"Scanned {result['md_files_scanned']} converted .md file(s).\n")
    print(f"Confirmed downloaded ({len(result['confirmed'])}):")
    for key, title, md_path in result["confirmed"]:
        print(f"  - {title or key} -> {md_path}")
    print(f"\nStill needs manual download ({len(result['still_pending'])}):")
    for key, title in result["still_pending"]:
        print(f"  - {title or key}")
    print(f"\nManual-download identity: {identity}")

    load_dotenv_override()
    mailto = os.environ.get("OPENALEX_CONTACT_EMAIL")
    if not mailto:
        print("\nAudit step skipped: set OPENALEX_CONTACT_EMAIL to enable it.")
        return

    audit_result = audit_metadata.audit(args.articles_dir, args.index_root, mailto, recheck_all=False,
                                        client=make_client())
    print(f"\nAudited {audit_result['audited']} paper(s): "
          f"{audit_result['folder_corrections']} folder correction(s), "
          f"{audit_result['tag_syncs']} tag sync(s), {audit_result['flagged']} flagged, "
          f"{audit_result['skipped']} skipped.")


if __name__ == "__main__":
    main()
