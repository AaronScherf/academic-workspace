"""
datasets.py
Datasets are sources too: recorded by add_sources with kind `dataset` (no DOI; the entry carries its issuer, any
document number and the source URL), downloaded by hand into the listed folder, and kept exactly as downloaded.
Nothing here converts, opens or renames a data file.

`datasets.md` (written next to needs_manual_downloads.md) is the dataset registry: what each dataset is, where it
comes from, whether and when it was downloaded, and where the file lives. A ticked `[x]` row on the worklist flips a
dataset to `downloaded` (source and date recorded); this module records the file itself:

    python -m discovery.discover_journal_articles.datasets register <source URL or key> <path to the downloaded file>
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

from discovery.discover_journal_articles.atomic_io import write_bytes_atomic
from discovery.discover_journal_articles.manifest import (
    canonical_url, find_existing, is_dataset_entry, load_manifest, manifest_path, save_manifest,
)

REGISTRY_FILENAME = "datasets.md"
NOT_RECORDED = "file location not recorded"


def mark_downloaded(entry: dict, source_url: str) -> None:
    """Flip a dataset entry to downloaded, keeping the first download date and source if already recorded."""
    entry["status"] = "downloaded"
    entry.setdefault("downloaded_from", entry.get("url") or source_url)
    entry.setdefault("downloaded_on", date.today().isoformat())


def _entry_lines(entry: dict, key: str) -> list[str]:
    source = entry.get("url") or key
    lines = [f"- [{entry.get('title') or key}]({source})"]
    issuer = " ".join(p for p in (entry.get("issuer"), entry.get("issuer_doc_id")) if p)
    if issuer:
        lines.append(f"  - Issuer: {issuer}")
    lines.append(f"  - Source: {entry.get('downloaded_from') or source}")
    if entry.get("access_note"):
        lines.append(f"  - Access: {entry['access_note']}")
    if entry.get("status") == "downloaded":
        lines.append(f"  - Downloaded: {entry.get('downloaded_on') or 'date not recorded'}")
        local = entry.get("local_path")
        lines.append(f"  - File: `research/journal-articles/{local}`" if local else f"  - File: {NOT_RECORDED}")
    elif entry.get("folder"):
        lines.append(f"  - Save to: `research/journal-articles/{entry['folder']}/`")
    return lines


def write_datasets_registry(manifest: dict, articles_dir) -> Path | None:
    """Regenerates datasets.md from the manifest; None (and no file) while the manifest holds no dataset."""
    rows = sorted(((k, e) for k, e in manifest.items()
                   if is_dataset_entry(e) and e.get("status") in ("needs_manual", "downloaded")),
                  key=lambda kv: kv[1].get("title") or kv[0])
    if not rows:
        return None
    done = [r for r in rows if r[1]["status"] == "downloaded"]
    pending = [r for r in rows if r[1]["status"] != "downloaded"]
    lines = ["# Datasets", "",
             "Registered data sources. Files are kept exactly as downloaded (no conversion). Generated; regenerated "
             "whenever the needs-manual worklist is.", "",
             f"## Downloaded ({len(done)})", ""]
    for key, entry in done:
        lines.extend(_entry_lines(entry, key))
    lines += ["", f"## Not yet downloaded ({len(pending)})", ""]
    for key, entry in pending:
        lines.extend(_entry_lines(entry, key))
    lines.append("")
    path = Path(articles_dir) / REGISTRY_FILENAME
    write_bytes_atomic(path, "\n".join(lines).encode("utf-8"))
    return path


def register_dataset_file(articles_dir, key_or_url: str, file_path) -> dict:
    """Record that a dataset's file has been downloaded: its source, the date, and where the file lives (relative to
    the journal-articles folder when it sits inside it). KeyError for a source that is not a registered dataset,
    FileNotFoundError for a missing file. The file itself is never touched."""
    from discovery.discover_journal_articles.worklist import write_needs_manual_worklist

    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(str(file_path))
    manifest_file = manifest_path(articles_dir)
    manifest = load_manifest(manifest_file)
    key = find_existing(manifest, key_or_url)
    if key is None and key_or_url.startswith("http"):
        key = find_existing(manifest, canonical_url(key_or_url))
    if key is None or not is_dataset_entry(manifest[key]):
        raise KeyError(f"{key_or_url!r} is not a registered dataset")
    entry = manifest[key]
    base, resolved = Path(articles_dir).resolve(), file_path.resolve()
    entry["local_path"] = resolved.relative_to(base).as_posix() if resolved.is_relative_to(base) else str(resolved)
    mark_downloaded(entry, key)
    save_manifest(manifest_file, manifest)
    write_needs_manual_worklist(manifest, articles_dir)  # drops the row and refreshes datasets.md
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description="Record where a downloaded dataset file lives.")
    parser.add_argument("action", choices=["register"])
    parser.add_argument("source", help="The dataset's source URL (or manifest key) as listed in datasets.md.")
    parser.add_argument("file", help="The downloaded data file, left exactly as it is.")
    default_articles_dir = Path(__file__).resolve().parent.parent.parent.parent / "research" / "journal-articles"
    parser.add_argument("--articles-dir", default=str(default_articles_dir))
    args = parser.parse_args()
    entry = register_dataset_file(args.articles_dir, args.source, args.file)
    print(f"downloaded: {entry.get('title')} -> {entry['local_path']}")


if __name__ == "__main__":
    main()
