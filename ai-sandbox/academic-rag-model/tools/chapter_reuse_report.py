"""Read-only report: can a split book's chapter files reuse the book's stored passage vectors?

Design: academic-hub semester_study_plan/winter_review/handoffs/textbook-chapter-index-reuse-plan.md
(reuse key = exact passage text + embedding model + vector length; page range is metadata, checked separately).

No network, no model client, no index writes. Stored passages are read only through
`load_chunks` / `load_shard`; vectors are reduced to a usable/unusable flag at load time and never
printed. Console output is counts only; per-passage detail goes to the `--out` JSON report, with
snippets of at most SNIPPET_CHARS characters.

    python -m tools.chapter_reuse_report --hub-root PATH --parent PATH_OR_FILE_ID \
        --chapters DIR [--merged-source FILE] --out REPORT.json

Each chapter passage gets exactly one `disposition`, the first test that matches:

  exact                  text stored, vector usable, page range equals a stored record's
  text_match_page_differs  text stored, vector usable, page range differs: citation to verify
  vector_defect          text stored but model/length/values unusable
  whitespace_only        equal to a stored text after whitespace normalisation (not reusable as-is)
  missing_stored_vector  text is a parent-source passage but no stored record has it
  front_back_matter      passage exists only when the parent chunker's front-matter strip is off
  rag_derivative         passage is a chunk of the parent's `.rag.md` (image descriptions inlined) but not of the
                         parent card source; the vector would need new embedding because the text differs
  recovered_source_change  passage is a chunk of the pinned merged source but not of the parent card source
  rechunk_sub_passage    inside one parent passage (trimmed)
  rechunk_merged         contains whole parent passage(s) (boundary-crossing or merged)
  rechunk_boundary_shift inside the parent body, matching no passage boundary
  residual               anything else: inspect by hand

Orthogonal flags: stale_parent_card, stale_stored_chunk (stored chunk hash differs from its card's
hash), and per-chapter stale_chapter_card for indexed chapter cards.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict

from core.indexer.chunk_index import (
    _folder_category_from_path,
    _strip_page_markers,
    _strip_yaml_frontmatter,
    chunk_file,
    load_chunks,
)
from core.indexer.index_card import (
    EMBEDDING_DIMENSIONALITY,
    EMBEDDING_MODEL_ID,
    compute_content_hash,
    content_hash_matches,
    list_courses,
    load_shard,
)

SNIPPET_CHARS = 200
DISPOSITIONS = (
    "exact", "text_match_page_differs", "vector_defect", "whitespace_only", "missing_stored_vector",
    "front_back_matter", "rag_derivative", "recovered_source_change", "rechunk_sub_passage", "rechunk_merged",
    "rechunk_boundary_shift", "residual",
)
_WS = re.compile(r"\s+")


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _page(pr) -> tuple | None:
    return tuple(pr) if pr else None


def reduce_stored(chunks: list[dict], card_hashes: dict[str, str | None]) -> list[dict]:
    """Drop vectors at once: keep only what the comparison needs."""
    out = []
    for c in chunks:
        vec = c.get("embedding") or []
        usable = (
            c.get("embedding_model") == EMBEDDING_MODEL_ID
            and len(vec) == EMBEDDING_DIMENSIONALITY
            and all(math.isfinite(x) for x in vec)
            and any(x != 0 for x in vec)
        )
        card_hash = card_hashes.get(c["file_id"])
        out.append({
            "chunk_id": c["chunk_id"], "file_id": c["file_id"], "text": c["text"],
            "page_range": _page(c.get("page_range")), "usable": usable,
            "model": c.get("embedding_model"), "stale": card_hash is not None and c.get("content_hash") != card_hash,
        })
    return out


def _snippet(text: str) -> str:
    return norm(text)[:SNIPPET_CHARS]


def compare(
    chapter_passages: list[dict], stored: list[dict], parent_passages: list[dict],
    parent_unstripped: list[dict], merged_passages: list[dict] | None,
    parent_body: str, merged_body: str | None, rag_passages: list[dict] | None = None,
) -> list[dict]:
    """Pure classification. Each chapter passage is {"chapter", "text", "page_range"}."""
    by_text: dict[str, list[dict]] = defaultdict(list)
    by_norm: dict[str, list[dict]] = defaultdict(list)
    for s in stored:
        by_text[text_key(s["text"])].append(s)
        by_norm[text_key(norm(s["text"]))].append(s)
    parent_keys = {text_key(p["text"]) for p in parent_passages}
    unstripped_keys = {text_key(p["text"]) for p in parent_unstripped}
    merged_keys = {text_key(p["text"]) for p in (merged_passages or [])}
    rag_keys = {text_key(p["text"]) for p in (rag_passages or [])}
    parent_norms = [norm(p["text"]) for p in parent_passages]
    pbody, mbody = norm(parent_body), norm(merged_body or "")

    rows = []
    for c in chapter_passages:
        t, pr = c["text"], _page(c.get("page_range"))
        key = text_key(t)
        row = {"chapter": c["chapter"], "page_range": pr, "chars": len(t), "snippet": _snippet(t),
               "stale_stored_chunk": False}
        hits = by_text.get(key)
        if hits:
            usable = [h for h in hits if h["usable"]]
            row["stale_stored_chunk"] = any(h["stale"] for h in hits)
            if not usable:
                row["disposition"] = "vector_defect"
                row["detail"] = sorted({str(h["model"]) for h in hits})
            elif any(h["page_range"] == pr for h in usable):
                row["disposition"] = "exact"
            else:
                row["disposition"] = "text_match_page_differs"
                row["detail"] = sorted({str(h["page_range"]) for h in usable})[:5]
        elif key_n := by_norm.get(text_key(norm(t))):
            row["disposition"] = "whitespace_only"
            row["stale_stored_chunk"] = any(h["stale"] for h in key_n)
        elif key in parent_keys:
            row["disposition"] = "missing_stored_vector"
        elif key in unstripped_keys and key not in parent_keys:
            row["disposition"] = "front_back_matter"
        elif key in rag_keys and key not in parent_keys:
            row["disposition"] = "rag_derivative"
        elif key in merged_keys and key not in parent_keys:
            row["disposition"] = "recovered_source_change"
        else:
            nt = norm(t)
            if nt and (nt in pbody or (mbody and nt in mbody)):
                if any(nt in pn for pn in parent_norms):
                    row["disposition"] = "rechunk_sub_passage"
                elif any(pn and pn in nt for pn in parent_norms):
                    row["disposition"] = "rechunk_merged"
                else:
                    row["disposition"] = "rechunk_boundary_shift"
            else:
                row["disposition"] = "residual"
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    per_chapter: dict[str, Counter] = defaultdict(Counter)
    total = Counter()
    chars = Counter()
    for r in rows:
        per_chapter[r["chapter"]][r["disposition"]] += 1
        total[r["disposition"]] += 1
        chars[r["disposition"]] += r["chars"]
    need_embedding = [d for d in DISPOSITIONS if d not in ("exact", "text_match_page_differs")]
    return {
        "passages": len(rows),
        "by_disposition": {d: total.get(d, 0) for d in DISPOSITIONS},
        "approx_tokens_by_disposition": {d: chars.get(d, 0) // 4 for d in DISPOSITIONS},
        "approx_tokens_needing_new_vectors": sum(chars.get(d, 0) for d in need_embedding) // 4,
        "stale_stored_chunk_hits": sum(1 for r in rows if r["stale_stored_chunk"]),
        "per_chapter": {k: dict(v) for k, v in sorted(per_chapter.items())},
    }


# ---- I/O wrapper -------------------------------------------------------------------------------

def _find_parent(cards: list[dict], ref: str) -> dict:
    ref_norm = ref.replace("\\", "/")
    matches = [c for c in cards if c["file_id"] == ref or c["path"].replace("\\", "/") == ref_norm]
    if not matches:
        matches = [c for c in cards if ref_norm in c["path"].replace("\\", "/")]
    if len(matches) != 1:
        raise SystemExit(f"--parent {ref!r} matched {len(matches)} cards; give the file_id or a unique path")
    return matches[0]


def _chunk_source(path: str, doc_type: str, category: str, front_matter_end) -> tuple[list[dict], str]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    body = _strip_page_markers(_strip_yaml_frontmatter(text.replace("\r\n", "\n")))
    return chunk_file(text.replace("\r\n", "\n"), doc_type, category, front_matter_end), body


def run(hub_root: str, parent_ref: str, chapters_dir: str, merged_source: str | None,
        all_courses: bool = False) -> dict:
    from pipelines.convert_textbook.describe_images import load_front_matter_end

    found = None
    for course in list_courses(hub_root):
        cards = load_shard(hub_root, course)
        try:
            found = (course, cards, _find_parent(cards, parent_ref))
            break
        except SystemExit:
            continue
    if not found:
        raise SystemExit(f"no unique parent card for {parent_ref!r}")
    course, cards, parent = found

    snapshot = {"taken_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}}
    parent_abs = os.path.join(hub_root, *parent["path"].split("/"))
    parent_stale = not content_hash_matches(parent_abs, parent.get("content_hash"))
    snapshot["files"][parent["path"]] = compute_content_hash(parent_abs)

    courses = list_courses(hub_root) if all_courses else [course]
    card_hashes: dict[str, str | None] = {}
    raw_chunks: list[dict] = []
    for name in courses:  # all_courses: look for the same text anywhere in the hub's stored vectors
        card_hashes.update({c["file_id"]: c.get("content_hash") for c in load_shard(hub_root, name)})
        raw_chunks += load_chunks(hub_root, name)
    all_stored = reduce_stored(raw_chunks, card_hashes)
    # The parent's already-indexed chapter cards would otherwise match their own passages; they are
    # reported separately below and are not a reuse source for this comparison.
    chapter_ids = {c["file_id"] for c in cards
                   if c.get("companion_of_file_id") == parent["file_id"] and c.get("companion_role") == "chapter"}
    stored = [s for s in all_stored if s["file_id"] not in chapter_ids]

    category = _folder_category_from_path(parent["path"])
    fme = load_front_matter_end(os.path.dirname(parent_abs)) if parent["doc_type"] == "textbook" else None
    parent_passages, parent_body = _chunk_source(parent_abs, parent["doc_type"], category, fme)
    parent_unstripped, _ = _chunk_source(parent_abs, parent["doc_type"], category, None)
    rag_passages = None
    rag_abs = parent_abs[:-3] + ".rag.md" if parent_abs.endswith(".md") and not parent_abs.endswith(".rag.md") else None
    if rag_abs and os.path.isfile(rag_abs):
        rag_passages, _ = _chunk_source(rag_abs, parent["doc_type"], category, fme)
    merged_passages = merged_body = None
    if merged_source:
        merged_passages, merged_body = _chunk_source(merged_source, parent["doc_type"], category, fme)
        snapshot["files"][merged_source] = compute_content_hash(merged_source)

    chapter_passages = []
    names = {f for f in os.listdir(chapters_dir) if f.lower().endswith(".md")}
    # A chapter's `.rag.md` is the indexed file when it is the only form; skip it beside a plain `.md`.
    chapter_files = sorted(f for f in names if not (f.endswith(".rag.md") and f[:-len(".rag.md")] + ".md" in names))
    for name in chapter_files:
        path = os.path.join(chapters_dir, name)
        snapshot["files"][name] = compute_content_hash(path)
        passages, _ = _chunk_source(path, parent["doc_type"], category, load_front_matter_end(chapters_dir))
        chapter_passages += [{"chapter": name, "text": p["text"], "page_range": p["page_range"]} for p in passages]

    rows = compare(chapter_passages, stored, parent_passages, parent_unstripped,
                   merged_passages, parent_body, merged_body, rag_passages)

    # Already-indexed chapter cards (e.g. microecon): stale cards and duplication with the parent.
    indexed = [c for c in cards if c.get("companion_of_file_id") == parent["file_id"] and c.get("companion_role") == "chapter"]
    parent_keys = {text_key(s["text"]) for s in all_stored if s["file_id"] == parent["file_id"]}
    indexed_report = []
    for c in indexed:
        mine = [s for s in all_stored if s["file_id"] == c["file_id"]]
        absolute = os.path.join(hub_root, *c["path"].split("/"))
        exists = os.path.isfile(absolute)
        indexed_report.append({
            "path": c["path"], "file_missing": not exists,
            "stale_chapter_card": exists and not content_hash_matches(absolute, c.get("content_hash")),
            "stored_passages": len(mine),
            "stale_stored_passages": sum(1 for s in mine if s["stale"]),
            "text_identical_to_parent": sum(1 for s in mine if text_key(s["text"]) in parent_keys),
        })

    return {
        "parent": {"file_id": parent["file_id"], "path": parent["path"], "course": course, "stale_parent_card": parent_stale,
                   "stored_passages": sum(1 for s in stored if s["file_id"] == parent["file_id"]),
                   "parent_passages_rechunked": len(parent_passages)},
        "snapshot": snapshot,
        "summary": summarize(rows),
        "indexed_chapter_cards": indexed_report,
        "passages": rows,
    }


def run_parent(hub_root: str, parent_ref: str) -> dict:
    """Parent-side comparison for the cleanup pass: if the parent were chunked from its `.rag.md`,
    which passages reuse a stored vector and which are new (passages changed by inlined image
    descriptions)? No chapters involved; stored vectors from every course are searched."""
    from pipelines.convert_textbook.describe_images import load_front_matter_end

    found = None
    for course in list_courses(hub_root):
        cards = load_shard(hub_root, course)
        try:
            found = (course, cards, _find_parent(cards, parent_ref))
            break
        except SystemExit:
            continue
    if not found:
        raise SystemExit(f"no unique parent card for {parent_ref!r}")
    course, cards, parent = found
    parent_abs = os.path.join(hub_root, *parent["path"].split("/"))
    rag_abs = parent_abs[:-3] + ".rag.md" if parent_abs.endswith(".md") else None
    if not rag_abs or not os.path.isfile(rag_abs):
        raise SystemExit(f"no .rag.md beside {parent['path']}")
    card_hashes: dict[str, str | None] = {}
    raw_chunks: list[dict] = []
    for name in list_courses(hub_root):
        card_hashes.update({c["file_id"]: c.get("content_hash") for c in load_shard(hub_root, name)})
        raw_chunks += load_chunks(hub_root, name)
    stored = reduce_stored(raw_chunks, card_hashes)
    category = _folder_category_from_path(parent["path"])
    fme = load_front_matter_end(os.path.dirname(parent_abs)) if parent["doc_type"] == "textbook" else None
    parent_passages, parent_body = _chunk_source(parent_abs, parent["doc_type"], category, fme)
    parent_unstripped, _ = _chunk_source(parent_abs, parent["doc_type"], category, None)
    rag_passages, _ = _chunk_source(rag_abs, parent["doc_type"], category, fme)
    target = [{"chapter": "(parent .rag.md)", "text": p["text"], "page_range": p["page_range"]} for p in rag_passages]
    rows = compare(target, stored, parent_passages, parent_unstripped, None, parent_body, None, rag_passages)
    return {
        "mode": "parent_rag_md",
        "parent": {"file_id": parent["file_id"], "path": parent["path"], "course": course,
                   "stale_parent_card": not content_hash_matches(parent_abs, parent.get("content_hash")),
                   "stored_passages": sum(1 for s in stored if s["file_id"] == parent["file_id"]),
                   "rag_md_path_resolves": bool(parent.get("rag_md_path")) and os.path.isfile(
                       os.path.join(hub_root, *parent["rag_md_path"].split("/"))),
                   "rag_passages": len(rag_passages)},
        "snapshot": {"taken_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                     "files": {parent["path"]: compute_content_hash(parent_abs), "rag": compute_content_hash(rag_abs)}},
        "summary": summarize(rows),
        "passages": rows,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hub-root", required=True)
    ap.add_argument("--parent", required=True, help="parent card file_id or (part of) its path")
    ap.add_argument("--chapters", help="folder holding the chapter .md files; omit for the parent-side comparison of the parent's own .rag.md")
    ap.add_argument("--merged-source", help="pinned merged source the split came from (recovered-source control)")
    ap.add_argument("--all-courses", action="store_true", help="match stored vectors from every course, not just the parent's")
    ap.add_argument("--out", required=True, help="JSON report path (per-passage detail)")
    args = ap.parse_args(argv)
    if args.chapters:
        report = run(args.hub_root, args.parent, args.chapters, args.merged_source, args.all_courses)
    else:
        report = run_parent(args.hub_root, args.parent)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
        f.write("\n")
    s = report["summary"]
    print(f"parent: {report['parent']['path']} (stale card: {report['parent']['stale_parent_card']})")
    print(f"chapter passages: {s['passages']}; approx tokens needing new vectors: {s['approx_tokens_needing_new_vectors']}")
    for d, n in s["by_disposition"].items():
        if n:
            print(f"  {d}: {n}")
    print(f"indexed chapter cards: {len(report['indexed_chapter_cards'])}; report: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
