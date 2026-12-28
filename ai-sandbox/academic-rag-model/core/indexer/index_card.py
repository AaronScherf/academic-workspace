"""
index_card.py
Per-file index card generation, file_id-based reconciliation, and shard
I/O for the academic-hub source indexer. Deliberately has no dependency
on marker/torch/surya (like chapter_index.py) so it stays testable off
the GCP VM -- convert_textbook.py imports those at module scope, which
requires CUDA to even succeed.

Spec: docs/superpowers/specs/2026-08-27-source-indexer-design.md
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from core.env.gemini_utils import call_with_retries
from core.indexer.hub_identity import read_hub_id
from google.genai import types

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONALITY = 768
EMBEDDING_MODEL_ID = f"{EMBEDDING_MODEL}:{EMBEDDING_DIMENSIONALITY}"
GENERATION_MODEL = "gemini-3.1-flash-lite"

KNOWN_DOC_TYPES = frozenset({"textbook", "problem_set", "ta_notes", "handwritten_notes"})
KNOWN_LEVELS = ("introductory", "intermediate", "advanced")

# generate_index_card()'s prompt only ever lets the LLM pick a doc_type
# from the known_doc_types it's given -- it never falls through to
# folder_category in practice (confirmed live: a synthesized lecture
# note was classified "handwritten_notes", the closest of the four
# KNOWN_DOC_TYPES, not the real folder category). video_notes/note_indexing.py
# and indexer/index_search.py's lecture_notes rebuild loop both pass
# this instead, so a lecture note is always correctly classified.
LECTURE_NOTE_DOC_TYPES = frozenset({"lecture_notes"})

# Same reasoning as LECTURE_NOTE_DOC_TYPES above, for the Excalidraw
# notes-transcription pipeline's expanded (.rag.md) output -- see
# notes/transcribe_excalidraw.py and
# docs/superpowers/specs/2026-09-09-excalidraw-notes-transcription-design.md.
EXCALIDRAW_DOC_TYPES = frozenset({"excalidraw_notes"})

# The question resolver's per-note sidecar of answers
# (core/indexer/questions.py), indexed as its own card so retrieval can find
# resolved answers.
EXCALIDRAW_QUESTION_DOC_TYPES = frozenset({"excalidraw_questions"})

# Cap on how much of an assembled textbook markdown gets read as
# content_sample -- a book's front matter/TOC is reliably near the start
# regardless of the book's total length (spec §4), and this same constant
# is reused by both the live convert_textbook.py hook (Task 9) and
# rebuild's textbook-backfill path (Task 5) so they stay consistent.
TEXTBOOK_CONTENT_SAMPLE_CHARS = 12000


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_file_id(pdf_path: str) -> str:
    """Truncated SHA-256 of the PDF's own bytes -- a card's true identity,
    independent of where the file currently lives (spec §3.1/§4.3)."""
    digest = hashlib.sha256()
    with open(pdf_path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def compute_id_from_parts(parts: list[str]) -> str:
    """Truncated SHA-256 of sorted, joined string parts -- the same
    content-addressed-identity idea as compute_file_id, for content
    whose stable identity isn't a single file's bytes (e.g. a
    lecture_notes group's identity is its member video IDs, not its
    derived, re-synthesizable Markdown -- see
    video_notes/note_indexing.py)."""
    joined = ",".join(sorted(parts))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


# Frontmatter keys that record where a note's sources live, not what the note
# says. A move or rename rewrites them, so the content hash must ignore them
# (spec: 2026-11-03-hub-path-resilience-design.md, section 2).
LOCATION_FIELDS: tuple[str, ...] = ("source_pdf", "source_excalidraw", "source_image", "duplicate_of_path")


# Frontmatter keys that give a note a stable identity across moves; written by
# hub_identity.write_hub_id and likewise ignored by the content hash.
NOTE_IDENTITY_FIELDS: tuple[str, ...] = ("hub_id",)


def compute_legacy_content_hash(md_path: str) -> str:
    """Truncated SHA-256 of the .md file's own bytes -- the staleness
    signal (spec §4.3), immune to anything that touches a file's mtime
    without changing its content (a container/session remount, a sync
    tool, a backup restore -- confirmed live: a real rebuild once
    reported 14 spuriously "updated" cards after something reset every
    .md's mtime to the same instant, none of which had actually
    changed). Reads the file directly rather than reusing
    `content_sample` -- the textbook loop truncates that sample to
    TEXTBOOK_CONTENT_SAMPLE_CHARS for the LLM prompt, which would miss a
    real change past that point. This is the hash cards stored before
    location fields were excluded; kept so those cards still compare."""
    with open(md_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return digest[:16]


def strip_location_lines(data: bytes) -> bytes:
    """Remove LOCATION_FIELDS and NOTE_IDENTITY_FIELDS lines from a leading
    frontmatter block, leaving every other byte (BOM, CRLF, body) untouched."""
    lines = data.split(b"\n")
    if lines[0].removeprefix(b"\xef\xbb\xbf").rstrip(b"\r") != b"---":
        return data
    for end in range(1, len(lines)):
        if lines[end].rstrip(b"\r") == b"---":
            break
    else:
        return data
    kept = [lines[0]]
    removed_identity = removed_location = False
    for line in lines[1:end]:
        key = line.split(b":", 1)[0].strip().decode("utf-8", "replace")
        if b":" in line and key in NOTE_IDENTITY_FIELDS:
            removed_identity = True
            continue
        if b":" in line and key in LOCATION_FIELDS:
            removed_location = True
            continue
        kept.append(line)
    if removed_identity and not removed_location and len(kept) == 1:
        # The block existed only to carry hub_id (stamped onto a note that had
        # no frontmatter): drop it whole so the hash matches the unstamped file.
        bom = b"\xef\xbb\xbf" if lines[0].startswith(b"\xef\xbb\xbf") else b""
        return bom + b"\n".join(lines[end + 1:])
    return b"\n".join(kept + lines[end:])


def _normalize_eol(data: bytes) -> bytes:
    """CRLF -> LF. A lone CR is not a line ending in anything this repo writes and is left alone."""
    return data.replace(b"\r\n", b"\n")


def _eol_variants(data: bytes) -> tuple[bytes, ...]:
    """The bytes as stored, all-LF, and all-CRLF (deduplicated, as-stored first)."""
    lf = _normalize_eol(data)
    return tuple(dict.fromkeys((data, lf, lf.replace(b"\n", b"\r\n"))))


def _digest16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def compute_current_content_hash(md_path: str) -> str:
    """The location-insensitive hash cards stored from the stable-hashes work until the
    line-ending-insensitive scheme: frontmatter LOCATION_FIELDS and NOTE_IDENTITY_FIELDS lines
    excluded, line endings preserved as stored. Kept so those cards still compare."""
    with open(md_path, "rb") as f:
        data = f.read()
    return _digest16(strip_location_lines(data))


def compute_content_hash(md_path: str) -> str:
    """Like compute_legacy_content_hash, but frontmatter LOCATION_FIELDS
    lines are excluded, so moving or renaming a note (which rewrites its
    source_* paths) does not change its hash; NOTE_IDENTITY_FIELDS (the
    `hub_id` line, and a frontmatter block that exists only to carry it)
    are excluded too, so stamping a hub_id never changes the hash. CRLF is
    normalized to LF first, so the same text hashes identically whatever
    its line endings (git autocrlf, Obsidian or tablet sync, a Python
    text-mode write on Windows)."""
    with open(md_path, "rb") as f:
        data = f.read()
    return _digest16(strip_location_lines(_normalize_eol(data)))


def accepted_content_hashes(md_path: str) -> tuple[str, ...]:
    """Every stored hash this file legitimately carries, canonical hash first: the current scheme
    and the two older ones (legacy raw bytes; location-insensitive with endings preserved),
    each computed over the file as stored and with its endings flipped to all-LF and all-CRLF.
    A card written under any of them stays current across a line-ending flip."""
    with open(md_path, "rb") as f:
        data = f.read()
    accepted = [_digest16(strip_location_lines(_normalize_eol(data)))]
    for variant in _eol_variants(data):
        accepted.append(_digest16(strip_location_lines(variant)))
        accepted.append(_digest16(variant))
    return tuple(dict.fromkeys(accepted))


def content_hash_matches(md_path: str, stored: str | None) -> bool:
    """True if `stored` is a hash this file carries under any accepted scheme and line-ending form."""
    if not stored:
        return False
    return stored in accepted_content_hashes(md_path)


def derive_course(relative_path: str) -> str:
    """The course segment of a path relative to academic-hub/, e.g.
    'academic_notes/math-camp/ta_notes/foo.pdf' -> 'math-camp'. Distinct
    from folder_category (the immediate parent folder, e.g. 'ta_notes') --
    course is one segment further up."""
    parts = relative_path.replace("\\", "/").split("/")
    if len(parts) < 2:
        raise ValueError(f"cannot derive course from path: {relative_path!r}")
    return parts[1]


def _index_dir(academic_hub_root: str) -> str:
    return os.path.join(academic_hub_root, ".index")


def shard_path(academic_hub_root: str, course: str) -> str:
    return os.path.join(_index_dir(academic_hub_root), f"{course}.json")


def courses_path(academic_hub_root: str) -> str:
    return os.path.join(_index_dir(academic_hub_root), "courses.json")


def load_shard(academic_hub_root: str, course: str) -> list[dict]:
    path = shard_path(academic_hub_root, course)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Waits between tries, about 3 seconds in all.
_REPLACE_DELAYS = (0.1, 0.2, 0.4, 0.8, 1.6)


def replace_index_file(temporary: str, path: str) -> None:
    """os.replace, retried: on Windows a scanner or reader holding the target denies it briefly."""
    for delay in _REPLACE_DELAYS:
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(delay)
    os.replace(temporary, path)


def save_shard(academic_hub_root: str, course: str, cards: list[dict]) -> None:
    path = shard_path(academic_hub_root, course)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="cards-", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(cards, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        replace_index_file(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_courses(academic_hub_root: str) -> dict[str, dict]:
    path = courses_path(academic_hub_root)
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        entries = json.load(f)
    return {entry["course"]: entry for entry in entries}


def save_courses(academic_hub_root: str, courses: dict[str, dict]) -> None:
    path = courses_path(academic_hub_root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="courses-", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(list(courses.values()), f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        replace_index_file(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def list_courses(academic_hub_root: str) -> list[str]:
    index_dir = _index_dir(academic_hub_root)
    if not os.path.isdir(index_dir):
        return []
    return [
        name[:-len(".json")]
        for name in sorted(os.listdir(index_dir))
        if name.endswith(".json") and name not in ("courses.json", "tags.json")
    ]


def tags_path(academic_hub_root: str) -> str:
    return os.path.join(_index_dir(academic_hub_root), "tags.json")


def load_tags(academic_hub_root: str) -> list[dict]:
    path = tags_path(academic_hub_root)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_tags(academic_hub_root: str, tags: list[dict]) -> None:
    path = tags_path(academic_hub_root)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tags, f, indent=2, ensure_ascii=False)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Gemini's embedding API does not return unit-normalized vectors
    (confirmed live: a real call returned L2 norm ~0.59, not 1.0) --
    this always normalizes itself rather than assuming unit length."""
    if not a or not b:
        return 0.0
    arr_a = np.array(a, dtype=float)
    arr_b = np.array(b, dtype=float)
    denom = float(np.linalg.norm(arr_a) * np.linalg.norm(arr_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(arr_a, arr_b) / denom)


def recompute_course_entry(academic_hub_root: str, course: str) -> None:
    """Free byproduct of writing any card in this course -- no LLM or
    embedding call (spec §3.2). Excludes orphaned and not-yet-embedded
    (needs_indexing) cards from the centroid so a failed/pending card
    can't skew course-level ranking."""
    cards = [c for c in load_shard(academic_hub_root, course) if not c.get("orphaned")]
    courses = load_courses(academic_hub_root)

    if not cards:
        courses.pop(course, None)
        save_courses(academic_hub_root, courses)
        return

    embeddings = [c["embedding"] for c in cards if c.get("embedding")]
    centroid = np.array(embeddings, dtype=float).mean(axis=0).tolist() if embeddings else []

    tag_counts: Counter[str] = Counter()
    for c in cards:
        tag_counts.update(c.get("tags") or [])
    predominant = [tag for tag, _ in tag_counts.most_common(10)]

    courses[course] = {
        "course": course,
        "title": course.replace("-", " ").title(),
        "predominant_tags": predominant,
        "file_count": len(cards),
        "embedding": centroid,
    }
    save_courses(academic_hub_root, courses)


_PROMPT_TEMPLATE = """You are cataloging one document from a personal study corpus for a search index.

The document's containing folder is categorized as '{folder_category}', but classify based on \
the actual content below, not the folder name alone.

Respond with ONLY a JSON object with exactly these keys:
"title" (string, the document's own title or a short descriptive name),
"doc_type" (one of: {doc_type_options}),
"summary" (2-3 sentences describing what this document covers),
"level" (one of: "introductory", "intermediate", "advanced"),
"has_solutions" (boolean -- true only if THIS document itself shows worked solutions/answers, \
not just problem statements).

--- DOCUMENT START ---
{content_sample}
--- DOCUMENT END ---"""


def generate_index_card(
    file_id: str, path: str, source_pdf_path: str | None, course: str, folder_category: str,
    content_sample: str, page_count: int, client, content_hash: str | None = None,
    known_doc_types: frozenset[str] = KNOWN_DOC_TYPES, source_asset_path: str | None = None,
    offering_label: str | None = None,
    source_kind: str | None = None, companion_of_file_id: str | None = None,
    companion_role: str | None = None, relationship_basis: str | None = None,
    prefilled: dict | None = None, embedding: list[float] | None = None,
) -> dict:
    """One structured-JSON generation call plus one embedding call. With `prefilled` (a validated
    chapter payload, see check_prefilled) the generation call is skipped: only the embedding call
    remains, and `embedding` (a vector for exactly this title and summary) skips that too. Never
    proposes `tags` -- that's the corpus-wide retag pass's job (spec §5),
    kept deliberately out of scope for a single-document call.

    known_doc_types defaults to the academic-hub vocabulary
    (KNOWN_DOC_TYPES) but is a plain parameter, not a hardcoded
    constant -- a different corpus (e.g. essays/convert_essays.py's
    personal-essay corpus) passes its own set so the LLM isn't forced
    to squeeze non-academic content into an academic-hub-shaped bucket
    (confirmed live: every essay in a first real run got force-fit into
    "textbook" or "handwritten_notes", neither of which is remotely
    correct -- the four-value enum was baked into the prompt string
    itself, not just the post-hoc validation)."""
    if prefilled is not None:
        check_prefilled(prefilled, known_doc_types, source_kind, companion_role, companion_of_file_id)
        title = prefilled["title"].strip()
        doc_type = prefilled["doc_type"]
        summary = prefilled["summary"].strip()
        level = prefilled["level"]
        has_solutions = prefilled["has_solutions"]
    else:
        doc_type_options = ", ".join(f'"{t}"' for t in sorted(known_doc_types))
        prompt = _PROMPT_TEMPLATE.format(
            folder_category=folder_category, content_sample=content_sample, doc_type_options=doc_type_options,
        )
        response = call_with_retries(lambda: client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "temperature": 0,
                "thinking_config": {"thinking_level": "minimal"},
            },
        ))
        parsed = json.loads(response.text)
        if isinstance(parsed, list):
            # Confirmed live: despite response_mime_type="application/json"
            # and prompt instructions asking for a bare object,
            # gemini-3.1-flash-lite sometimes wraps an otherwise
            # well-formed response in a one-element array (reproduced
            # against LN_Linear Algebra.md). Unwrap rather than crash --
            # every field below already falls back gracefully if the
            # unwrapped value isn't a dict either.
            parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}

        title = str(parsed.get("title") or "").strip()
        doc_type = parsed.get("doc_type")
        if doc_type not in known_doc_types:
            doc_type = folder_category
        summary = str(parsed.get("summary") or "").strip()
        level = parsed.get("level")
        if level not in KNOWN_LEVELS:
            level = "introductory"
        has_solutions = bool(parsed.get("has_solutions", False))

    if embedding is None:
        embed_response = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=f"{title}\n\n{summary}",
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONALITY),
        )
        embedding = list(embed_response.embeddings[0].values)

    card = {
        "file_id": file_id,
        "path": path,
        "source_pdf_path": source_pdf_path,
        "source_asset_path": source_asset_path if source_asset_path is not None else source_pdf_path,
        "course": course,
        "offering_label": offering_label,
        "doc_type": doc_type,
        "title": title,
        "summary": summary,
        "tags": [],
        "level": level,
        "has_solutions": has_solutions,
        "page_count": page_count,
        "rag_md_path": None,
        "embedding": embedding,
        "embedding_model": EMBEDDING_MODEL_ID,
        "source_updated_at": now_iso(),
        "content_hash": content_hash,
        "needs_indexing": False,
    }
    if source_kind is not None:
        card.update(source_kind=source_kind, companion_of_file_id=companion_of_file_id,
                    companion_role=companion_role, relationship_basis=relationship_basis)
    if prefilled is not None:
        card["split_result_id"] = prefilled["split_result_id"]
    return card


PREFILLED_KEYS = frozenset({"title", "doc_type", "summary", "level", "has_solutions", "split_result_id"})


def check_prefilled(
    prefilled: dict, known_doc_types: frozenset[str], source_kind: str | None,
    companion_role: str | None, companion_of_file_id: str | None,
) -> None:
    """Raises ValueError unless `prefilled` is exactly a chapter's validated metadata (pipelines/
    chapter_metadata/validate.py has already checked it against the file) and the card is a chapter
    companion of a book. Nothing else, such as tags, can be injected through it."""
    if not isinstance(prefilled, dict) or set(prefilled) != PREFILLED_KEYS:
        raise ValueError(f"prefilled must have exactly the keys {sorted(PREFILLED_KEYS)}")
    for key in ("title", "summary", "split_result_id"):
        if not isinstance(prefilled[key], str) or not prefilled[key].strip():
            raise ValueError(f"prefilled {key} must be a non-empty string")
    if prefilled["doc_type"] not in known_doc_types:
        raise ValueError(f"prefilled doc_type {prefilled['doc_type']!r} is not a known document type")
    if prefilled["level"] not in KNOWN_LEVELS:
        raise ValueError(f"prefilled level {prefilled['level']!r} is not one of {KNOWN_LEVELS}")
    if not isinstance(prefilled["has_solutions"], bool):
        raise ValueError("prefilled has_solutions must be a boolean")
    if source_kind != "generated_companion" or companion_role != "chapter" or not companion_of_file_id:
        raise ValueError("a prefilled card must be a generated_companion chapter of its parent book "
                         "(source_kind, companion_role and companion_of_file_id)")


def _require_card_current_for_prefilled(old_card: dict, prefilled: dict, content_hash: str | None, file_id: str) -> None:
    """An existing card given a payload must already be this payload's card, or the caller must
    delete it first; otherwise a changed chapter would look current with its old summary."""
    if old_card.get("needs_indexing"):
        raise ValueError(f"card {file_id} is a needs_indexing card: delete it and rebuild it with the payload")
    if old_card.get("content_hash") != content_hash:
        raise ValueError(f"card {file_id} has a different content_hash than the chapter file: "
                         "delete it and rebuild it with the payload")
    if old_card.get("split_result_id") != prefilled["split_result_id"]:
        raise ValueError(f"card {file_id} has split_result_id {old_card.get('split_result_id')!r}, "
                         f"the payload has {prefilled['split_result_id']!r}: delete it and rebuild it")


def make_failure_card(
    file_id: str, path: str, source_pdf_path: str | None, course: str, folder_category: str,
    content_hash: str | None = None, source_asset_path: str | None = None,
    offering_label: str | None = None,
    source_kind: str | None = None, companion_of_file_id: str | None = None,
    companion_role: str | None = None, relationship_basis: str | None = None,
) -> dict:
    """Written when generate_index_card() raises -- keeps file_id/path so
    §4.3 reconciliation can find and complete this exact card on a later
    rebuild, rather than mistaking it for a new file each time."""
    card = {
        "file_id": file_id,
        "path": path,
        "source_pdf_path": source_pdf_path,
        "source_asset_path": source_asset_path if source_asset_path is not None else source_pdf_path,
        "course": course,
        "offering_label": offering_label,
        "doc_type": folder_category,
        "title": "",
        "summary": "",
        "tags": [],
        "level": None,
        "has_solutions": None,
        "page_count": None,
        "rag_md_path": None,
        "embedding": [],
        "embedding_model": None,
        "source_updated_at": now_iso(),
        "content_hash": content_hash,
        "needs_indexing": True,
    }
    if source_kind is not None:
        card.update(source_kind=source_kind, companion_of_file_id=companion_of_file_id,
                    companion_role=companion_role, relationship_basis=relationship_basis)
    return card


def find_card_by_file_id(academic_hub_root: str, file_id: str) -> tuple[str, dict] | None:
    for course in list_courses(academic_hub_root):
        for card in load_shard(academic_hub_root, course):
            if card.get("file_id") == file_id:
                return course, card
    return None


def cards_by_file_id(academic_hub_root: str) -> dict[str, dict]:
    """Index each shard once, keeping the same first match as find_card_by_file_id."""
    cards = {}
    for course in list_courses(academic_hub_root):
        for card in load_shard(academic_hub_root, course):
            file_id = card.get("file_id")
            if isinstance(file_id, str):
                cards.setdefault(file_id, card)
    return cards


def find_clone_card(cards: list[dict], duplicate_of_file_id: str, rel_md_path: str,
                    hub_id: str | None = None) -> dict | None:
    """The existing clone card for a duplicate-linked note: the card with
    this note's stored `hub_id` if given (survives a move), else the card at
    exactly this path, else None. It never infers a card from
    `duplicate_of_file_id` alone (several clones can share one canonical, so
    that was a silent guess); `duplicate_of_file_id` is kept in the signature
    for callers but is not used for matching."""
    if hub_id:
        for card in cards:
            if card.get("hub_id") == hub_id:
                return card
    wanted = rel_md_path.replace("\\", "/")
    for card in cards:
        if str(card.get("path", "")).replace("\\", "/") == wanted:
            return card
    return None


def _replace_card(cards: list[dict], file_id: str, updated: dict) -> list[dict]:
    return [updated if c.get("file_id") == file_id else c for c in cards]


def move_card(academic_hub_root: str, file_id: str, new_course: str) -> bool:
    """Moves a card between course shards when a paper's folder gets
    corrected (audit_metadata.py's folder check). Updates the card's own
    course/path/source_pdf_path fields to match its new location, and
    recomputes both the old and new course's rollup entry in
    courses.json so centroid/predominant_tags stay correct on both
    sides. A no-op (still True) when the card is already in new_course."""
    found = find_card_by_file_id(academic_hub_root, file_id)
    if found is None:
        return False
    old_course, card = found
    if old_course == new_course:
        return True

    old_cards = [c for c in load_shard(academic_hub_root, old_course) if c["file_id"] != file_id]
    save_shard(academic_hub_root, old_course, old_cards)
    recompute_course_entry(academic_hub_root, old_course)

    card = dict(card)
    card["course"] = new_course
    if card.get("path"):
        card["path"] = card["path"].replace(f"{old_course}/", f"{new_course}/", 1)
    if card.get("source_pdf_path"):
        card["source_pdf_path"] = card["source_pdf_path"].replace(f"{old_course}/", f"{new_course}/", 1)
    if card.get("source_asset_path"):
        card["source_asset_path"] = card["source_asset_path"].replace(f"{old_course}/", f"{new_course}/", 1)

    new_cards = load_shard(academic_hub_root, new_course)
    new_cards.append(card)
    save_shard(academic_hub_root, new_course, new_cards)
    recompute_course_entry(academic_hub_root, new_course)
    return True


def _file_hub_id(academic_hub_root: str, path: str | None) -> str | None:
    """The hub_id stamped in the `.md` (incl. `.excalidraw.md`) at hub-relative `path`, else None."""
    if not isinstance(path, str) or not path.lower().endswith(".md"):
        return None
    try:
        return read_hub_id(os.path.join(academic_hub_root, *path.replace("\\", "/").split("/")))
    except OSError:
        return None


def carry_note_identity(academic_hub_root: str, card: dict, previous: dict | None = None) -> dict:
    """Keep a note's identity on a freshly built or replacing card (hub-path-resilience P3, I5).

    `hub_id`: the one stamped in the card's `.md` when it has one, else the previous card's (a producer
    may rewrite a derived file and drop the frontmatter line). `link_state`: carried from the previous
    card (an open relink review item still applies). Mutates and returns `card`."""
    hub_id = _file_hub_id(academic_hub_root, card.get("path")) or (previous or {}).get("hub_id")
    if hub_id:
        card["hub_id"] = hub_id
    if previous and previous.get("link_state") and "link_state" not in card:
        card["link_state"] = previous["link_state"]
    if previous and previous.get("copy_of_file_id") and "copy_of_file_id" not in card:
        card["copy_of_file_id"] = previous["copy_of_file_id"]  # provenance outlives any rebuild
    return card


def copy_status(card: dict, origin: dict | None) -> str | None:
    """None for a card that is not a recorded copy; "identical" while its content hash equals its
    origin's, "diverged" once it was edited (it is then its own note and keeps `copy_of_file_id` only as
    provenance). Derived on every call so there is no flag to go stale."""
    if not card.get("copy_of_file_id"):
        return None
    if origin is not None and card.get("content_hash") and card.get("content_hash") == origin.get("content_hash"):
        return "identical"
    return "diverged"


def reconcile_and_write(
    academic_hub_root: str, file_id: str, path: str, source_pdf_path: str | None, course: str,
    folder_category: str, content_sample: str, page_count: int, client,
    content_hash: str | None = None, known_doc_types: frozenset[str] = KNOWN_DOC_TYPES,
    source_asset_path: str | None = None, offering_label: str | None = None,
    source_kind: str | None = None, companion_of_file_id: str | None = None,
    companion_role: str | None = None, relationship_basis: str | None = None,
    previous_card: dict | None = None, prefilled: dict | None = None,
) -> dict:
    """The single entry point both pipeline hooks (and rebuild) call.
    Implements spec §4.3: never treats `path` as identity -- reconciles by
    `file_id` across every shard before ever generating anything new.
    known_doc_types is forwarded to generate_index_card() only on the
    genuinely-new-content path below -- reconciling an existing card
    never re-derives doc_type, so it's a no-op there. source_asset_path is
    additive: a new card defaults it to source_pdf_path when not given;
    reconciling an existing card only overwrites it when a non-None value
    is passed, so a caller that can't currently determine the asset
    location doesn't blow away a previously-known-good one.

    Note identity (`carry_note_identity`): a card keeps its `hub_id`; one with none takes the hub_id
    stamped in its `.md`. A newly generated card takes the file's hub_id, else `previous_card`'s
    (the card a caller removed to force regeneration), and that card's `link_state`.

    `prefilled` (a chapter's validated metadata, see check_prefilled) replaces the generation call
    for genuinely new content only; it adds the card's `split_result_id`, and `content_hash` is then
    required. An existing card is never rewritten from it: given a payload, the call raises
    ValueError before writing anything unless the card is current for it (same `content_hash`, same
    `split_result_id`, not a needs_indexing card). The caller deletes the card and rebuilds it with
    the new payload. With no payload, or with a matching one, a rebuild leaves the card as it is and
    keeps its `split_result_id`. `previous_card`'s embedding is reused when its title and summary
    are exactly the prefilled ones."""
    if prefilled is not None:
        check_prefilled(prefilled, known_doc_types, source_kind, companion_role, companion_of_file_id)
        if not content_hash:
            raise ValueError("a prefilled card needs the chapter file's content_hash")
    found = find_card_by_file_id(academic_hub_root, file_id)

    if found is not None:
        old_course, old_card = found
        if prefilled is not None:
            _require_card_current_for_prefilled(old_card, prefilled, content_hash, file_id)
        resolved_asset_path = (
            source_asset_path if source_asset_path is not None else old_card.get("source_asset_path")
        )
        changed = (
            old_card.get("path") != path
            or old_card.get("source_pdf_path") != source_pdf_path
            or old_card.get("source_asset_path") != resolved_asset_path
            or old_card.get("orphaned")
            or (source_kind is not None and (
                old_card.get("source_kind") != source_kind
                or old_card.get("companion_of_file_id") != companion_of_file_id
                or old_card.get("companion_role") != companion_role
                or old_card.get("relationship_basis") != relationship_basis
            ))
        )
        updated = dict(old_card)
        updated["path"] = path
        updated["source_pdf_path"] = source_pdf_path
        updated["source_asset_path"] = resolved_asset_path
        updated["course"] = course
        if offering_label is not None:
            updated["offering_label"] = offering_label
        updated["content_hash"] = content_hash
        if source_kind is not None:
            updated.update(source_kind=source_kind, companion_of_file_id=companion_of_file_id,
                           companion_role=companion_role, relationship_basis=relationship_basis)
        updated.pop("orphaned", None)
        if not updated.get("hub_id"):
            file_hub_id = _file_hub_id(academic_hub_root, path)
            if file_hub_id:
                updated["hub_id"] = file_hub_id
                changed = True
        if changed:
            updated["source_updated_at"] = now_iso()

        if old_course == course:
            if changed:
                save_shard(academic_hub_root, course, _replace_card(
                    load_shard(academic_hub_root, course), file_id, updated,
                ))
                recompute_course_entry(academic_hub_root, course)
            return updated

        # Moved to a different course.
        remaining = [c for c in load_shard(academic_hub_root, old_course) if c.get("file_id") != file_id]
        save_shard(academic_hub_root, old_course, remaining)
        new_course_cards = load_shard(academic_hub_root, course)
        new_course_cards.append(updated)
        save_shard(academic_hub_root, course, new_course_cards)
        recompute_course_entry(academic_hub_root, old_course)
        recompute_course_entry(academic_hub_root, course)
        return updated

    # No match anywhere -- genuinely new content (spec §4.3).
    reused_embedding = None
    if prefilled is not None and previous_card:
        old_vector = previous_card.get("embedding") or []
        if (previous_card.get("embedding_model") == EMBEDDING_MODEL_ID
                and len(old_vector) == EMBEDDING_DIMENSIONALITY
                and (previous_card.get("title") or "").strip() == prefilled["title"].strip()
                and (previous_card.get("summary") or "").strip() == prefilled["summary"].strip()):
            reused_embedding = list(old_vector)
    try:
        card = generate_index_card(
            file_id=file_id, path=path, source_pdf_path=source_pdf_path, course=course,
            folder_category=folder_category, content_sample=content_sample,
            page_count=page_count, client=client, content_hash=content_hash,
            known_doc_types=known_doc_types, source_asset_path=source_asset_path,
            offering_label=offering_label,
            source_kind=source_kind, companion_of_file_id=companion_of_file_id,
            companion_role=companion_role, relationship_basis=relationship_basis,
            prefilled=prefilled, embedding=reused_embedding,
        )
    except Exception as err:
        print(f"WARNING: index card generation failed for {path} ({err}); writing needs_indexing card.")
        card = make_failure_card(
            file_id=file_id, path=path, source_pdf_path=source_pdf_path,
            course=course, folder_category=folder_category, content_hash=content_hash,
            source_asset_path=source_asset_path, offering_label=offering_label,
            source_kind=source_kind, companion_of_file_id=companion_of_file_id,
            companion_role=companion_role, relationship_basis=relationship_basis,
        )
    carry_note_identity(academic_hub_root, card, previous_card)

    cards = load_shard(academic_hub_root, course)
    cards.append(card)
    save_shard(academic_hub_root, course, cards)
    recompute_course_entry(academic_hub_root, course)
    return card


# What a document is, for search filters: "journal_article" when absent on a journal_article card. Distinct from
# `source_kind` (how the card's text was produced) and `doc_type` (the corpus category).
PUBLICATION_KINDS = ("journal_article", "working_paper", "report", "evaluation", "web_page", "dataset")

IDENTITY_FIELDS = frozenset({"openalex_id", "doi", "openalex_topics", "publication_year", "publication_kind"})


def set_card_fields(academic_hub_root: str, file_id: str, fields: dict) -> bool:
    """Stamps external-identity fields (see IDENTITY_FIELDS) onto an existing card without touching anything
    else. Returns False, never raises, when no card exists yet; raises ValueError for any other key so this
    cannot be used to rewrite paths or hashes."""
    extra = set(fields) - IDENTITY_FIELDS
    if extra:
        raise ValueError(f"not identity fields: {sorted(extra)}")
    found = find_card_by_file_id(academic_hub_root, file_id)
    if found is None:
        return False
    course, card = found
    updated = {**card, **fields}
    if updated != card:
        save_shard(academic_hub_root, course, _replace_card(load_shard(academic_hub_root, course), file_id, updated))
    return True


LINK_STATES = frozenset({"unresolved"})


def set_link_state(academic_hub_root: str, file_id: str, state: str | None) -> bool:
    """Sets (or with None removes) the card's `link_state` (hub-path-resilience P3: "unresolved" while
    a relink review item is open, so consumers skip the card) and touches nothing else. Returns False,
    never raises, when no card exists; raises ValueError for a state outside LINK_STATES."""
    if state is not None and state not in LINK_STATES:
        raise ValueError(f"unknown link_state: {state!r}")
    found = find_card_by_file_id(academic_hub_root, file_id)
    if found is None:
        return False
    course, card = found
    updated = {k: v for k, v in card.items() if k != "link_state"}
    if state is not None:
        updated["link_state"] = state
    if updated != card:
        save_shard(academic_hub_root, course, _replace_card(load_shard(academic_hub_root, course), file_id, updated))
    return True


def set_rag_md_path(academic_hub_root: str, file_id: str, rag_md_path: str) -> bool:
    """Called by describe_images.py's hook (Task 10) once it produces
    .rag.md -- finds the existing card by file_id (reusing
    find_card_by_file_id rather than duplicating the shard scan) and sets
    rag_md_path on it, without touching anything else on the card (no
    regeneration). Returns False (never raises) if no card exists yet for
    this file_id -- the caller logs that as a warning, same failure-
    isolation philosophy as everywhere else in this module."""
    found = find_card_by_file_id(academic_hub_root, file_id)
    if found is None:
        return False
    course, card = found
    updated = dict(card)
    updated["rag_md_path"] = rag_md_path
    save_shard(academic_hub_root, course, _replace_card(
        load_shard(academic_hub_root, course), file_id, updated,
    ))
    return True


def update_card_paths(
    academic_hub_root: str, file_id: str, path: str, rag_md_path: str | None = None,
    orphaned: bool | None = None,
) -> bool:
    """Called by describe_images.py's naming-reconciliation pass when a
    book's output folder gets renamed (a better author/title/year guess
    becomes available for a book converted before that tier existed) with
    no change to its actual content. Updates only `path` (and `rag_md_path`,
    when the book already had one) on the existing card by file_id -- no
    regeneration, no content_hash/course change, same no-op-if-missing
    contract as set_rag_md_path(). Deliberately not folded into
    reconcile_and_write(), which always requires content_sample/page_count/
    client for its genuinely-new-content path even though a pure rename
    never touches any of those. Returns False (never raises) if no card
    exists yet for this file_id. `orphaned`: None leaves the flag as is,
    False removes it (the card's file was found again: reconcile repair),
    True sets it (an undo restoring a flag the repair log recorded)."""
    found = find_card_by_file_id(academic_hub_root, file_id)
    if found is None:
        return False
    course, card = found
    updated = dict(card)
    updated["path"] = path
    if rag_md_path is not None:
        updated["rag_md_path"] = rag_md_path
    if orphaned is False:
        updated.pop("orphaned", None)
    elif orphaned:
        updated["orphaned"] = True
    save_shard(academic_hub_root, course, _replace_card(
        load_shard(academic_hub_root, course), file_id, updated,
    ))
    return True


def update_card_content_hash(academic_hub_root: str, file_id: str, content_hash: str) -> bool:
    """Refreshes only `content_hash` on an existing card by file_id -- no
    regeneration, no path/course change, same no-op-if-missing contract as
    update_card_paths(). Called by resolve_questions.py after
    apply_markers() rewrites a note's .rag.md with resolved-answer markers:
    the card's stored hash must reflect that rewrite, or
    chunk_index.chunk()'s own staleness check (which compares its stored
    chunks' hash against the card's hash, never the live file) would never
    notice the change. Returns False (never raises) if no card exists yet
    for this file_id."""
    found = find_card_by_file_id(academic_hub_root, file_id)
    if found is None:
        return False
    course, card = found
    updated = dict(card)
    updated["content_hash"] = content_hash
    save_shard(academic_hub_root, course, _replace_card(
        load_shard(academic_hub_root, course), file_id, updated,
    ))
    return True
