"""
chunk_index.py
Passage-level chunking, embedding, and storage for the academic-hub
source indexer (spec: docs/superpowers/specs/2026-08-29-passage-embeddings-design.md).

Deliberately separate from index_card.py (per-file cards) and
retag.py (corpus-wide tag mining) -- chunking is per-file like cards,
but runs on its own explicit schedule (index_search.py's `chunk`
subcommand), not automatically inside a pipeline hook, for the same
reason retag stays a separate pass: a first-time capability like this
is lower-risk built and proven standalone first, and hook-time
chunking would mean a single textbook conversion run also pays for
potentially hundreds of chunk-embedding calls inline with no separate
control over when that cost is paid.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass

from google.genai import types

from core.env.gemini_utils import call_with_retries
from core.indexer.index_card import (
    EMBEDDING_DIMENSIONALITY, EMBEDDING_MODEL, EMBEDDING_MODEL_ID,
    compute_content_hash, content_hash_matches, list_courses, load_shard,
)


def chunks_dir(academic_hub_root: str) -> str:
    return os.path.join(academic_hub_root, ".index", "chunks")


def chunks_path(academic_hub_root: str, course: str) -> str:
    return os.path.join(chunks_dir(academic_hub_root), f"{course}.json")


def load_chunks(academic_hub_root: str, course: str) -> list[dict]:
    path = chunks_path(academic_hub_root, course)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_chunks(academic_hub_root: str, course: str, chunks: list[dict]) -> None:
    path = chunks_path(academic_hub_root, course)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="chunks-", suffix=".tmp", dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class _PassageStore:
    """One run's copy of the passage files, which are large and slow to parse. A file is read
    again only when it changed on disk, so another writer's passages are never overwritten."""

    def __init__(self) -> None:
        self._cached: dict[str, tuple[tuple[int, int, int] | None, list[dict]]] = {}

    @staticmethod
    def _signature(path: str) -> tuple[int, int, int] | None:
        try:
            stat = os.stat(path)
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def load(self, academic_hub_root: str, course: str) -> list[dict]:
        """The course's passages. Callers must not mutate the returned list."""
        path = chunks_path(academic_hub_root, course)
        signature = self._signature(path)
        cached = self._cached.get(path)
        if cached is None or cached[0] != signature:
            cached = self._cached[path] = (signature, load_chunks(academic_hub_root, course))
        return cached[1]

    def save(self, academic_hub_root: str, course: str, chunks: list[dict]) -> None:
        save_chunks(academic_hub_root, course, chunks)
        path = chunks_path(academic_hub_root, course)
        self._cached[path] = (self._signature(path), chunks)


_FRONTMATTER_RE = re.compile(r"\A---\n.*?\n---\n\n?", re.DOTALL)
_PAGE_MARKER_RE = re.compile(r"<!-- page (\d+) -->")


def _strip_yaml_frontmatter(text: str) -> str:
    return _FRONTMATTER_RE.sub("", text, count=1)


def _page_markers(body: str) -> list[tuple[int, int]]:
    return [(int(m.group(1)), m.start()) for m in _PAGE_MARKER_RE.finditer(body)]


def _strip_front_matter_by_page(body: str, front_matter_end: int) -> str:
    """Drops everything up to and including the last front-matter page
    (title page, author, table of contents) for a textbook -- confirmed
    live that Marker's conversion marks front-matter lines with `#`
    (e.g. a bare author name), which would otherwise produce garbage
    heading-tier chunks. front_matter_end is the same boundary
    describe_images.py's load_front_matter_end() already reads from
    run_config.json for exactly this purpose on the image-description
    side."""
    for page, offset in _page_markers(body):
        if page > front_matter_end:
            return body[offset:]
    return body  # nothing past the boundary was found -- keep everything


@dataclass
class _Span:
    start: int
    end: int
    tier: str
    heading_path: list[str] | None = None
    problem_label: str | None = None
    paragraph_range: list[int] | None = None


_HEADING_RE = re.compile(r"(?m)^(#{1,6})\s+(.*)$")
_MIN_HEADING_MATCHES = 2  # confirmed live: old_exam_2021.md has exactly 1
# real heading in 22 pages -- not real document structure. 2+ is the
# floor for "this file is actually organized into headed sections."


def _split_by_headings(body: str) -> list[_Span] | None:
    matches = list(_HEADING_RE.finditer(body))
    if len(matches) < _MIN_HEADING_MATCHES:
        return None

    spans = []
    stack: list[tuple[int, str]] = []  # (heading level, heading text)
    for i, m in enumerate(matches):
        level = len(m.group(1))
        heading_text = m.group(2).strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading_text))

        spans.append(_Span(
            start=start, end=end, tier="heading",
            heading_path=[h for _, h in stack],
        ))
    return spans


_PROBLEM_BOUNDARY_PATTERNS = [
    re.compile(r"(?m)^\d+\.\s"),
    re.compile(r"(?m)^\*\*Practice Problem \d+"),
    re.compile(r"(?m)^Problem \d+"),
    re.compile(r"(?m)^Question \d+"),
]
_MIN_PROBLEM_MATCHES = 3  # same reasoning as retag.py's MIN_TAG_CLUSTER_SIZE:
# a weak/sparse match count isn't trusted as real document structure.
_PROBLEM_LABEL_RE = re.compile(r"^\**\s*(?:Practice Problem|Problem|Question)?\s*(\d+)", re.IGNORECASE)


def _problem_label_at(body: str, start: int) -> str:
    first_line = body[start:start + 80].split("\n", 1)[0]
    m = _PROBLEM_LABEL_RE.match(first_line)
    return f"Problem {m.group(1)}" if m else "Problem"


def _detect_problem_boundaries(body: str) -> list[_Span] | None:
    starts = set()
    for pattern in _PROBLEM_BOUNDARY_PATTERNS:
        starts.update(m.start() for m in pattern.finditer(body))
    if len(starts) < _MIN_PROBLEM_MATCHES:
        return None

    ordered = sorted(starts)
    spans = []
    for i, start in enumerate(ordered):
        end = ordered[i + 1] if i + 1 < len(ordered) else len(body)
        spans.append(_Span(
            start=start, end=end, tier="problem_number",
            problem_label=_problem_label_at(body, start),
        ))
    return spans


def _split_by_pages(body: str) -> list[_Span]:
    markers = _page_markers(body)
    if not markers:
        return [_Span(start=0, end=len(body), tier="page")]

    spans = []
    for i, (_, offset) in enumerate(markers):
        end = markers[i + 1][1] if i + 1 < len(markers) else len(body)
        spans.append(_Span(start=offset, end=end, tier="page"))
    return spans


_CHUNK_MAX_CHARS = 3000  # confirmed live against LN_Optimization.md's 112 real
# sections: median 678 chars, p90 1,937, but a real max of 34,054 -- this
# sits above the real p90 (rarely fires on well-structured content) while
# firmly bounding the outlier tail.
_CHUNK_MIN_CHARS = 80  # drops a heading immediately followed by another
# heading with no real content between them -- noise, not retrievable content.

_PARAGRAPH_BREAK_RE = re.compile(r"\n\s*\n")


def _subdivide_oversized(spans: list[_Span], body: str) -> list[_Span]:
    result = []
    for span in spans:
        if span.end - span.start <= _CHUNK_MAX_CHARS:
            result.append(span)
            continue
        result.extend(_split_span_by_paragraph(span, body))
    return result


def _split_span_by_paragraph(span: _Span, body: str) -> list[_Span]:
    """Greedily fills each sub-span up to _CHUNK_MAX_CHARS, cutting only
    at blank-line paragraph breaks -- the one structural boundary
    guaranteed to exist regardless of which tier produced the oversized
    span (a lettered sub-part like "(a)"/"(b)" is itself normally
    paragraph-separated already, so this one rule covers both cases
    without separate sub-part-detection logic)."""
    text = body[span.start:span.end]
    break_ends = [0] + [m.end() for m in _PARAGRAPH_BREAK_RE.finditer(text)] + [len(text)]

    boundaries = [break_ends[0]]
    chunk_start = break_ends[0]
    for i in range(1, len(break_ends)):
        if break_ends[i] - chunk_start > _CHUNK_MAX_CHARS and break_ends[i - 1] > chunk_start:
            boundaries.append(break_ends[i - 1])
            chunk_start = break_ends[i - 1]
    boundaries.append(break_ends[-1])

    return [
        _Span(
            start=span.start + boundaries[i], end=span.start + boundaries[i + 1],
            tier=span.tier, heading_path=span.heading_path, problem_label=span.problem_label,
        )
        for i in range(len(boundaries) - 1)
    ]


def _split_by_paragraphs(body: str) -> list[_Span]:
    """Fallback tier for content with no heading structure AND no page
    markers at all -- e.g. a short .docx-derived essay, which has
    neither (unlike the PDF pipelines this module was originally built
    for). Without this, _split_by_pages's own no-markers fallback
    produces one giant tier="page" span with no actual page number,
    which _render_citation then prints as an empty label -- confirmed
    live against the real research/ corpus (2026-08-30). Groups
    paragraphs into chunks using the same greedy-fill-at-blank-line-
    breaks rule as _split_span_by_paragraph's oversized-span
    subdivision, but starting fresh from the whole document and
    tracking 1-indexed paragraph numbers so citations can read like
    '¶3' or '¶2-4' -- a locator that actually means something for a
    one-or-two-page document, unlike a page number it doesn't have."""
    break_ends = [0] + [m.end() for m in _PARAGRAPH_BREAK_RE.finditer(body)] + [len(body)]
    total_paragraphs = len(break_ends) - 1  # break_ends[i] is paragraph i's start (0-indexed)

    boundaries = [0]  # paragraph indices where each chunk starts
    chunk_start = 0
    for i in range(1, total_paragraphs):
        if break_ends[i + 1] - break_ends[chunk_start] > _CHUNK_MAX_CHARS and i > chunk_start:
            boundaries.append(i)
            chunk_start = i
    boundaries.append(total_paragraphs)

    return [
        _Span(
            start=break_ends[boundaries[i]], end=break_ends[boundaries[i + 1]], tier="paragraph",
            paragraph_range=[boundaries[i] + 1, boundaries[i + 1]],  # 1-indexed, inclusive
        )
        for i in range(len(boundaries) - 1)
    ]


_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _page_range_for_span(
    start: int, end: int, markers: list[tuple[int, int]], body: str | None = None,
) -> list[int] | None:
    """First and last page with text in [start, end). A marker opens its page, so a span with text
    before its first marker also covers the page already open, and a marker with no text after it
    inside the span adds no page. Without `body`, only the marker offsets are considered."""
    def has_text(a: int, b: int) -> bool:
        return body is not None and bool(_COMMENT_RE.sub("", body[a:b]).strip())

    in_span = [(page, offset) for page, offset in markers if start <= offset < end]
    if body is not None:
        while len(in_span) > 0 and not has_text(in_span[-1][1], end):
            last = in_span.pop()
            if not in_span and not has_text(start, last[1]):
                return [last[0], last[0]]
    pages = [page for page, _ in in_span]
    before = [page for page, offset in markers if offset <= start]
    if before and (not in_span or has_text(start, in_span[0][1])):
        pages.append(before[-1])
    return [min(pages), max(pages)] if pages else None


_BLANK_LINE_RUN_RE = re.compile(r"\n{3,}")


def _strip_page_markers(text: str) -> str:
    """Removes the `<!-- page N -->` boundary comments _split_by_pages
    and _split_by_headings leave embedded in a span's own text -- e.g. a
    page-tier span starts exactly at its marker's offset, and a
    heading-tier span can straddle a page break mid-text. Left in, this
    comment pollutes both the embedding input and the citable text shown
    to a user (confirmed live: 353/609 real microecon chunks carried
    one). page_range is computed separately from the unstripped body, so
    stripping here loses no citation information."""
    text = _PAGE_MARKER_RE.sub("", text)
    return _BLANK_LINE_RUN_RE.sub("\n\n", text).strip()


def _finalize_chunks(spans: list[_Span], body: str) -> list[dict]:
    markers = _page_markers(body)
    result = []
    for span in spans:
        text = _strip_page_markers(body[span.start:span.end])
        if len(text) < _CHUNK_MIN_CHARS:
            continue
        result.append({
            "text": text,
            "tier": span.tier,
            "heading_path": span.heading_path,
            "problem_label": span.problem_label,
            "page_range": _page_range_for_span(span.start, span.end, markers, body),
            "paragraph_range": span.paragraph_range,
        })
    return result


_PROBLEM_TIER_FOLDER_CATEGORIES = ("problem_sets", "recitation_slides")


def chunk_file(
    text: str, doc_type: str, folder_category: str, front_matter_end: int | None = None,
) -> list[dict]:
    """Tiered chunking (spec §4): headings first, numbered-problem
    detection second (problem_sets/recitation_slides only, empirically
    validated before being trusted), page-based fallback when the
    content actually has page markers, paragraph-based fallback when
    it doesn't (a .docx-derived document like a short essay has neither
    headings nor pages -- see _split_by_paragraphs). Every tier's
    output goes through the same size cap and minimum-length filter.
    Pure function -- no file I/O, no network calls; front_matter_end is
    computed by the caller (generation happens in
    generate_chunks_for_file, which has filesystem access) via
    describe_images.py's existing load_front_matter_end()."""
    body = _strip_yaml_frontmatter(text)
    if doc_type == "textbook" and front_matter_end is not None:
        body = _strip_front_matter_by_page(body, front_matter_end)

    spans = _split_by_headings(body)
    if spans is None and folder_category in _PROBLEM_TIER_FOLDER_CATEGORIES:
        spans = _detect_problem_boundaries(body)
    if spans is None:
        spans = _split_by_pages(body) if _page_markers(body) else _split_by_paragraphs(body)

    spans = _subdivide_oversized(spans, body)
    return _finalize_chunks(spans, body)


def _folder_category_from_path(path: str) -> str:
    """The literal folder segment two levels up from processed_outputs/
    (e.g. "recitation_slides", "textbooks-and-papers") -- cards don't
    store this directly (only the LLM-classified doc_type, a separate,
    imperfect signal), so it's re-derived from the path exactly the way
    index_search.py's rebuild() computes it when a file is first
    discovered. Card paths are always stored with "/" separators
    regardless of OS."""
    parts = path.split("/")
    if "processed_outputs" not in parts:
        return ""
    idx = parts.index("processed_outputs")
    return parts[idx - 1] if idx >= 1 else ""


def _embed_chunk_text(client, text: str) -> list[float]:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL, contents=text,
        config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIMENSIONALITY),
    )
    return list(response.embeddings[0].values)


def chunk_source_path(academic_hub_root: str, card: dict) -> str:
    """The hub-relative file a card's passages are read from. A converted textbook's card points at
    the plain .md; its passages come from the .rag.md beside it (same text plus image descriptions),
    or from the recorded rag_md_path when there is no sibling."""
    path = card["path"]
    if card.get("doc_type") != "textbook" and not card.get("rag_md_path"):
        return path
    sibling = None
    if path.endswith(".md") and not path.endswith(".rag.md"):
        sibling = path[:-len(".md")] + ".rag.md"
    for candidate in (sibling, card.get("rag_md_path")):
        if candidate and os.path.isfile(os.path.join(academic_hub_root, candidate)):
            return candidate
    return path


def _chunk_source_hash(academic_hub_root: str, card: dict) -> str | None:
    """None when passages come from the card's own file (content_hash already covers it)."""
    source = chunk_source_path(academic_hub_root, card)
    if source == card["path"]:
        return None
    return compute_content_hash(os.path.join(academic_hub_root, source))


def source_current(academic_hub_root: str, card: dict, chunks: list[dict]) -> bool:
    """True if `chunks` were built from the file the card's passages are read from, as it is now."""
    wanted = _chunk_source_hash(academic_hub_root, card)
    return all(c.get("chunk_source_hash") == wanted for c in chunks)


def _chunks_current(academic_hub_root: str, card: dict, chunks: list[dict]) -> bool:
    return (bool(chunks) and all(c["content_hash"] == card["content_hash"] for c in chunks)
            and source_current(academic_hub_root, card, chunks))


def has_no_passages(card: dict) -> bool:
    """A split book's front-matter chapter: title page and contents, not worth retrieving."""
    return (card.get("companion_role") == "chapter"
            and card["path"].rsplit("/", 1)[-1].startswith("00_front_matter"))


def _chunks_from_source(academic_hub_root: str, card: dict) -> list[dict]:
    """Structure only: no API calls."""
    if has_no_passages(card):
        return []
    with open(os.path.join(academic_hub_root, chunk_source_path(academic_hub_root, card)),
              "r", encoding="utf-8") as f:
        text = f.read()

    front_matter_end = None
    if card["doc_type"] == "textbook":
        from pipelines.convert_textbook.describe_images import load_front_matter_end
        front_matter_end = load_front_matter_end(
            os.path.dirname(os.path.join(academic_hub_root, card["path"])))

    return chunk_file(text, card["doc_type"], _folder_category_from_path(card["path"]), front_matter_end)


def _usable_vector(chunk_record: dict) -> bool:
    vector = chunk_record.get("embedding") or []
    return (chunk_record.get("embedding_model") == EMBEDDING_MODEL_ID
            and len(vector) == EMBEDDING_DIMENSIONALITY
            and all(math.isfinite(x) for x in vector) and any(vector))


def load_vector_memo(
    academic_hub_root: str, store: _PassageStore | None = None,
) -> dict[str, list[float]]:
    """Exact passage text -> stored vector of the current model, across every course."""
    memo: dict[str, list[float]] = {}
    store = store or _PassageStore()
    for course in list_courses(academic_hub_root):
        for record in store.load(academic_hub_root, course):
            if _usable_vector(record):
                memo.setdefault(record["text"], record["embedding"])
    return memo


_DESCRIPTION_LINE_RE = re.compile(r"(?m)^> \*\*Image description:\*\*[^\n]*$")
IMAGE_DESCRIPTION_END = "<!-- /image description -->"
# A block runs to its end marker, never past the next block's label. Blocks written before the
# marker existed end at the first blank line.
_DESCRIPTION_BLOCK_RE = re.compile(
    r"(?m)^> \*\*Image description:\*\*"
    rf"(?:(?:(?!\n> \*\*Image description:\*\*)[\s\S])*?{re.escape(IMAGE_DESCRIPTION_END)}"
    r"|[^\n]*(?:\n(?!\n)[^\n]*)*)")


def description_free_key(text: str, pattern: re.Pattern = _DESCRIPTION_BLOCK_RE) -> str:
    """Passage text without image descriptions and with whitespace collapsed."""
    return " ".join(pattern.sub("", text).split())


def _assign_chunk_ids(file_id: str, texts: list[str], previous: list[dict]) -> list[str]:
    """Saved citations name passages by chunk_id, so an id must never come to mean other text.
    A first chunking numbers by position. Afterwards a passage keeps an old id only if its text is
    unchanged apart from image descriptions; any other passage gets an id derived from its text."""
    if not previous:
        return [f"{file_id}-{i:03d}" for i in range(len(texts))]
    ids: list[str | None] = [None] * len(texts)
    used: set[str] = set()
    for key in (lambda t: t,
                lambda t: description_free_key(t, _DESCRIPTION_LINE_RE),
                description_free_key):
        available: dict[str, list[str]] = {}
        for record in previous:
            if record["chunk_id"] not in used:
                available.setdefault(key(record["text"]), []).append(record["chunk_id"])
        for i, text in enumerate(texts):
            if ids[i] is None and available.get(key(text)):
                ids[i] = available[key(text)].pop(0)
                used.add(ids[i])
    for i, text in enumerate(texts):
        if ids[i] is None:
            stem = f"{file_id}-x{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}"
            candidate, n = stem, 1
            while candidate in used:
                n += 1
                candidate = f"{stem}-{n}"
            ids[i] = candidate
            used.add(candidate)
    return ids


def generate_chunks_for_file(
    academic_hub_root: str, course: str, card: dict, client, memo: dict[str, list[float]] | None = None,
    store: _PassageStore | None = None,
) -> dict:
    """Chunk + embed one file's content, atomically (spec §5): parses
    structure locally first (no API cost via chunk_file()), then embeds
    every passage whose exact text has no stored vector, one at a time
    through call_with_retries (if any single embedding call ultimately
    fails after retries, the whole file's update is abandoned before
    anything is written, so a partial failure never leaves a
    half-updated set for this file in .index/chunks/<course>.json).
    Skips entirely (no API calls at all) when the file's chunks are
    already up to date with its card and its chunk source. `memo` is
    load_vector_memo()'s result and `store` the passage cache, both shared
    across a run."""
    file_id = card["file_id"]
    store = store or _PassageStore()
    existing = store.load(academic_hub_root, course)
    current_for_file = [c for c in existing if c["file_id"] == file_id]
    if _chunks_current(academic_hub_root, card, current_for_file):
        return {"chunks_written": 0}

    source_hash = _chunk_source_hash(academic_hub_root, card)
    raw_chunks = _chunks_from_source(academic_hub_root, card)
    if memo is None:
        memo = load_vector_memo(academic_hub_root, store)
    chunk_ids = _assign_chunk_ids(file_id, [raw["text"] for raw in raw_chunks], current_for_file)

    new_chunks = []
    for i, raw in enumerate(raw_chunks):
        embedding = memo.get(raw["text"])
        if embedding is None:
            embedding = call_with_retries(lambda t=raw["text"]: _embed_chunk_text(client, t))
            memo[raw["text"]] = embedding
        record = {
            "chunk_id": chunk_ids[i],
            "file_id": file_id,
            "chunk_index": i,
            "tier": raw["tier"],
            "heading_path": raw["heading_path"],
            "problem_label": raw["problem_label"],
            "page_range": raw["page_range"],
            "paragraph_range": raw["paragraph_range"],
            "text": raw["text"],
            "embedding": embedding,
            "embedding_model": EMBEDDING_MODEL_ID,
            "content_hash": card["content_hash"],
        }
        if source_hash is not None:
            record["chunk_source_hash"] = source_hash
        new_chunks.append(record)

    remaining = [c for c in existing if c["file_id"] != file_id]
    store.save(academic_hub_root, course, remaining + new_chunks)
    return {"chunks_written": len(new_chunks)}


def chunk(
    academic_hub_root: str, client, course: str | None = None,
    file: str | None = None, dry_run: bool = False, file_id: str | None = None,
) -> dict:
    """Iterates every non-orphaned, embedded card (needs_indexing cards
    have no embedding yet -- nothing to chunk) and calls
    generate_chunks_for_file() for each. One file's failure is logged
    and skipped, never aborts the pass (same failure-isolation
    philosophy as index_search.py's rebuild()). dry_run reports what
    WOULD be (re-)chunked, and how many of its passages would reuse a
    stored vector or need an embedding call, without calling the API or
    writing anything."""
    if file is not None and file_id is not None:
        raise ValueError("file and file_id selectors are mutually exclusive")
    if file_id is not None and course is None:
        raise ValueError("file_id selection requires a course")
    stats = {"chunked": 0, "unchanged": 0, "failed": 0, "skipped_no_embedding": 0}
    selected: dict | None = None
    target_written = 0
    target_status = "missing_card"
    store = _PassageStore()
    memo = load_vector_memo(academic_hub_root, store)
    if dry_run:
        stats.update(passages_reused=0, passages_to_embed=0, approx_tokens_to_embed=0)

    for course_name in list_courses(academic_hub_root):
        if course is not None and course_name != course:
            continue
        cards = load_shard(academic_hub_root, course_name)
        if file_id is not None:
            cards = [card for card in cards if card.get("file_id") == file_id]
            if len(cards) > 1:
                raise ValueError(f"multiple cards match file_id {file_id!r} in {course_name}")
        for card in cards:
            if file_id is not None:
                selected = card
                md_path = os.path.join(academic_hub_root, card["path"])
                if card.get("orphaned"):
                    target_status = "orphaned"
                elif card.get("needs_indexing"):
                    target_status = "needs_indexing"
                elif not card.get("embedding"):
                    target_status = "no_embedding"
                elif not os.path.isfile(md_path):
                    target_status = "missing_source"
                elif not content_hash_matches(md_path, card.get("content_hash")):
                    target_status = "stale_card"
                else:
                    target_status = "current"
                if target_status != "current":
                    continue
            if card.get("orphaned") or card.get("needs_indexing") or not card.get("embedding"):
                stats["skipped_no_embedding"] += 1
                continue
            if file is not None and not card["path"].endswith(file):
                continue

            if dry_run:
                existing = store.load(academic_hub_root, course_name)
                current = [c for c in existing if c["file_id"] == card["file_id"]]
                try:
                    if _chunks_current(academic_hub_root, card, current) or (
                            has_no_passages(card) and not current):
                        stats["unchanged"] += 1
                        continue
                    pending = _chunks_from_source(academic_hub_root, card)
                except OSError as err:
                    print(f"WARNING: cannot read {card['path']} ({err})")
                    stats["failed"] += 1
                    continue
                stats["chunked"] += 1
                for raw in pending:
                    if raw["text"] in memo:
                        stats["passages_reused"] += 1
                    else:
                        memo[raw["text"]] = []  # a later duplicate reuses it
                        stats["passages_to_embed"] += 1
                        stats["approx_tokens_to_embed"] += len(raw["text"]) // 4
                continue

            try:
                result = generate_chunks_for_file(academic_hub_root, course_name, card, client, memo, store)
            except Exception as err:
                if file_id is None:
                    print(f"WARNING: chunking failed for {card['path']} ({err}); "
                          f"rerun `python index_search.py chunk` later to retry.")
                stats["failed"] += 1
                continue

            target_written = result["chunks_written"]
            if result["chunks_written"] > 0:
                stats["chunked"] += 1
            else:
                stats["unchanged"] += 1

    if file_id is not None:
        return {"file_id": file_id, "matched": selected is not None,
                "chunks_written": target_written, "card_status": target_status,
                "failed": stats["failed"]}
    return stats
