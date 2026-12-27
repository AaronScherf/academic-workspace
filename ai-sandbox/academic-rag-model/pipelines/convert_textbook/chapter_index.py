"""
chapter_index.py
Pure-Python helpers for building a chapter index from a textbook PDF --
either from its embedded outline, or bootstrapped from a parse of its own
rendered table of contents -- used by convert_textbook.py to align chunk
boundaries to chapter breaks and to tag output pages with physical PDF page
index and (where derivable) printed folio number.

Deliberately has NO dependency on marker, torch, or surya: convert_textbook.py
imports those at module scope, which requires the GCP VM's CUDA environment
to even succeed, so nothing that depends on them can be unit tested off that
VM. Everything in this module can be, on any machine with pypdf installed.
"""
from __future__ import annotations

import difflib
import logging
import re
from collections import Counter
from dataclasses import dataclass


_logger = logging.getLogger(__name__)


@dataclass
class ChapterEntry:
    title: str
    physical_page: int | None = None
    folio_page: int | None = None
    folio_is_roman: bool = False
    folio_raw: str | None = None


def get_all_outline_entries(reader) -> list[ChapterEntry]:
    """
    Every entry in the PDF's embedded outline/bookmarks, at any depth,
    flattened into one list. Deliberately doesn't assume the top level is
    chapter granularity -- confirmed on a real book (Hammack's Book of
    Proof) that some PDFs organize their outline by Part, with the real
    chapters nested one level underneath. Deciding which entries are
    actually chapters is the caller's job (see
    resolve_chapters_from_outline_and_toc), not this function's -- it just
    surfaces every candidate. Never raises: returns [] if there's no
    outline, or if resolving entries fails outright.
    """
    try:
        outline = reader.outline
    except Exception:
        return []
    if not outline:
        return []

    def _walk(items) -> list[ChapterEntry]:
        entries = []
        for item in items:
            # pypdf represents nested outline levels as sub-lists immediately
            # following their parent item -- recurse into them rather than
            # skipping them, since chapter granularity isn't reliably at
            # any one fixed depth across different books.
            if isinstance(item, list):
                entries.extend(_walk(item))
                continue
            try:
                page_num = reader.get_destination_page_number(item)
                title = str(item.title).strip()
            except Exception:
                continue
            if title:
                entries.append(ChapterEntry(title=title, physical_page=page_num))
        return entries

    return _walk(outline)


_ROMAN_CHARS = "ivxlcdm"
_ARABIC_FOLIO_RE = re.compile(r"^\d{1,4}$")
_ROMAN_FOLIO_RE = re.compile(r"^[ivxlcdm]{1,7}$", re.IGNORECASE)
_ROMAN_VALUES = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_ROMAN_TABLE = [
    (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"),
    (100, "c"), (90, "xc"), (50, "l"), (40, "xl"),
    (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
]


def _normalize_roman_ocr(token: str) -> str:
    """
    Corrects a common OCR confusion where a printed lowercase roman
    numeral 'i' is misread as lowercase 'l' -- confirmed against real
    output: Rudin's printed "ix" (9) came out as literal "lX". Only
    triggers on a leading lowercase 'l' immediately followed by another
    uppercase roman letter, since a genuine roman numeral is consistently
    cased within one token -- a lowercase 'l' next to an uppercase letter
    is itself the tell that this isn't a real roman numeral as typed.
    """
    if len(token) >= 2 and token[0] == "l" and token[1].isupper() and token[1].lower() in _ROMAN_CHARS:
        return "i" + token[1:]
    return token


def _int_to_roman(n: int) -> str:
    if n <= 0 or n > 3999:
        return ""
    result = []
    for value, symbol in _ROMAN_TABLE:
        while n >= value:
            result.append(symbol)
            n -= value
    return "".join(result)


def _roman_to_int(token: str) -> int | None:
    """Converts a roman numeral string to an int, or None if invalid.
    Round-trips the result back through _int_to_roman to reject
    non-canonical junk (e.g. "iiii", "vv") that naive subtractive-pair
    parsing would otherwise accept."""
    token = token.lower()
    if not token or any(ch not in _ROMAN_VALUES for ch in token):
        return None
    total, prev = 0, 0
    for ch in reversed(token):
        value = _ROMAN_VALUES[ch]
        if value < prev:
            total -= value
        else:
            total += value
            prev = value
    if _int_to_roman(total) != token:
        return None
    return total


def _parse_folio_token(token: str) -> tuple[int | None, bool, str | None]:
    """
    Given a candidate trailing token from a TOC line or a page's own
    header/footer, returns (folio_page, is_roman, folio_raw), or
    (None, False, None) if it doesn't look like a folio number at all.
    """
    if _ARABIC_FOLIO_RE.match(token):
        return int(token), False, token
    # Reject ambiguous OCR noise: a single lowercase 'l' is not confidently correctable.
    if token == "l":
        return None, False, None
    normalized = _normalize_roman_ocr(token)
    if _ROMAN_FOLIO_RE.match(normalized):
        value = _roman_to_int(normalized)
        if value is not None:
            return value, True, token
    return None, False, None


_CHAPTER_WORD_RE = re.compile(r"^chapter\s+\d+\b[.:]?\s*(.*)$", re.IGNORECASE)
_CHAPTER_WORD_NUM_RE = re.compile(r"^chapter\s+(\d+)\b", re.IGNORECASE)
_STANDALONE_CHAPTER_MARKER_RE = re.compile(r"^chapter\s+(\d+)\s*$", re.IGNORECASE)
_BARE_CHAPTER_NUM_RE = re.compile(r"^(\d+)\.?\s+(\S.*)$")
_TOC_LINK_RE = re.compile(r"\[([^\]]*)\]\(#page-(\d+)-\d+\)")


def _cells_from_markdown_line(line: str) -> str:
    """Joins a markdown table row's non-empty, non-separator cells with a
    single space. For a non-table line, strips a leading heading marker
    (#, ##, ...) and returns the rest unchanged."""
    stripped = re.sub(r"^#{1,6}\s*", "", line.strip())
    if stripped.startswith("|"):
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        cells = [c for c in cells if c and not re.fullmatch(r"-+", c)]
        return " ".join(cells)
    return stripped


def _strip_markdown_inline(text: str) -> tuple[str, int | None]:
    """
    Strips bold/italic markup and <b>/<i> tags. If a markdown link
    [text](#page-N-M) is present, replaces it with its visible text and
    separately returns the physical page N; otherwise returns
    (cleaned_text, None).
    """
    physical_page = None
    m = _TOC_LINK_RE.search(text)
    if m:
        physical_page = int(m.group(2))
        text = text[: m.start()] + m.group(1) + text[m.end() :]
    text = re.sub(r"</?b>|</?i>", "", text)
    text = re.sub(r"[*_]{1,3}", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text, physical_page


_COLLAPSED_SUBSECTION_RE = re.compile(r"(?<![\d.])\d{1,2}\.\d{1,2}(?![\d.])")


def split_collapsed_toc_line(line: str) -> list[str]:
    """
    A whole table of contents OCR'd onto ONE line ("1 Introduction 1 1.1 The ... 8 Bibliography 10 I
    Collective Choice 11 13 2 The Aggregation of Preferences 2.1 Arrow's Theorem 17 ...", seen in
    Salanie's Market Failures) is turned into one "N Title FOLIO" line per chapter, so
    parse_printed_toc can read it. A chapter starts at an integer N followed by a capitalised
    title and then, with at most a folio in between, its first section "N.1". The folio is the
    integer right after the title or, when the OCR moved it in front of the chapter number
    ("11 13 2 The Aggregation..."), the last integer before the chapter number. Any other line
    is returned unchanged.
    """
    text = re.sub(r"\s+", " ", line).strip()
    if len(text) < 200 or len(_COLLAPSED_SUBSECTION_RE.findall(text)) < 4:
        return [line]
    starts = []
    for m in re.finditer(r"(?<![\d.])(\d{1,2}) (?=[A-Z])", text):
        number = m.group(1)
        found = re.compile(rf"(\d{{1,2}}) ([A-Z][^\d]*?)(?: (\d{{1,4}}))? (?={number}\.1(?![\d.]))").match(text, m.start())
        if found and found.group(1) == number:
            starts.append((m.start(), found))
    if len(starts) < 2:
        return [line]
    lines = []
    for index, (position, found) in enumerate(starts):
        folio = found.group(3)
        if folio is None:
            before = re.findall(r"(?<![\d.])(\d{1,4})(?![\d.])", text[: position])
            folio = before[-1] if before else None
        if folio is None:
            continue
        lines.append(f"{found.group(1)} {found.group(2).strip()} {folio}")
    return lines or [line]


def parse_printed_toc(markdown_text: str) -> list[ChapterEntry]:
    """
    Extracts chapter-level (title, physical_page, folio_page) entries from
    a book's own rendered table of contents. Scans every line rather than
    trying to detect a TOC "region" -- the chapter-level match itself
    (Chapter N prefix, bare N. prefix, or a preceding standalone Chapter N
    marker line) is specific enough not to false-positive on body prose,
    and this also means a TOC split across multiple separate markdown
    tables (observed in Rudin, due to a page break mid-TOC) is handled
    without any special-casing. Subsection-level entries and non-chapter
    front-matter entries (Preface, Acknowledgments, ...) are silently
    skipped, not raised on -- confirmed necessary by a garbled OCR line
    observed in Axler's own subsection entries.
    """
    chapters: list[ChapterEntry] = []
    pending_chapter_num: str | None = None

    toc_lines = [piece for raw in markdown_text.splitlines()
                 for piece in split_collapsed_toc_line(_cells_from_markdown_line(raw) or raw)]
    for raw_line in toc_lines:
        joined = _cells_from_markdown_line(raw_line)
        if not joined:
            continue
        text, physical_page = _strip_markdown_inline(joined)
        if not text:
            continue

        standalone = _STANDALONE_CHAPTER_MARKER_RE.match(text)
        if standalone:
            pending_chapter_num = standalone.group(1)
            continue

        chapter_num, remainder = None, text
        m = _CHAPTER_WORD_NUM_RE.match(text)
        if m:
            chapter_num = m.group(1)
            remainder = _CHAPTER_WORD_RE.match(text).group(1)
        else:
            m = _BARE_CHAPTER_NUM_RE.match(text)
            if m:
                chapter_num, remainder = m.group(1), m.group(2)
            elif pending_chapter_num is not None:
                chapter_num, remainder = pending_chapter_num, text

        pending_chapter_num = None  # consumed either way -- one shot

        if chapter_num is None:
            continue

        tokens = remainder.rsplit(None, 1)
        if len(tokens) != 2:
            continue
        title_text, last_token = tokens
        folio_page, folio_is_roman, folio_raw = _parse_folio_token(last_token)
        if folio_page is None:
            continue
        if folio_is_roman:
            # A roman-numeral folio can never belong to a real numbered
            # chapter -- in these books, roman numerals paginate the
            # front matter exclusively, while chapters live in the
            # arabic-paginated body (the same assumption already made by
            # compute_folio_offset). A line that otherwise pattern-
            # matched as "Chapter N ... <folio>" but carries a roman
            # folio is frontmatter bleed (e.g. a stray leading digit from
            # table-cell misalignment, the same OCR mechanism as the
            # "1 = 2" case below) masquerading as a chapter, not a real
            # one -- confirmed from a spurious Hammack front-matter entry
            # (TODO-0067).
            continue

        title_text = title_text.strip(" .")
        if not title_text or not any(ch.isalnum() for ch in title_text):
            # A real chapter title always has at least one letter/digit --
            # pure punctuation (e.g. "=") is a table/formatting artifact
            # that happened to sit before a folio-shaped token, not a title.
            continue

        chapters.append(
            ChapterEntry(
                title=title_text,
                physical_page=physical_page,
                folio_page=folio_page,
                folio_is_roman=folio_is_roman,
                folio_raw=folio_raw,
            )
        )

    return chapters


def detect_printed_folio(page_text: str) -> tuple[int, bool, str] | None:
    """
    Given the markdown slice for one physical page, checks the first and
    last non-empty lines for something that looks like a printed page
    number (arabic or roman, <=4 chars) -- last line checked first, since
    footers are more common than headers for page numbers in textbooks.
    Returns (folio_page, is_roman, raw_token), or None if neither line
    qualifies (expected for pages that don't print a folio at all, or
    where it wasn't OCR'd cleanly).
    """
    lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
    if not lines:
        return None
    for candidate in (lines[-1], lines[0]):
        if len(candidate) > 4:
            continue
        folio_page, is_roman, raw = _parse_folio_token(candidate)
        if folio_page is not None:
            return folio_page, is_roman, raw
    return None


def _normalize_title(title: str) -> str:
    t = title.lower()
    t = re.sub(r"^chapter\s+\d+[.:]?\s*", "", t)
    t = re.sub(r"[^\w\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def match_chapter_titles(
    a: list[ChapterEntry], b: list[ChapterEntry]
) -> list[tuple[ChapterEntry, ChapterEntry]]:
    """
    Fuzzy-matches titles between two chapter lists (e.g. outline-sourced
    physical pages vs. TOC-parsed folio numbers). Returns matched pairs
    only; unmatched entries on either side are dropped silently.
    """
    pairs = []
    used_b: set[int] = set()
    for entry_a in a:
        norm_a = _normalize_title(entry_a.title)
        best_idx, best_ratio = None, 0.0
        for idx, entry_b in enumerate(b):
            if idx in used_b:
                continue
            ratio = difflib.SequenceMatcher(None, norm_a, _normalize_title(entry_b.title)).ratio()
            if ratio > best_ratio:
                best_ratio, best_idx = ratio, idx
        if best_idx is not None and best_ratio > 0.8:
            pairs.append((entry_a, b[best_idx]))
            used_b.add(best_idx)
    return pairs


def _consensus_offset(samples: list[int]) -> int | None:
    """
    Given candidate offset samples (however they were derived), returns
    the consensus value if a majority agree within +/-1; otherwise
    returns None. Shared by compute_folio_offset (title-matched samples)
    and bootstrap_chapter_index_from_front_matter (folio-value-matched
    samples) -- same statistical bar for trusting an offset either way,
    since a lone coincidental match is exactly as risky in both callers.
    """
    if len(samples) < 2:
        return None
    counts = Counter(samples)
    consensus_offset, _ = counts.most_common(1)[0]
    agreeing = sum(c for value, c in counts.items() if abs(value - consensus_offset) <= 1)
    if agreeing < max(2, len(samples) // 2 + 1):
        return None
    return consensus_offset


def compute_folio_offset(
    outline_chapters: list[ChapterEntry], toc_chapters: list[ChapterEntry]
) -> int | None:
    """
    Computes physical_page - folio_page from title-matched pairs (roman
    folios excluded -- they aren't part of the book's linear arabic
    sequence). Returns the consensus offset if a majority of samples agree
    within +/-1; otherwise logs a WARNING with the disagreement and returns
    None -- callers must treat None as "don't tag folio numbers," not 0.
    """
    samples = []
    for entry_a, entry_b in match_chapter_titles(outline_chapters, toc_chapters):
        physical = entry_a.physical_page if entry_a.physical_page is not None else entry_b.physical_page
        folio = entry_b.folio_page if entry_b.folio_page is not None else entry_a.folio_page
        is_roman = entry_a.folio_is_roman or entry_b.folio_is_roman
        if physical is not None and folio is not None and not is_roman:
            samples.append(physical - folio)

    offset = _consensus_offset(samples)
    if offset is None:
        if len(samples) < 2:
            _logger.warning(
                "Not enough matched chapter samples to compute a folio offset (%d found, need >=2).",
                len(samples),
            )
        else:
            _logger.warning(
                "Folio offset samples disagree: %s -- not tagging folio numbers for this book.",
                dict(Counter(samples)),
            )
    return offset


def resolve_chapters_from_outline_and_toc(
    outline_entries: list[ChapterEntry], toc_chapters: list[ChapterEntry]
) -> tuple[list[ChapterEntry], int | None]:
    """
    Fuzzy-matches outline entries (at any depth -- see
    get_all_outline_entries) against the printed TOC's chapters, keeping
    only entries that plausibly correspond to the same real chapter. This
    is what makes a PDF outline organized at the Part level still work:
    Part titles ("I Fundamentals") and front-matter entries ("Preface")
    won't match anything in toc_chapters (which only ever contains real
    numbered chapters) and fall away, while nested chapter-level entries
    do match.

    Returns (resolved_chapters, folio_offset). Each resolved chapter's
    physical_page comes directly from its matched outline entry (exact,
    not derived from any offset) and its folio_page from the matched TOC
    entry -- so resolved_chapters stays usable for chunking even when
    folio_offset comes back None (too few matched pairs, or their implied
    offsets disagree; same consensus bar compute_folio_offset uses).
    Sorted by physical_page.
    """
    pairs = match_chapter_titles(outline_entries, toc_chapters)
    resolved = [
        ChapterEntry(
            title=outline_entry.title,
            physical_page=outline_entry.physical_page,
            folio_page=toc_entry.folio_page,
            folio_is_roman=toc_entry.folio_is_roman,
            folio_raw=toc_entry.folio_raw,
        )
        for outline_entry, toc_entry in pairs
        if outline_entry.physical_page is not None and toc_entry.folio_page is not None
    ]
    resolved.sort(key=lambda c: c.physical_page)
    offset = compute_folio_offset(outline_entries, toc_chapters)
    return resolved, offset


_PAGE_MARKER_RE = re.compile(r"<!-- page (\d+) -->")


def _find_folio_anchor_samples(front_matter_text: str, toc_chapters: list[ChapterEntry]) -> list[int]:
    """
    Scans every page in front_matter_text for its own printed folio number,
    then returns an offset sample (physical_page - folio_page) for every
    toc_chapters entry whose folio matches some scanned page's detected
    folio. Tries every TOC chapter, not just the first -- a chapter's
    opening page commonly suppresses its own printed folio number (a
    standard typesetting convention), so anchoring on one specific chapter
    is fragile; anchoring on whichever chapters happen to print normally
    is not.
    """
    boundaries = [(m.start(), int(m.group(1))) for m in _PAGE_MARKER_RE.finditer(front_matter_text)]
    if not boundaries:
        return []

    detected_folios: dict[int, int] = {}
    for idx, (start, physical_page) in enumerate(boundaries):
        end = boundaries[idx + 1][0] if idx + 1 < len(boundaries) else len(front_matter_text)
        detected = detect_printed_folio(front_matter_text[start:end])
        if detected is not None and not detected[1]:  # arabic only -- roman folios aren't part of the linear sequence
            detected_folios[detected[0]] = physical_page

    samples = []
    for entry in toc_chapters:
        if entry.folio_is_roman or entry.folio_page is None:
            continue
        physical_page = detected_folios.get(entry.folio_page)
        if physical_page is not None:
            samples.append(physical_page - entry.folio_page)
    return samples


def bootstrap_chapter_index_from_front_matter(
    front_matter_text: str,
) -> tuple[list[ChapterEntry], int | None]:
    """
    Used when there's no embedded PDF outline. Given the already-converted,
    already-page-tagged markdown of the front-matter chunk: parses its own
    printed TOC, then anchors it to physical pages by scanning every page
    in the front matter for its own printed folio number and matching
    against any TOC chapter's folio (not just the first -- see
    _find_folio_anchor_samples), requiring the same majority consensus
    compute_folio_offset uses elsewhere before trusting the result. Once a
    confident offset is found, every TOC entry's physical page follows by
    arithmetic (physical = folio + offset), including chapters whose own
    page never contributed a sample.
    """
    toc_chapters = parse_printed_toc(front_matter_text)
    if not toc_chapters:
        _logger.warning("No parseable table of contents found in front matter; falling back to no chapter awareness.")
        return [], None

    samples = _find_folio_anchor_samples(front_matter_text, toc_chapters)
    offset = _consensus_offset(samples)
    if offset is None:
        _logger.warning(
            "Could not confidently anchor the printed TOC to physical pages (%d folio "
            "match(es) found, need >=2 in agreement); falling back to no chapter awareness.",
            len(samples),
        )
        return [], None

    resolved = [
        ChapterEntry(
            title=entry.title,
            physical_page=entry.folio_page + offset,
            folio_page=entry.folio_page,
            folio_is_roman=False,
            folio_raw=entry.folio_raw,
        )
        for entry in toc_chapters
        if not entry.folio_is_roman and entry.folio_page is not None
    ]
    return resolved, offset


def pack_chapters_into_chunks(
    chapters: list[ChapterEntry], start_page: int, total_pages: int, max_chunk_size: int
) -> list[tuple[int, int]]:
    """
    Greedily accumulates consecutive chapters (by physical_page) starting
    at start_page into chunks no larger than max_chunk_size, never
    splitting a chapter. A span that would still exceed max_chunk_size on
    its own (an oversized single chapter, or simply no chapter data in that
    range) falls back to a plain max_chunk_size cut -- the caller
    (convert_textbook.py's compute_chunk_boundaries) is responsible for
    refining any such cut with a live Marker safety probe, which this pure
    function deliberately has no access to.
    """
    known = sorted(
        {c.physical_page for c in chapters if c.physical_page is not None and start_page <= c.physical_page < total_pages}
    )
    boundaries = known + [total_pages]

    chunks: list[tuple[int, int]] = []
    current_start = start_page
    i = 0
    while current_start < total_pages:
        while i < len(boundaries) and boundaries[i] <= current_start:
            i += 1
        next_cut = current_start
        while i < len(boundaries) and boundaries[i] - current_start <= max_chunk_size:
            next_cut = boundaries[i]
            i += 1
        if next_cut == current_start:
            fallback_limit = boundaries[i] if i < len(boundaries) else total_pages
            next_cut = min(current_start + max_chunk_size, fallback_limit)
        chunks.append((current_start, next_cut))
        current_start = next_cut
    return chunks


_PAGE_AND_FOLIO_RE = re.compile(r"<!-- page (\d+) -->(?:<!-- folio (\d+) -->)?")


def map_folios_to_physical_pages(markdown_text: str) -> dict[int, int]:
    """
    Scans every page tag page_markers.py's remap_page_markers() already
    burns into the final, fully-converted book markdown (`<!-- page N
    -->`, optionally immediately followed by `<!-- folio F -->` when a
    folio offset was found during conversion -- see page_markers.py's own
    _folio_tag) and returns {folio_page: physical_page} for every page
    carrying both. A book whose conversion run never found a confident
    folio offset has no folio tags anywhere in its output and this
    returns {} -- callers must treat that the same as "no chapter
    boundaries available," not guess one from folio_page alone.

    This is the final-markdown counterpart to
    bootstrap_chapter_index_from_front_matter: that function derives a
    folio offset by OCR-scanning raw front-matter text for printed page
    numbers, for use *during* conversion, before any folio tag exists
    yet. Once a book has already been converted, any offset it found is
    already burned into every page's own tag -- confirmed against real
    converted output (Axler's Linear Algebra Done Right): re-running
    bootstrap_chapter_index_from_front_matter's OCR-based scan against
    the whole already-converted book finds zero printed-folio matches
    (an arbitrary body page rarely prints an isolated, cleanly-OCR'd page
    number the way a front-matter page does), while this tag-based
    lookup resolves every one of its real chapters correctly from the
    same file.
    """
    mapping: dict[int, int] = {}
    for m in _PAGE_AND_FOLIO_RE.finditer(markdown_text):
        if m.group(2) is not None:
            mapping.setdefault(int(m.group(2)), int(m.group(1)))
    return mapping


def resolve_probe_boundaries(packed, front_matter_end, total_pages, known_chapter_pages, probe_fn):
    """
    Walks `packed` (a contiguous partition from pack_chapters_into_chunks)
    and calls probe_fn(end, hard_limit) -> refined_end for any cut that
    isn't already a known chapter boundary or total_pages, carrying a
    cursor so each chunk's start reflects where the previous chunk
    actually ended after any shift -- never a stale, pre-shift value from
    `packed`. Returns the final boundaries list, always: contiguous,
    starting at front_matter_end (or 0), ending at total_pages.

    A shift can swallow one or more of `packed`'s subsequent cuts
    entirely -- any such cut (end <= cursor) is skipped rather than
    turned into a zero-length or overlapping chunk. `hard_limit_page`
    passed to probe_fn is capped at the next already-known chapter page
    past `end` (or total_pages if there is none), so a probe-shifted cut
    can never swallow an entire chapter start.
    """
    sorted_known = sorted(known_chapter_pages)
    boundaries = [(0, front_matter_end)] if front_matter_end > 0 else []
    cursor = front_matter_end
    for _, end in packed:
        if end <= cursor:
            continue  # this span was fully swallowed by a previous shift
        if end == total_pages or end in known_chapter_pages:
            refined_end = end
        else:
            hard_limit = next((p for p in sorted_known if p > end), total_pages)
            refined_end = probe_fn(end, hard_limit)
        boundaries.append((cursor, refined_end))
        cursor = refined_end
    return boundaries
