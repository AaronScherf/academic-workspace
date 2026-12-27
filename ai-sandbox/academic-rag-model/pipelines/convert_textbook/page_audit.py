"""
page_audit.py
Finds pages of a converted textbook that carry no content, and tells apart
pages that are blank in the source from pages that failed to convert.

Needed because a conversion failure is not always an exception: when surya's
inference server dies, surya logs "Inference error" and returns an empty
result, so Marker renders the page successfully with nothing on it.

Run on a finished conversion:
    python -m pipelines.convert_textbook.page_audit <book.md> [--pdf source.pdf] [--figures]

--figures (needs --pdf) also lists numbered figure captions in the source's text
layer whose page has no image link in the output. This is a first-pass filter,
not a verdict: tabular figures can legitimately sit inline, and a scan has no
text layer, so its captions cannot be read (use the page images, or a
subscription agent, for those).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys

from pypdf import PdfReader, PdfWriter

# Written under the tag of a page that has content in the source but converted
# to nothing, so the gap is visible in the output and still counted as empty.
UNCONVERTED_FLAG = "<!-- conversion-empty: source page has content that did not convert -->"

_PAGE_TAG_RE = re.compile(r"<!-- page (\d+) -->")
# HTML comments (page/folio tags, the flag above), anchor spans, and Marker's
# own "{N}----" page separators are scaffolding, not page content.
_NON_CONTENT_RE = re.compile(r"<!--.*?-->|<span[^>]*>\s*</span>|\{\d+\}-{48}", re.DOTALL)

# "Figure 3.G.1", "FIGURE 2.4", "Fig. 5-2" and the appendix style "Figure A1. 3." at the
# start of a line. Spaces inside the label are removed before comparing.
_FIGURE_CAPTION_RE = re.compile(
    r"^\s*(?:Figure|FIGURE|Fig\.|Diagram)\s+([A-Z]?\d+(?:\s?\.\s?\d+|\.[A-Za-z]\b\d*|-[0-9A-Za-z]+)*)"
    # The label must end here (no backing off to "3" in "3.25"), and a verb next means a sentence
    # that refers to a figure ("Figure 3.25 shows this frontier"), not a caption.
    r"(?!\s?\.\s?[0-9]|[0-9]|[A-Za-z])"
    r"(?!\s+(?:shows?|illustrates?|portrays?|depicts?|displays?|presents?|plots?|gives?|summari[sz]es?"
    r"|contains?|reveals?|suggests?|indicates?|demonstrates?|is|are|was|were|can|will|may|has|have|also"
    r"|above|below|and|or|to)\b)",
    re.MULTILINE,
)
_IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")

# A page is blank when almost none of it is dark, ignoring the outer margin
# where scans carry gutter shadows and edge noise.
_MARGIN_FRACTION = 0.08
_DARK_LEVEL = 160
_BLANK_DARK_FRACTION = 0.002


def _split_pages(markdown: str) -> tuple[str, dict[int, str]]:
    """Splits into (text before the first tag, {page: tag + body})."""
    matches = list(_PAGE_TAG_RE.finditer(markdown))
    if not matches:
        return markdown, {}
    pages: dict[int, str] = {}
    ends = [m.start() for m in matches[1:]] + [len(markdown)]
    for match, end in zip(matches, ends):
        page = int(match.group(1))
        pages[page] = pages.get(page, "") + markdown[match.start():end]
    return markdown[:matches[0].start()], pages


def has_content(segment: str) -> bool:
    return bool(_NON_CONTENT_RE.sub("", segment).strip())


def empty_pages(markdown: str, start_page: int, end_page: int) -> list[int]:
    """Pages in [start_page, end_page) with no content, or no page tag at all."""
    _, pages = _split_pages(markdown)
    return [p for p in range(start_page, end_page) if not has_content(pages.get(p, ""))]


def replace_page(markdown: str, page: int, segment: str) -> str:
    """Returns markdown with page's tag and body replaced by segment."""
    preamble, pages = _split_pages(markdown)
    pages[page] = segment
    parts = [preamble] + [pages[p] for p in sorted(pages)]
    return "\n\n".join(part.strip("\n") for part in parts if part.strip())


def format_runs(pages: list[int]) -> str:
    runs: list[list[int]] = []
    for page in sorted(pages):
        if runs and page == runs[-1][1] + 1:
            runs[-1][1] = page
        else:
            runs.append([page, page])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs) or "none"


def figure_gaps(markdown: str, page_texts: list[str], first: int = 0, last: int | None = None,
                drawn: dict[int, set[str]] | None = None) -> dict:
    """
    Numbered captions found in the source page texts versus image links in the
    converted pages. page_texts[i] is the text layer of PDF page i.
    Returns {"captions": n, "missing": [(page, label)], "partial": [(page, captions, images)]}:
    missing = a captioned page whose output has no image link at all;
    partial = a page with more captions than image links (a figure or panel may be lost,
    or a figure may have been merged; look at the page).
    Only pages first..last-1 are checked (a --page-range conversion covers a window).
    drawn (from recover_figures.drawn_figure_labels) keeps only captions that have a figure next to
    them on the source page, which drops sentences that merely mention a figure.
    """
    _, pages = _split_pages(markdown)
    per_page: dict[int, list[str]] = {}
    for index, text in enumerate(page_texts):
        if index < first or (last is not None and index >= last):
            continue
        for match in _FIGURE_CAPTION_RE.finditer(text or ""):
            label = re.sub(r"\s", "", match.group(1))
            if drawn is not None and label not in drawn.get(index, ()):
                continue
            if label not in per_page.setdefault(index, []):
                per_page[index].append(label)
    missing, partial = [], []
    for index, labels in per_page.items():
        images = len(_IMAGE_LINK_RE.findall(pages.get(index, "")))
        if images == 0:
            missing.extend((index, label) for label in labels)
        elif images < len(labels):
            partial.append((index, len(labels), images))
    return {"captions": sum(len(v) for v in per_page.values()), "missing": missing, "partial": partial}


def source_page_texts(pdf_path: str) -> list[str]:
    """Text layer of every page. PyMuPDF reads captions in the right order far more often than pypdf
    (91% against 100% of the known-missing Jehle and Reny diagram pages), so it is preferred."""
    try:
        import pymupdf

        with pymupdf.open(pdf_path) as document:
            return [page.get_text() for page in document]
    except ImportError:
        pass
    texts = []
    for page in PdfReader(pdf_path).pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            texts.append("")
    return texts


def is_blank_page(reader: PdfReader, page_index: int) -> bool:
    """
    True when the rendered source page has essentially no ink. Any failure to
    render counts as not blank, so an unreadable page is never waved through.
    """
    try:
        import pypdfium2

        writer = PdfWriter()
        writer.add_page(reader.pages[page_index])
        buf = io.BytesIO()
        writer.write(buf)
        document = pypdfium2.PdfDocument(buf.getvalue())
        try:
            image = document[0].render(scale=1.0).to_pil().convert("L")
        finally:
            document.close()
        width, height = image.size
        dx, dy = int(width * _MARGIN_FRACTION), int(height * _MARGIN_FRACTION)
        histogram = image.crop((dx, dy, width - dx, height - dy)).histogram()
        return sum(histogram[:_DARK_LEVEL]) / sum(histogram) < _BLANK_DARK_FRACTION
    except Exception as render_err:
        print(f"WARNING: could not check whether page {page_index} is blank ({render_err}).")
        return False


def _page_window(markdown_path: str, markdown: str) -> tuple[int, int]:
    """[first, end) of the pages this conversion covers; a --page-range run covers only part of the book."""
    run_config = os.path.join(os.path.dirname(os.path.abspath(markdown_path)), "run_config.json")
    if os.path.exists(run_config):
        with open(run_config, "r", encoding="utf-8") as f:
            config = json.load(f)
        if config.get("page_range"):
            return config["page_range"][0], config["page_range"][1] + 1
        return 0, max(end for _, end in config["boundaries"])
    return 0, max((int(n) for n in _PAGE_TAG_RE.findall(markdown)), default=-1) + 1


def _total_pages(markdown_path: str, markdown: str) -> int:
    return _page_window(markdown_path, markdown)[1]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Report empty-page runs in a converted textbook.")
    parser.add_argument("markdown", help="The conversion's .md (or .rag.md) file")
    parser.add_argument("--pdf", help="Source PDF; separates source-blank pages from unexplained ones")
    parser.add_argument("--figures", action="store_true",
                        help="Also list numbered figure captions whose page has no image link (needs --pdf)")
    args = parser.parse_args(argv)
    if args.figures and not args.pdf:
        parser.error("--figures needs --pdf")

    with open(args.markdown, "r", encoding="utf-8") as f:
        markdown = f.read()
    first, total = _page_window(args.markdown, markdown)
    empty = empty_pages(markdown, first, total)
    window = f"{total - first}" if first == 0 else f"{total - first} (indices {first}-{total - 1})"
    print(f"{os.path.basename(args.markdown)}: {len(empty)} of {window} pages empty (0-based PDF page numbers)")
    if not args.pdf:
        print(f"  empty: {format_runs(empty)}")
        return 1 if empty else 0

    try:
        reader = PdfReader(args.pdf)
    except Exception as open_err:
        # Damaged xref (e.g. Bewley): audit against a pypdfium2 rewrite, as the converter does.
        import tempfile
        import pypdfium2 as pdfium
        repaired = os.path.join(tempfile.mkdtemp(), "repaired.pdf")
        src, dst = pdfium.PdfDocument(args.pdf), pdfium.PdfDocument.new()
        dst.import_pages(src)
        dst.save(repaired)
        print(f"  NOTE: pypdf could not open the source ({type(open_err).__name__}); using a repaired copy")
        reader = PdfReader(repaired)
    blank = [p for p in empty if is_blank_page(reader, p)]
    unexplained = sorted(set(empty) - set(blank))
    print(f"  blank in source: {format_runs(blank)}")
    print(f"  UNEXPLAINED ({len(unexplained)}): {format_runs(unexplained)}")
    if args.figures:
        texts = source_page_texts(args.pdf)
        in_window = texts[first:total]
        text_pages = sum(1 for t in in_window if len(t.strip()) > 100)
        try:
            from pipelines.convert_textbook.recover_figures import drawn_figure_labels
            drawn = drawn_figure_labels(args.pdf, first, total)
        except ImportError:
            drawn = None  # no PyMuPDF: text-only check
        gaps = figure_gaps(markdown, texts, first, total, drawn)
        print(f"  figures: {gaps['captions']} numbered captions in the source text layer "
              f"({text_pages}/{len(in_window)} pages have text); {len(gaps['missing'])} on pages with no image link, "
              f"{len(gaps['partial'])} pages with fewer images than captions")
        if text_pages < len(in_window) * 0.5:
            print("  NOTE: mostly a scan, so captions cannot be read; this check is not meaningful here")
        if gaps["missing"]:
            print("  figures REVIEW, no image link: " + ", ".join(f"p{p}:{l}" for p, l in gaps["missing"]))
        if gaps["partial"]:
            print("  figures REVIEW, fewer images than captions: "
                  + ", ".join(f"p{p}:{c}cap/{i}img" for p, c, i in gaps["partial"]))
    return 1 if unexplained else 0


if __name__ == "__main__":
    sys.exit(main())
