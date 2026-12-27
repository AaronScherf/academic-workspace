"""
Recover figures that Marker did not extract.

Marker crops only the figures its layout model detects. Diagrams drawn as vector
graphics are often missed: the caption and stray axis labels survive as text but
no image link is written (page_audit --figures lists these pages). This step finds
each such caption on the source page, takes the vector drawing (or raster image)
cluster next to it as the figure's bounding box, renders that crop to images/
and inserts an image link beside the caption in the markdown.

It never edits the book in place: it writes a new markdown file, the crops and
an HTML report that shows the source page (crop outlined in red) beside each crop.

Usage (from academic-rag-model/):
    python -m pipelines.convert_textbook.recover_figures BOOK.md --pdf SOURCE.pdf --out-dir DIR
"""
from __future__ import annotations

import argparse
import base64
import html
import os
import re
import sys

from pipelines.convert_textbook.page_audit import (
    _FIGURE_CAPTION_RE,
    _PAGE_TAG_RE,
    figure_gaps,
    source_page_texts,
)

CROP_DPI = 150
PAGE_PREVIEW_DPI = 60
CLUSTER_GAP = 8.0          # drawings closer than this (points) belong to one figure
MAX_CAPTION_GAP = 140.0    # a figure farther than this from its caption is not its figure
MIN_FIGURE_SIDE = 30.0
MAX_CAPTION_CHARS = 220    # a longer block is a paragraph, not a caption
LABEL_PAD = 14.0           # text blocks this close to the drawing are axis labels
CROP_PAD = 5.0
HEADER_FRACTION = 0.11     # nothing above this fraction of the page height is a figure


def _label(text: str) -> str | None:
    match = _FIGURE_CAPTION_RE.search(text or "")
    return re.sub(r"\s", "", match.group(1)) if match else None


def _starts_with_caption(text: str) -> str | None:
    """Label when the block itself begins with the caption (not a paragraph with a line that does)."""
    match = _FIGURE_CAPTION_RE.match(text or "")
    return re.sub(r"\s", "", match.group(1)) if match else None


def _cluster(rects, gap=CLUSTER_GAP):
    """Merges rectangles that touch or lie within gap of each other."""
    import pymupdf

    # Lines and ticks are zero-width or zero-height rectangles, which PyMuPDF never intersects with
    # anything; pad them by half a point so they merge with their neighbours.
    clusters = [[pymupdf.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5), 1] for r in rects]
    changed = True
    while changed:
        changed = False
        out = []
        for rect, count in clusters:
            grown = pymupdf.Rect(rect.x0 - gap, rect.y0 - gap, rect.x1 + gap, rect.y1 + gap)
            for item in out:
                if grown.intersects(item[0]):
                    item[0] |= rect
                    item[1] += count
                    changed = True
                    break
            else:
                out.append([pymupdf.Rect(rect), count])
        clusters = out
    return clusters


def figure_clusters(page):
    """Candidate figure boxes on a page: vector-drawing and embedded-image clusters."""
    import pymupdf

    height, width = page.rect.height, page.rect.width
    body = pymupdf.Rect(page.rect.x0, HEADER_FRACTION * height, page.rect.x1, 0.94 * height)
    rects = []
    for drawing in page.get_drawings():
        r = drawing["rect"]
        if r.is_empty and r.width < 0.5 and r.height < 0.5:
            continue
        if r.width > 0.9 * width and r.height > 0.5 * height:
            continue                      # page-sized background or clip rectangle
        thin = r.height < 2.5 or r.width < 2.5
        if thin and (r.width > 0.7 * width or r.height > 0.7 * height):
            continue                      # page rules, running headers and footers
        r = r & body                          # header (rule, chapter box) and footer zones are cut off
        if r.is_empty and r.width < 0.5 and r.height < 0.5 or r.y1 < body.y0 or r.y0 > body.y1:
            continue
        rects.append(r)
    try:
        for info in page.get_image_info():
            r = pymupdf.Rect(info["bbox"])
            if r.width > 0.9 * width and r.height > 0.9 * height:
                continue                  # the page's own background scan
            if r.width > 8 and r.height > 8:
                rects.append(r)
    except Exception:
        pass
    found = []
    for rect, count in _cluster(rects):
        boxy = rect.width >= MIN_FIGURE_SIDE and rect.height >= MIN_FIGURE_SIDE
        line_figure = max(rect.width, rect.height) >= 80 and count >= 4   # a number line with its ticks
        if boxy or line_figure:
            found.append((rect, count))
    return found


def caption_blocks(page):
    """[(label, rect, text)] for every text block on the page that starts a numbered caption."""
    import pymupdf

    result = []
    for block in page.get_text("blocks"):
        if block[6] != 0:
            continue
        label = _starts_with_caption(block[4])
        if label:
            result.append((label, pymupdf.Rect(block[:4]), block[4].strip()))
    return result


def _add_labels(page, box, caption_rect):
    """Grows box to take in short text blocks (axis labels, point names) that touch it."""
    import pymupdf

    top, bottom = HEADER_FRACTION * page.rect.height, 0.94 * page.rect.height
    blocks = [pymupdf.Rect(b[:4]) for b in page.get_text("blocks")
              if b[6] == 0 and len(b[4].strip()) < 60 and not _label(b[4]) and b[1] >= top - 2 and b[3] <= bottom + 2]
    for _ in range(2):
        reach = pymupdf.Rect(box.x0 - LABEL_PAD, box.y0 - LABEL_PAD, box.x1 + LABEL_PAD, box.y1 + LABEL_PAD)
        for rect in blocks:
            if rect.intersects(reach) and not rect.intersects(caption_rect):
                box |= rect
    return box


def _is_prose(page, block) -> bool:
    """A paragraph: long and wide. Labels inside a figure are short or narrow, even when long."""
    return len(block[4].strip()) > 80 and (block[2] - block[0]) > 0.55 * page.rect.width


def _text_free_gap(page, caption_rect):
    """Fallback: the empty band above the caption, below the nearest long text block."""
    import pymupdf

    top = page.rect.height * HEADER_FRACTION
    for block in page.get_text("blocks"):
        # A paragraph or the previous caption bounds the band; short blocks (labels under a row of
        # dots, axis names) belong to the figure and do not.
        text = block[4].strip()
        if block[6] == 0 and block[3] <= caption_rect.y0 - 1 and (_is_prose(page, block) or _label(text)):
            top = max(top, block[3])
    if caption_rect.y0 - top >= 60:
        return pymupdf.Rect(page.rect.x0 + 36, top + 2, page.rect.x1 - 36, caption_rect.y0 - 2)
    return None


def _has_background_scan(page) -> bool:
    """A page-sized image under the text: the page is a scan, and parts of a figure may be baked into it."""
    try:
        return any(i["bbox"][2] - i["bbox"][0] > 0.9 * page.rect.width and i["bbox"][3] - i["bbox"][1] > 0.9 * page.rect.height
                   for i in page.get_image_info())
    except Exception:
        return False


def _barriers(page):
    """Blocks that end a figure's region: paragraphs and other captions, as (y0, y1) spans."""
    spans = []
    for block in page.get_text("blocks"):
        if block[6] == 0 and (_is_prose(page, block) or _starts_with_caption(block[4])):
            spans.append((block[1], block[3]))
    return spans


def locate_figures(page):
    """
    [{label, box, method, caption_rect, above}] for the numbered captions on this page.

    A figure may be several images or drawings (two panels, a 2x2 grid, panels far apart). Once the
    nearest cluster is found, every unused cluster between the caption and the next paragraph or
    caption on that side belongs to the same figure and is merged into one box.
    """
    import pymupdf

    captions = sorted(caption_blocks(page), key=lambda c: c[1].y0)
    clusters = figure_clusters(page)
    barriers = _barriers(page)
    height = page.rect.height
    used: set[int] = set()
    located = []
    for label, caption_rect, caption_text in captions:
        best = None
        for index, (rect, _) in enumerate(clusters):
            if index in used:
                continue
            if rect.y1 <= caption_rect.y0 + 6:
                gap, above = caption_rect.y0 - rect.y1, True
            elif rect.y0 >= caption_rect.y1 - 6:
                gap, above = rect.y0 - caption_rect.y1, False
            else:
                continue
            if gap > MAX_CAPTION_GAP:
                continue
            key = (gap + (0 if above else 25), index)
            if best is None or key < best[0]:
                best = (key, index, rect, above)
        if best:
            _, seed_index, seed, above = best
            if above:
                lo = max([y1 for y0, y1 in barriers if y1 <= seed.y0 + 2 and y1 <= caption_rect.y0 - 1
                          and (y0, y1) != (caption_rect.y0, caption_rect.y1)] + [HEADER_FRACTION * height])
                hi = caption_rect.y0
            else:
                lo = caption_rect.y1
                hi = min([y0 for y0, y1 in barriers if y0 >= seed.y1 - 2 and y0 >= caption_rect.y1 + 1]
                         + [0.94 * height])
            merged = pymupdf.Rect(seed)
            used.add(seed_index)
            for index, (rect, _) in enumerate(clusters):
                if index in used:
                    continue
                if lo - 2 <= (rect.y0 + rect.y1) / 2 <= hi + 2:
                    merged |= rect
                    used.add(index)
            padless = False
            if above and _has_background_scan(page):
                # Only some of the figure may be a separate image; the rest is in the scan. Take
                # the whole blank band between the paragraph above and the caption.
                band = _text_free_gap(page, caption_rect)
                if band:
                    merged |= band
                    padless = True
            box = _add_labels(page, merged, caption_rect)
            located.append({"label": label, "box": box, "method": "drawing cluster",
                            "caption_rect": caption_rect, "above": above, "padless": padless})
            continue
        gap_box = _text_free_gap(page, caption_rect) if len(caption_text) < MAX_CAPTION_CHARS else None
        if gap_box:
            located.append({"label": label, "box": gap_box, "method": "fallback: blank band above caption",
                            "caption_rect": caption_rect, "above": True})
        else:
            # No drawing next to it and no clean band: a sentence that mentions the figure, or a
            # caption whose figure is on the neighbouring page (see adjacent_page_figure).
            located.append({"label": label, "box": None, "method": "unresolved: no figure next to this text",
                            "caption_rect": caption_rect, "above": True, "caption_text": caption_text})
    return located


def pymupdf_rect(rect):
    import pymupdf

    return pymupdf.Rect(rect)


def unclaimed_clusters(page):
    """Clusters on this page that no caption on the page claims (a figure whose caption is elsewhere)."""
    claimed = [item["box"] for item in locate_figures(page) if item["box"] is not None]
    leftover = []
    for rect, _ in figure_clusters(page):
        if not any(rect.intersects(box) for box in claimed):
            leftover.append(rect)
    if not leftover and not claimed and len(page.get_text().strip()) < 40 and _has_background_scan(page):
        leftover.append(pymupdf_rect(page.rect))   # a figure page: just a page-sized image, no text
    return leftover


def adjacent_page_figure(document, page_index, caption_rect):
    """
    A caption standing at the very top of its page with no figure beside it belongs to a figure at
    the bottom of the previous page; one at the very bottom, to a figure at the top of the next.
    Returns (source page index, box, above) or None. The neighbouring page must hold a figure that
    has no caption of its own.
    """
    import pymupdf

    page = document[page_index]
    height = page.rect.height
    for neighbour, edge_ok, is_above in ((page_index - 1, caption_rect.y0 < 0.3 * height, True),
                                          (page_index + 1, caption_rect.y1 > 0.7 * height, False)):
        if not edge_ok or neighbour < 0 or neighbour >= len(document):
            continue
        other = document[neighbour]
        leftover = unclaimed_clusters(other)
        if not leftover:
            continue
        box = pymupdf.Rect(leftover[0])
        for rect in leftover[1:]:
            box |= rect
        return neighbour, _add_labels(other, box, pymupdf.Rect(0, 0, 0, 0)), is_above
    return None


def _crop_png(page, box, caption_rect=None, above=True, padless=False):
    import pymupdf

    pad = 0.0 if padless else CROP_PAD
    clip = pymupdf.Rect(box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad) & page.rect
    if caption_rect is not None:
        # never run into the caption text itself (it is already in the markdown)
        if above:
            clip.y1 = min(clip.y1, caption_rect.y0 - 1)
        else:
            clip.y0 = max(clip.y0, caption_rect.y1 + 1)
    return page.get_pixmap(clip=clip, dpi=CROP_DPI), clip


def drawn_figure_labels(pdf_path: str, first: int = 0, last: int | None = None) -> dict[int, set[str]]:
    """
    {page: labels} for the captions that have a figure next to them: a drawing or image
    cluster beside the caption, or a short caption standing over a clean blank band. A line that
    only mentions a figure inside a paragraph has neither, so it is not listed.
    """
    import pymupdf

    result: dict[int, set[str]] = {}
    with pymupdf.open(pdf_path) as document:
        stop = len(document) if last is None else min(last, len(document))
        for index in range(max(first, 0), stop):
            page = document[index]
            if not _label(page.get_text()):
                continue
            labels = {item["label"] for item in locate_figures(page) if item["box"] is not None}
            if labels:
                result[index] = labels
    return result


def _insert_link(page_body: str, label: str, link: str, above: bool) -> tuple[str, bool]:
    """Puts the image link next to the caption line (before it when the figure sits above)."""
    lines = page_body.split("\n")
    for index, line in enumerate(lines):
        if _FIGURE_CAPTION_RE.search(line) and _label(line) == label:
            position = index if above else index + 1
            lines[position:position] = [link, ""] if above else ["", link]
            return "\n".join(lines), True
    return page_body.rstrip("\n") + "\n\n" + link + "\n", False


def recover(markdown: str, pdf_path: str, images_dir: str, link_prefix: str = "", pages=None):
    """
    Returns (new_markdown, records). records[i] has page (0-based), label, method,
    crop (file name), box, above, caption_in_markdown.
    pages limits the work to a set of 0-based page indices.
    """
    import pymupdf

    texts = source_page_texts(pdf_path)
    gaps = figure_gaps(markdown, texts)
    wanted: dict[int, list[str]] = {}
    for page_index, label in gaps["missing"]:
        wanted.setdefault(page_index, []).append(label)
    if pages is not None:
        wanted = {p: v for p, v in wanted.items() if p in pages}

    os.makedirs(images_dir, exist_ok=True)
    document = pymupdf.open(pdf_path)
    records = []
    inserts: dict[int, list[tuple[str, str, bool]]] = {}
    for page_index in sorted(wanted):
        page = document[page_index]
        located = {item["label"]: item for item in locate_figures(page)}
        for label in wanted[page_index]:
            item = located.get(label)
            if item is not None and item["box"] is None:
                adjacent = adjacent_page_figure(document, page_index, item["caption_rect"])
                if adjacent:
                    source, box, above = adjacent
                    pix, clip = _crop_png(document[source], box)
                    name = f"fig_p{page_index + 1}_{re.sub(r'[^0-9A-Za-z.-]', '_', label)}.png"
                    pix.save(os.path.join(images_dir, name))
                    side = "previous" if source < page_index else "next"
                    records.append({"page": page_index, "src_page": source, "label": label,
                                    "method": f"adjacent page ({side})", "crop": name,
                                    "box": tuple(round(v, 1) for v in clip), "above": above,
                                    "caption_in_markdown": True})
                    target = f"{link_prefix}/{name}" if link_prefix else name
                    inserts.setdefault(page_index, []).append((label, f"![Figure {label}]({target})", above))
                    continue
                records.append({"page": page_index, "label": label, "method": item["method"], "crop": None,
                                "box": None, "above": True, "caption_in_markdown": False,
                                "caption_rect": tuple(item["caption_rect"]), "caption_text": item["caption_text"]})
                continue
            if item is None:
                continue          # no caption block on the page: a sentence that mentions the figure
            pix, clip = _crop_png(page, item["box"], item["caption_rect"], item["above"],
                                 padless=item["method"].startswith("fallback") or item.get("padless", False))
            name = f"fig_p{page_index + 1}_{re.sub(r'[^0-9A-Za-z.-]', '_', label)}.png"
            pix.save(os.path.join(images_dir, name))
            records.append({"page": page_index, "label": label, "method": item["method"], "crop": name,
                            "box": tuple(round(v, 1) for v in clip), "above": item["above"],
                            "caption_in_markdown": True})
            target = f"{link_prefix}/{name}" if link_prefix else name
            inserts.setdefault(page_index, []).append((label, f"![Figure {label}]({target})", item["above"]))

    matches = list(_PAGE_TAG_RE.finditer(markdown))
    page_numbers = [int(m.group(1)) for m in matches]
    ends = [m.start() for m in matches[1:]] + [len(markdown)]
    pieces, cursor = [], 0
    for match, page_number, end in zip(matches, page_numbers, ends):
        if page_number not in inserts:
            continue
        pieces.append(markdown[cursor:match.start()])
        body = markdown[match.start():end]
        for label, link, above in inserts[page_number]:
            body, found = _insert_link(body, label, link, above)
            for record in records:
                if record["page"] == page_number and record["label"] == label:
                    record["caption_in_markdown"] = found
        pieces.append(body)
        cursor = end
    pieces.append(markdown[cursor:])
    return "".join(pieces), records


def build_report(records, pdf_path: str, images_dir: str, out_html: str, title: str) -> None:
    """One self-contained HTML page: source page (crop outlined) beside the recovered crop."""
    import pymupdf

    document = pymupdf.open(pdf_path)
    cards = []

    def data_uri(pix, kind):
        raw = pix.tobytes(kind)
        return f"data:image/{'jpeg' if kind == 'jpg' else kind};base64," + base64.b64encode(raw).decode("ascii")

    for number, record in enumerate(records):
        source_page = record.get("src_page", record["page"])
        head = (f"<h3>PDF page {record['page'] + 1} (index {record['page']}) &middot; "
                f"Figure {html.escape(record['label'])} &middot; <span class='m'>{html.escape(record['method'])}</span></h3>")
        if record["crop"] is None:
            cards.append(f"<section class='card' data-id='{number}' data-method='unresolved'>{head}<p>No crop made and no link inserted: no drawing next to this text, so it is probably a sentence that mentions the figure.</p></section>")
            continue
        box = pymupdf.Rect(record["box"])
        shot = pymupdf.open(pdf_path)[source_page]
        shot.draw_rect(box, color=(1, 0, 0), width=2)
        left = data_uri(shot.get_pixmap(dpi=int(PAGE_PREVIEW_DPI * 1.5)), "jpg")
        with open(os.path.join(images_dir, record["crop"]), "rb") as handle:
            right = "data:image/png;base64," + base64.b64encode(handle.read()).decode("ascii")
        note = "" if record["caption_in_markdown"] else "<p class='warn'>Caption text not found in the markdown: link appended at the end of the page.</p>"
        method = "drawing" if record["method"].startswith("drawing") else "fallback"
        if source_page != record["page"]:
            note += f"<p class='warn'>Figure is on PDF page {source_page + 1}, the {record['method'].split('(')[1].rstrip(')')} page.</p>"
        cards.append(
            f"<section class='card' data-id='{number}' data-method='{method}'>{head}{note}"
            f"<div class='row'><figure><img src='{left}'><figcaption>Source PDF page, crop outlined in red</figcaption></figure>"
            f"<figure><img class='crop' src='{right}'><figcaption>Recovered crop ({html.escape(record['crop'])})</figcaption></figure></div>"
            f"<label class='bad'><input type='checkbox' onchange='flag(this)'> looks wrong</label></section>")
    drawing = sum(1 for r in records if r["method"].startswith("drawing"))
    unresolved = sum(1 for r in records if r["crop"] is None)
    page_html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font:15px system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 18px;z-index:2}}
.card{{background:#fff;margin:14px 18px;padding:10px 14px;border:1px solid #ddd;border-radius:6px}}
.card h3{{margin:0 0 8px;font-size:15px}} .m{{color:#666;font-weight:400}}
.row{{display:flex;gap:16px;align-items:flex-start}} figure{{margin:0;flex:1 1 50%;min-width:0}}
figure img{{max-width:100%;border:1px solid #bbb;background:#fff}} .crop{{max-height:640px;object-fit:contain}}
figcaption{{font-size:12px;color:#666;margin-top:3px}} .warn{{color:#a40;margin:2px 0 6px}}
.bad{{font-size:13px;display:block;margin-top:6px}} .card.flagged{{border-color:#c33;background:#fff4f4}}
button{{margin-left:8px}} select{{margin-left:8px}}
</style></head><body><header><b>{html.escape(title)}</b> &middot; {len(records)} figures
({drawing} from a drawing cluster, {len(records) - drawing - unresolved} fallback, {unresolved} unresolved) &middot;
show: <select onchange="filt(this.value)"><option value="all">all</option><option value="drawing">drawing cluster</option>
<option value="fallback">fallback (check these)</option><option value="unresolved">unresolved (no crop)</option><option value="flagged">flagged by me</option></select>
<button onclick="copyFlags()">copy flagged list</button> <span id="n"></span></header>
{''.join(cards)}
<script>
function flag(box){{box.closest('.card').classList.toggle('flagged',box.checked);document.getElementById('n').textContent=document.querySelectorAll('.flagged').length+' flagged';}}
function filt(v){{document.querySelectorAll('.card').forEach(c=>{{c.style.display=(v=='all'||(v=='flagged'?c.classList.contains('flagged'):c.dataset.method==v))?'':'none'}})}}
function copyFlags(){{const t=[...document.querySelectorAll('.flagged h3')].map(h=>h.textContent.split('\\u00b7').slice(0,2).join('|').trim()).join('\\n');navigator.clipboard.writeText(t);}}
</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(page_html)


def build_unresolved_report(records, pdf_path: str, out_html: str, title: str) -> int:
    """
    Review page for captions that got no crop. Shows the source page with the caption outlined
    (and the pages before and after, in case a page break separates caption and figure) so the
    owner can tell a real missed figure from a sentence that mentions one. Returns the count.
    """
    import pymupdf

    items = [r for r in records if r["crop"] is None and r.get("caption_rect")]
    if not items:
        return 0
    document = pymupdf.open(pdf_path)

    def shot(index, outline=None, dpi=75):
        if index < 0 or index >= len(document):
            return ""
        page = pymupdf.open(pdf_path)[index]
        if outline is not None:
            page.draw_rect(pymupdf.Rect(outline), color=(0.1, 0.3, 1), width=2.5)
        raw = page.get_pixmap(dpi=dpi).tobytes("jpg")
        return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")

    cards = []
    for number, record in enumerate(items):
        page_index = record["page"]
        text = html.escape(" ".join(record["caption_text"].split())[:400])
        cards.append(
            f"<section class='card' data-id='{number}' data-key='p{page_index + 1} Figure {html.escape(record['label'])}'>"
            f"<h3>PDF page {page_index + 1} (index {page_index}) &middot; Figure {html.escape(record['label'])}</h3>"
            f"<p class='t'>Text found: &ldquo;{text}&rdquo;</p>"
            f"<div class='row'><figure class='side'><img src='{shot(page_index - 1, dpi=45)}'><figcaption>previous page</figcaption></figure>"
            f"<figure class='main'><img src='{shot(page_index, record['caption_rect'])}'><figcaption>this page (caption text outlined in blue)</figcaption></figure>"
            f"<figure class='side'><img src='{shot(page_index + 1, dpi=45)}'><figcaption>next page</figcaption></figure></div>"
            f"<div class='pick'><label><input type='radio' name='d{number}' value='real' onchange='pick()'> a real figure is missing</label> "
            f"<label><input type='radio' name='d{number}' value='ref' onchange='pick()'> just a sentence that mentions it</label> "
            f"<label><input type='radio' name='d{number}' value='other' onchange='pick()'> figure on another page / other</label></div></section>")
    page_html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{font:15px system-ui,sans-serif;margin:0;background:#f4f4f2;color:#222}}
header{{position:sticky;top:0;background:#fff;border-bottom:1px solid #ccc;padding:10px 18px;z-index:2}}
.card{{background:#fff;margin:14px 18px;padding:10px 14px;border:1px solid #ddd;border-radius:6px}}
.card h3{{margin:0 0 4px;font-size:15px}} .t{{margin:2px 0 8px;color:#555;font-size:13px}}
.row{{display:flex;gap:12px;align-items:flex-start}} figure{{margin:0}} .main{{flex:3}} .side{{flex:1}}
figure img{{max-width:100%;border:1px solid #bbb}} figcaption{{font-size:12px;color:#666;margin-top:3px}}
.pick{{margin-top:8px}} .pick label{{margin-right:16px;font-size:14px}} button{{margin-left:8px}}
</style></head><body><header><b>{html.escape(title)}</b> &middot; {len(items)} unresolved captions
<button onclick="copyAnswers()">copy my answers</button> <span id="n"></span></header>
{''.join(cards)}
<script>
function pick(){{document.getElementById('n').textContent=document.querySelectorAll('input[type=radio]:checked').length+' of {len(items)} answered';}}
function copyAnswers(){{const out=[];document.querySelectorAll('.card').forEach(c=>{{const r=c.querySelector('input:checked');out.push(c.dataset.key+': '+(r?r.value:'unanswered'));}});navigator.clipboard.writeText(out.join('\n'));}}
</script></body></html>"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(page_html)
    return len(items)


def apply_in_place(markdown_path: str, new_markdown: str, scratch_images: str, records, backup_dir: str) -> None:
    """
    Writes a recovery into the book's own folder: the original .md goes to backup_dir first, the
    crops are copied into <book folder>/images (an existing file is never overwritten), the new
    markdown replaces the old one, and figure_recovery.json lists what was added.
    """
    import json
    import shutil

    book_dir = os.path.dirname(os.path.abspath(markdown_path))
    images_dir = os.path.join(book_dir, "images")
    names = [r["crop"] for r in records if r["crop"]]
    clashes = [n for n in names if os.path.exists(os.path.join(images_dir, n))]
    if clashes:
        raise FileExistsError(f"images already present, not overwriting: {clashes[:3]}")
    os.makedirs(backup_dir, exist_ok=True)
    backup = os.path.join(backup_dir, os.path.basename(markdown_path))
    if os.path.exists(backup):
        raise FileExistsError(f"backup already exists: {backup}")
    shutil.copy2(markdown_path, backup)
    os.makedirs(images_dir, exist_ok=True)
    for name in names:
        shutil.copy2(os.path.join(scratch_images, name), os.path.join(images_dir, name))
    with open(markdown_path, "w", encoding="utf-8", newline="") as f:
        f.write(new_markdown)
    summary = [{k: (list(v) if isinstance(v, tuple) else v) for k, v in r.items()
                if k not in ("caption_rect", "caption_text")} for r in records]
    with open(os.path.join(book_dir, "figure_recovery.json"), "w", encoding="utf-8") as f:
        json.dump({"backup": backup, "figures": summary}, f, indent=1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Recover figures Marker missed, writing a new markdown file and an HTML report.")
    parser.add_argument("markdown")
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--out-dir", required=True, help="Receives <book>.md, images/ and report.html (never the book's own folder unless you pass it)")
    parser.add_argument("--in-place", action="store_true",
                        help="Also write the recovery into the book's own folder (needs --backup-dir)")
    parser.add_argument("--backup-dir", help="Where the original .md is copied before an --in-place write")
    parser.add_argument("--pages", help="Comma-separated 0-based page indices to limit the work (for trials)")
    args = parser.parse_args(argv)

    with open(args.markdown, "r", encoding="utf-8") as f:
        markdown = f.read()
    pages = {int(p) for p in args.pages.split(",")} if args.pages else None
    images_dir = os.path.join(args.out_dir, "images")
    new_markdown, records = recover(markdown, args.pdf, images_dir, pages=pages)
    os.makedirs(args.out_dir, exist_ok=True)
    out_md = os.path.join(args.out_dir, os.path.basename(args.markdown))
    with open(out_md, "w", encoding="utf-8", newline="") as f:
        f.write(new_markdown)
    build_report(records, args.pdf, images_dir, os.path.join(args.out_dir, "report.html"),
                 f"Figure recovery: {os.path.basename(args.markdown)}")
    unresolved = build_unresolved_report(records, args.pdf, os.path.join(args.out_dir, "unresolved.html"),
                                         f"Unresolved captions: {os.path.basename(args.markdown)}")
    if unresolved:
        print(f"{unresolved} unresolved captions to review in {os.path.join(args.out_dir, 'unresolved.html')}")
    if args.in_place:
        if not args.backup_dir:
            parser.error("--in-place needs --backup-dir")
        apply_in_place(args.markdown, new_markdown, images_dir, records, args.backup_dir)
        print(f"wrote into {os.path.dirname(os.path.abspath(args.markdown))} (backup in {args.backup_dir})")
    methods: dict[str, int] = {}
    for record in records:
        methods[record["method"]] = methods.get(record["method"], 0) + 1
    print(f"{len(records)} figures: " + ", ".join(f"{n} {m}" for m, n in sorted(methods.items())))
    after = figure_gaps(new_markdown, source_page_texts(args.pdf))
    print(f"figure check after: {len(after['missing'])} captions still without an image link")
    print(f"wrote {out_md} and {os.path.join(args.out_dir, 'report.html')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
