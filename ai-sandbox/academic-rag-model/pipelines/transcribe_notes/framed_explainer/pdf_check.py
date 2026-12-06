"""Measure a framed-explainer PDF export: page uniformity and printed sizes.

Design: docs/superpowers/specs/transcribe_notes/2026-11-23-framed-explainer-print-scale-design.md

Usage: python -m pipelines.transcribe_notes.framed_explainer.pdf_check <pdf> [--paper-width-in 11]

Printed sizes assume each page is scaled to the paper width, so a size in PDF points is multiplied by
paper_w_in * 72 / page width.
"""
from __future__ import annotations

import argparse
import collections

import fitz

SIZE_TOLERANCE_PT = 1.0


def analyze_pdf(path: str, paper_w_in: float = 11.0) -> dict:
    """Per-page printed card font (pt), slide scale (printed pt per image px) and page size."""
    pages = []
    with fitz.open(path) as doc:
        for n, page in enumerate(doc, 1):
            width, height = page.rect.width, page.rect.height
            factor = paper_w_in * 72 / width
            sizes: collections.Counter = collections.Counter()
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        sizes[round(span["size"], 1)] += len(span["text"].strip())
            card_pt = sizes.most_common(1)[0][0] * factor if sizes else None
            images = page.get_image_info()
            slide = None
            if images:
                big = max(images, key=lambda im: im["width"] * im["height"])
                slide = (big["bbox"][2] - big["bbox"][0]) / big["width"] * factor
            pages.append({"n": n, "width_pt": width, "height_pt": height,
                          "card_pt": card_pt, "slide_pt_per_px": slide})
    widths = [p["width_pt"] for p in pages]
    heights = [p["height_pt"] for p in pages]
    uniform = bool(pages) and max(widths) - min(widths) <= SIZE_TOLERANCE_PT \
        and max(heights) - min(heights) <= SIZE_TOLERANCE_PT
    return {"uniform_size": uniform, "pages": pages}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdf")
    ap.add_argument("--paper-width-in", type=float, default=11.0)
    args = ap.parse_args(argv)
    res = analyze_pdf(args.pdf, args.paper_width_in)
    for p in res["pages"]:
        card = "-" if p["card_pt"] is None else f"{p['card_pt']:.1f}pt"
        slide = "-" if p["slide_pt_per_px"] is None else f"{p['slide_pt_per_px']:.3f}"
        print(f"page {p['n']:>2}  {p['width_pt']:.0f}x{p['height_pt']:.0f}pt  card {card}  slide pt/px {slide}")
    print("uniform page size:", "yes" if res["uniform_size"] else "NO")
    return 0 if res["uniform_size"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
