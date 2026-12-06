"""pdf_check: printed card size and page uniformity of a framed-explainer PDF."""
import fitz
import pytest

from pipelines.transcribe_notes.framed_explainer.pdf_check import analyze_pdf


def _pdf(tmp_path, pages):
    """pages: list of (width_pt, height_pt, text_size or None, image (w_px, h_px, bbox_w_pt) or None)."""
    doc = fitz.open()
    for w, h, size, img in pages:
        page = doc.new_page(width=w, height=h)
        if size:
            page.insert_text((40, 100), "The quick brown fox jumps over the lazy dog. " * 3, fontsize=size)
        if img:
            px_w, px_h, bbox_w = img
            pm = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, px_w, px_h), False)
            pm.clear_with(200)
            bbox_h = bbox_w * px_h / px_w
            page.insert_image(fitz.Rect(20, 200, 20 + bbox_w, 200 + bbox_h), pixmap=pm)
    path = tmp_path / "t.pdf"
    doc.save(str(path))
    return str(path)


def test_card_pt_is_scaled_to_paper_width(tmp_path):
    res = analyze_pdf(_pdf(tmp_path, [(1221, 944, 12.6, None), (1221, 944, 12.6, None)]))
    assert res["uniform_size"] is True
    for p in res["pages"]:
        assert p["card_pt"] == pytest.approx(12.6 * 792 / 1221, abs=0.01)


def test_different_page_widths_are_not_uniform(tmp_path):
    res = analyze_pdf(_pdf(tmp_path, [(1221, 944, 12.6, None), (1579, 1220, 12.6, None)]))
    assert res["uniform_size"] is False
    assert [p["n"] for p in res["pages"]] == [1, 2]


def test_slide_scale_from_image_bbox(tmp_path):
    res = analyze_pdf(_pdf(tmp_path, [(1221, 944, 12.6, (1451, 1089, 911))]))
    assert res["pages"][0]["slide_pt_per_px"] == pytest.approx(911 / 1451 * 792 / 1221, abs=0.001)


def test_page_without_image_has_no_slide_scale(tmp_path):
    res = analyze_pdf(_pdf(tmp_path, [(1221, 944, 12.6, None)]))
    assert res["pages"][0]["slide_pt_per_px"] is None
