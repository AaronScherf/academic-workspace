import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject

from pipelines.convert_textbook import page_audit
from pipelines.convert_textbook.page_markers import remap_page_markers

SEP = "-" * 48


def _reader(*page_streams):
    """A PDF with one page per argument; each is a raw content stream (b"" = blank)."""
    writer = PdfWriter()
    for stream in page_streams:
        page = writer.add_blank_page(width=200, height=200)
        content = DecodedStreamObject()
        content.set_data(stream)
        page[NameObject("/Contents")] = writer._add_object(content)
    buf = io.BytesIO()
    writer.write(buf)
    return PdfReader(io.BytesIO(buf.getvalue()))


class TestRemapConsecutiveEmptyPages(unittest.TestCase):
    def test_every_separator_is_rewritten_when_pages_are_empty(self):
        raw = f"\n\n{{0}}{SEP}\n\n{{1}}{SEP}\n\n{{2}}{SEP}\n\n{{3}}{SEP}"
        out = remap_page_markers(raw, 250, None, 999)
        for page in (250, 251, 252, 253):
            self.assertIn(f"<!-- page {page} -->", out)
        self.assertNotIn(SEP, out)


class TestEmptyPages(unittest.TestCase):
    def test_reports_tag_only_and_missing_pages(self):
        text = ("<!-- page 4 -->\n\nreal text\n\n<!-- page 5 --><!-- folio 1 -->\n\n"
                "<span id=\"page-5-0\"></span>\n\n<!-- page 6 -->\n\n![](pg_1_a.jpeg)")
        self.assertEqual(page_audit.empty_pages(text, 4, 8), [5, 7])

    def test_unremapped_separator_and_failure_flag_are_not_content(self):
        text = (f"<!-- page 0 -->\n\n{{1}}{SEP}\n\n"
                f"<!-- page 1 -->\n\n{page_audit.UNCONVERTED_FLAG}")
        self.assertEqual(page_audit.empty_pages(text, 0, 2), [0, 1])

    def test_format_runs(self):
        self.assertEqual(page_audit.format_runs([1, 2, 3, 7, 9, 10]), "1-3, 7, 9-10")
        self.assertEqual(page_audit.format_runs([]), "none")


class TestReplacePage(unittest.TestCase):
    def test_replaces_only_that_page_and_keeps_order(self):
        text = "<!-- page 0 -->\n\nzero\n\n<!-- page 1 -->\n\n<!-- page 2 -->\n\ntwo"
        out = page_audit.replace_page(text, 1, "<!-- page 1 -->\n\none")
        self.assertLess(out.index("zero"), out.index("one"))
        self.assertLess(out.index("one"), out.index("two"))
        self.assertEqual(out.count("<!-- page 1 -->"), 1)

    def test_inserts_a_page_that_had_no_tag(self):
        text = "<!-- page 0 -->\n\nzero\n\n<!-- page 2 -->\n\ntwo"
        out = page_audit.replace_page(text, 1, "<!-- page 1 -->\n\none")
        self.assertEqual(page_audit.empty_pages(out, 0, 3), [])
        self.assertLess(out.index("one"), out.index("two"))


class TestIsBlankPage(unittest.TestCase):
    def test_white_page_is_blank_and_inked_page_is_not(self):
        reader = _reader(b"", b"0 g 40 40 120 120 re f")
        self.assertTrue(page_audit.is_blank_page(reader, 0))
        self.assertFalse(page_audit.is_blank_page(reader, 1))

    def test_edge_shadow_alone_is_blank(self):
        reader = _reader(b"0 g 0 0 6 200 re f")
        self.assertTrue(page_audit.is_blank_page(reader, 0))

    def test_unrenderable_page_is_treated_as_not_blank(self):
        self.assertFalse(page_audit.is_blank_page(_reader(b""), 5))


class TestFigureGaps(unittest.TestCase):
    def test_captioned_page_without_image_link_is_missing(self):
        md = "<!-- page 0 -->\n\ntext\n\n<!-- page 1 -->\n\n![](a.jpeg)\n\n<!-- page 2 -->\n\ntext"
        texts = ["no figure here", "Figure 1.2. A curve", "Figure 3.4. Missing one\nbody"]
        gaps = page_audit.figure_gaps(md, texts)
        self.assertEqual(gaps["captions"], 2)
        self.assertEqual(gaps["missing"], [(2, "3.4")])
        self.assertEqual(gaps["partial"], [])

    def test_sentences_that_mention_a_figure_are_not_captions(self):
        md = "<!-- page 0 -->\n\ntext"
        texts = ["Figure 3.25 shows this frontier and the set.\nFigure 3.26 portrays the graph.\nFigure 3.27 is drawn below.\nFigure 3.28 The frontier"]
        gaps = page_audit.figure_gaps(md, texts)
        self.assertEqual(gaps["missing"], [(0, "3.28")])

    def test_only_the_window_is_checked(self):
        md = "<!-- page 0 -->\n\ntext\n\n<!-- page 1 -->\n\ntext\n\n<!-- page 2 -->\n\ntext"
        texts = ["Figure 1.1. Out", "Figure 2.2. In", "Figure 3.3. Out"]
        gaps = page_audit.figure_gaps(md, texts, first=1, last=2)
        self.assertEqual(gaps["missing"], [(1, "2.2")])
        self.assertEqual(gaps["captions"], 1)

    def test_more_captions_than_images_is_partial(self):
        md = "<!-- page 0 -->\n\n![](a.jpeg)"
        texts = ["Figure 2.1. First\nFigure 2.2. Second"]
        gaps = page_audit.figure_gaps(md, texts)
        self.assertEqual(gaps["missing"], [])
        self.assertEqual(gaps["partial"], [(0, 2, 1)])

    def test_appendix_labels_with_a_space_and_other_caption_styles(self):
        md = "<!-- page 0 -->\n\ntext\n\n<!-- page 1 -->\n\ntext\n\n<!-- page 2 -->\n\ntext"
        texts = ["Figure A1. 3. Convex combinations", "FIGURE 2.4 Demand", "Fig. 5-2 Supply"]
        labels = [label for _, label in page_audit.figure_gaps(md, texts)["missing"]]
        self.assertEqual(labels, ["A1.3", "2.4", "5-2"])

    def test_letter_segments_and_titles_starting_with_a_word(self):
        md = "<!-- page 0 -->\n\ntext\n\n<!-- page 1 -->\n\ntext"
        texts = ["Figure 3.G.1. Walrasian demand", "Figure 3. A curve of demand"]
        labels = [label for _, label in page_audit.figure_gaps(md, texts)["missing"]]
        self.assertEqual(labels, ["3.G.1", "3"])

    def test_in_text_reference_is_not_a_caption(self):
        md = "<!-- page 0 -->\n\ntext"
        self.assertEqual(page_audit.figure_gaps(md, ["as shown in Figure 3.1 above"])["captions"], 0)


class TestPageWindow(unittest.TestCase):
    def test_page_range_run_audits_only_its_pages(self):
        with tempfile.TemporaryDirectory() as tmp:
            md_path = os.path.join(tmp, "book.md")
            with open(os.path.join(tmp, "run_config.json"), "w") as f:
                json.dump({"boundaries": [[20, 25]], "page_range": [20, 24]}, f)
            self.assertEqual(page_audit._page_window(md_path, ""), (20, 25))

    def test_whole_book_window_starts_at_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            md_path = os.path.join(tmp, "book.md")
            with open(os.path.join(tmp, "run_config.json"), "w") as f:
                json.dump({"boundaries": [[0, 150], [150, 228]]}, f)
            self.assertEqual(page_audit._page_window(md_path, ""), (0, 228))


if __name__ == "__main__":
    unittest.main()


class TestUnopenableSourcePdf(unittest.TestCase):
    def test_audit_continues_with_a_repaired_copy(self):
        from unittest.mock import patch
        real_reader = page_audit.PdfReader
        calls = {"n": 0}

        def flaky(path, *a, **k):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ValueError("Could not read Null object")
            return real_reader(path, *a, **k)

        with tempfile.TemporaryDirectory() as d:
            pdf = os.path.join(d, "src.pdf")
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=200)
            with open(pdf, "wb") as f:
                writer.write(f)
            md = os.path.join(d, "book.md")
            with open(md, "w", encoding="utf-8") as f:
                f.write("<!-- page 0 -->\n\n")
            with patch.object(page_audit, "PdfReader", flaky), redirect_stdout(io.StringIO()) as out:
                code = page_audit.main([md, "--pdf", pdf])
        self.assertEqual(code, 0)
        self.assertIn("repaired copy", out.getvalue())
