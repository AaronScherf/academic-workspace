import os
import tempfile
import unittest

import pymupdf

from pipelines.convert_textbook import recover_figures


def _pdf(path, draw):
    """One 450x684 page; draw(page) paints it."""
    document = pymupdf.open()
    page = document.new_page(width=450, height=684)
    draw(page)
    document.save(path)


def _curve_with_caption_below(page):
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(100, 200, 300, 350))
    shape.draw_line((100, 350), (300, 200))
    shape.finish(width=1)
    shape.commit()
    page.insert_text((100, 380), "Figure 1.1 A production function", fontsize=10)


def _caption_above_figure(page):
    page.insert_text((100, 120), "FIGURE 2.1 Consumption data", fontsize=10)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(100, 140, 300, 300))
    shape.finish(width=1)
    shape.commit()


def _sentence_only(page):
    page.insert_text((60, 150), "As the next section shows, the curve is flat. In", fontsize=10)
    page.insert_text((60, 165), "Figure 1.3 the frontier is drawn with a kink at the origin of the", fontsize=10)
    page.insert_text((60, 180), "plot, which is described in the text that follows this sentence.", fontsize=10)


def _header_rule_only(page):
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(60, 30, 90, 62))
    shape.draw_line((60, 62), (380, 62))
    shape.finish(width=1)
    shape.commit()
    page.insert_text((100, 400), "Figure 1.4 Nothing is drawn here", fontsize=10)


class TestRecoverFigures(unittest.TestCase):
    def _run(self, draw, markdown):
        with tempfile.TemporaryDirectory() as folder:
            pdf = os.path.join(folder, "book.pdf")
            _pdf(pdf, draw)
            images = os.path.join(folder, "images")
            new_markdown, records = recover_figures.recover(markdown, pdf, images)
            files = sorted(os.listdir(images)) if os.path.isdir(images) else []
        return new_markdown, records, files

    def test_figure_above_its_caption_gets_a_crop_and_a_link_before_the_caption(self):
        markdown = "<!-- page 0 -->\n\nSome text.\n\nFigure 1.1 A production function\n\nMore text.\n"
        new_markdown, records, files = self._run(_curve_with_caption_below, markdown)
        self.assertEqual([r["method"] for r in records], ["drawing cluster"])
        self.assertEqual(files, ["fig_p1_1.1.png"])
        self.assertLess(new_markdown.index("![Figure 1.1]"), new_markdown.index("Figure 1.1 A production"))

    def test_caption_above_the_figure_puts_the_link_after_the_caption(self):
        markdown = "<!-- page 0 -->\n\nFIGURE 2.1 Consumption data\n\nBody.\n"
        new_markdown, records, _ = self._run(_caption_above_figure, markdown)
        self.assertEqual(len(records), 1)
        self.assertFalse(records[0]["above"])
        self.assertGreater(new_markdown.index("![Figure 2.1]"), new_markdown.index("FIGURE 2.1 Consumption"))

    def test_sentence_that_mentions_a_figure_is_ignored(self):
        markdown = ("<!-- page 0 -->\n\nAs the next section shows, the curve is flat. In\n"
                    "Figure 1.3 the frontier is drawn with a kink at the origin.\n")
        new_markdown, records, files = self._run(_sentence_only, markdown)
        self.assertEqual(records, [])
        self.assertEqual(files, [])
        self.assertEqual(new_markdown, markdown)

    def test_header_rule_and_box_are_not_a_figure(self):
        markdown = "<!-- page 0 -->\n\nFigure 1.4 Nothing is drawn here\n"
        _, records, _ = self._run(_header_rule_only, markdown)
        self.assertTrue(all(r["method"] != "drawing cluster" for r in records))

    def test_existing_image_link_means_no_recovery(self):
        markdown = "<!-- page 0 -->\n\n![](images/x.png)\n\nFigure 1.1 A production function\n"
        new_markdown, records, _ = self._run(_curve_with_caption_below, markdown)
        self.assertEqual(records, [])
        self.assertEqual(new_markdown, markdown)


def _two_panels(page):
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(60, 200, 160, 300))
    shape.draw_rect(pymupdf.Rect(300, 200, 400, 300))      # 140 points away: a separate cluster
    shape.finish(width=1)
    shape.commit()
    page.insert_text((60, 330), "Figure 3.1 Two panels", fontsize=10)


class TestPanelsAndAdjacentPages(unittest.TestCase):
    def test_panels_far_apart_share_one_caption_and_one_crop(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf = os.path.join(folder, "book.pdf")
            _pdf(pdf, _two_panels)
            _, records = recover_figures.recover("<!-- page 0 -->\n\nFigure 3.1 Two panels\n", pdf, os.path.join(folder, "i"))
        self.assertEqual(len(records), 1)
        x0, _, x1, _ = records[0]["box"]
        self.assertLess(x0, 65)
        self.assertGreater(x1, 395)

    def test_caption_at_the_top_takes_the_uncaptioned_figure_at_the_bottom_of_the_previous_page(self):
        with tempfile.TemporaryDirectory() as folder:
            pdf = os.path.join(folder, "book.pdf")
            document = pymupdf.open()
            first = document.new_page(width=450, height=684)
            shape = first.new_shape()
            shape.draw_rect(pymupdf.Rect(100, 450, 300, 620))
            shape.finish(width=1)
            shape.commit()
            second = document.new_page(width=450, height=684)
            second.insert_text((100, 80), "Figure 5.1 A figure that fell on the previous page", fontsize=10)
            document.save(pdf)
            markdown = "<!-- page 0 -->\n\nBody.\n\n<!-- page 1 -->\n\nFigure 5.1 A figure that fell on the previous page\n"
            new_markdown, records = recover_figures.recover(markdown, pdf, os.path.join(folder, "i"))
        self.assertEqual([r["method"] for r in records], ["adjacent page (previous)"])
        self.assertEqual(records[0]["src_page"], 0)
        self.assertIn("![Figure 5.1](fig_p2_5.1.png)", new_markdown)


class TestApplyInPlace(unittest.TestCase):
    def test_backs_up_copies_images_and_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            book = os.path.join(folder, "book")
            os.makedirs(os.path.join(book, "images"))
            md = os.path.join(book, "book.md")
            original = "<!-- page 0 -->\n\nFigure 1.1 A production function\n"
            with open(md, "w", encoding="utf-8", newline="") as f:
                f.write(original)
            pdf = os.path.join(folder, "src.pdf")
            _pdf(pdf, _curve_with_caption_below)
            scratch = os.path.join(folder, "scratch")
            new_markdown, records = recover_figures.recover(original, pdf, scratch)
            backup = os.path.join(folder, "backup")
            recover_figures.apply_in_place(md, new_markdown, scratch, records, backup)
            self.assertEqual(open(os.path.join(backup, "book.md"), encoding="utf-8").read(), original)
            self.assertIn("![Figure 1.1](fig_p1_1.1.png)", open(md, encoding="utf-8").read())
            self.assertTrue(os.path.exists(os.path.join(book, "images", "fig_p1_1.1.png")))
            self.assertTrue(os.path.exists(os.path.join(book, "figure_recovery.json")))
            with self.assertRaises(FileExistsError):
                recover_figures.apply_in_place(md, new_markdown, scratch, records, os.path.join(folder, "backup2"))


class TestDrawnFigureLabels(unittest.TestCase):
    def test_only_captions_with_a_figure_beside_them_count(self):
        with tempfile.TemporaryDirectory() as folder:
            drawn, text = os.path.join(folder, "a.pdf"), os.path.join(folder, "b.pdf")
            _pdf(drawn, _curve_with_caption_below)
            _pdf(text, _sentence_only)
            self.assertEqual(recover_figures.drawn_figure_labels(drawn), {0: {"1.1"}})
            self.assertEqual(recover_figures.drawn_figure_labels(text), {})


if __name__ == "__main__":
    unittest.main()
