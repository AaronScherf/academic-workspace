from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unicodedata
import unittest
from unittest.mock import MagicMock

from pypdf import PdfWriter
import pytest

from pipelines.convert_textbook import split_chapters as cli, split_publish as sp
from pipelines.convert_textbook.split_chapters import (
    _locate_source_pdf,
    _manual_chapter_list_path,
    _slugify,
    discover_book_dirs,
    ensure_chapter_template,
    split_book,
    split_into_chapter_files,
)


def _fake_gemini_client(default_response=None, repair_response=None, classification_response=None):
    """
    A fake client that replies based on which prompt it received, not
    call order -- necessary since call_with_retries can call the same
    prompt multiple times, and table repair now always attempts first
    (see split_book), so a test enabling classification alone still
    needs repair's own attempt(s) to fail cleanly rather than
    mis-parsing a classification response as a repair one.
    """
    client = MagicMock()

    def side_effect(*args, **kwargs):
        contents = kwargs.get("contents", "")
        response = MagicMock()
        if "Reconstruct a clean" in contents and repair_response is not None:
            response.text = repair_response
        elif "Identify every real top-level chapter" in contents and classification_response is not None:
            response.text = classification_response
        else:
            response.text = default_response
        return response

    client.models.generate_content.side_effect = side_effect
    return client


_HAMMACK_STYLE_TOC = (
    "## **Contents**\n\n"
    "| 1. Sets                             |                         |                            | 3          |\n"
    "|-------------------------------------|-------------------------|----------------------------|------------|\n"
    "| 2. Logic                            |                         |                            | 34         |\n"
)

_CONFIDENT_BOOK_TEXT = (
    _HAMMACK_STYLE_TOC
    + "\n<!-- page 1 --><!-- folio 1 -->\n\nTitle page front matter.\n\n"
    + "<!-- page 4 --><!-- folio 3 -->\n\n# Sets\n\nChapter 1 body content.\n\n"
    + "<!-- page 35 --><!-- folio 34 -->\n\n# Logic\n\nChapter 2 body content.\n"
)

_UNCONFIDENT_BOOK_TEXT = (
    _HAMMACK_STYLE_TOC
    + "\n<!-- page 4 --><!-- folio 3 -->\n\n# Sets\n\nOnly one chapter's folio is ever reached.\n"
)


class TestSlugify(unittest.TestCase):
    def test_caps_length_at_a_word_boundary(self):
        # Real bug (Cameron): a chapter title garbled with its own nested
        # sub-TOC ("Hypothesis Tests 223 7.1 Introduction 223 7.2 Wald,
        # Likelihood Ratio, and Lagrange Multiplier Tests 224") produces a
        # 100+ char slug -- capped here rather than in the shared TOC
        # parser, since the file content is still correct either way.
        title = "Hypothesis Tests 223 7.1 Introduction 223 7.2 Wald, Likelihood Ratio, and Lagrange Multiplier Tests 224"
        slug = _slugify(title)
        self.assertLessEqual(len(slug), 60)
        self.assertFalse(slug.endswith("_"))

    def test_short_title_is_unaffected(self):
        self.assertEqual(_slugify("Basic Topology"), "basic_topology")


class TestSplitIntoChapterFiles(unittest.TestCase):
    def test_confident_book_splits_front_matter_and_each_chapter(self):
        files = split_into_chapter_files(_CONFIDENT_BOOK_TEXT)
        self.assertEqual(
            set(files.keys()), {"00_front_matter.rag.md", "01_sets.rag.md", "02_logic.rag.md"}
        )
        self.assertIn("Title page front matter", files["00_front_matter.rag.md"])
        self.assertNotIn("Chapter 2 body content", files["01_sets.rag.md"])
        self.assertIn("Chapter 1 body content", files["01_sets.rag.md"])
        self.assertIn("Chapter 2 body content", files["02_logic.rag.md"])

    def test_unconfident_book_returns_none(self):
        self.assertIsNone(split_into_chapter_files(_UNCONFIDENT_BOOK_TEXT))


def _book_dir(tmp, root_name, course="math-camp", book="Sample_Book_2020"):
    return os.path.join(tmp, root_name, course, "textbooks", "processed_outputs", book)


def _write_metadata(book_dir, book="Sample_Book_2020", source_pdf_filename=None, source_pdf_path=None):
    metadata = {}
    if source_pdf_filename:
        metadata["source_pdf_filename"] = source_pdf_filename
    if source_pdf_path:
        metadata["source_pdf_path"] = source_pdf_path
    with open(os.path.join(book_dir, f"{book}_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f)


def _write_pdf_with_outline(path, entries, num_pages=50):
    """entries: list of (title, page_index) for top-level outline items."""
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    for title, page_index in entries:
        writer.add_outline_item(title, page_index)
    with open(path, "wb") as f:
        writer.write(f)


class TestLocateSourcePdf(unittest.TestCase):
    def test_finds_pdf_alongside_the_textbooks_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            _write_metadata(resources_dir, source_pdf_filename="source.pdf")
            textbooks_dir = os.path.dirname(os.path.dirname(resources_dir))
            pdf_path = os.path.join(textbooks_dir, "source.pdf")
            open(pdf_path, "wb").close()

            self.assertEqual(_locate_source_pdf(resources_dir), pdf_path)

    def test_resolves_from_a_notes_side_book_dir_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            _write_metadata(resources_dir, source_pdf_filename="source.pdf")
            textbooks_dir = os.path.dirname(os.path.dirname(resources_dir))
            pdf_path = os.path.join(textbooks_dir, "source.pdf")
            open(pdf_path, "wb").close()

            notes_dir = _book_dir(tmp, "academic_notes")
            self.assertEqual(_locate_source_pdf(notes_dir), pdf_path)

    def test_returns_none_when_metadata_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            self.assertIsNone(_locate_source_pdf(resources_dir))

    def test_returns_none_when_source_pdf_filename_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            _write_metadata(resources_dir)
            self.assertIsNone(_locate_source_pdf(resources_dir))

    def test_returns_none_when_pdf_file_does_not_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            _write_metadata(resources_dir, source_pdf_filename="missing.pdf")
            self.assertIsNone(_locate_source_pdf(resources_dir))

    def test_falls_back_to_source_pdf_path_when_filename_missing(self):
        # Real case (Axler, Simon): metadata predates source_pdf_filename,
        # but source_pdf_path is still a real, hub-root-relative local
        # path for a book that was converted locally (not on a GCP VM).
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            textbooks_dir = os.path.dirname(os.path.dirname(resources_dir))
            pdf_path = os.path.join(textbooks_dir, "legacy_source.pdf")
            open(pdf_path, "wb").close()

            legacy_path = os.path.relpath(pdf_path, tmp).replace("\\", "/")
            _write_metadata(resources_dir, source_pdf_path=legacy_path)

            self.assertEqual(_locate_source_pdf(resources_dir), pdf_path)

    def test_ignores_a_gcp_temp_source_pdf_path(self):
        # Real case (Hansen): a GCP VM conversion's source_pdf_path is the
        # temp download's own path, never useful locally -- must not be
        # resolved even though nothing else is available to fall back to.
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            _write_metadata(
                resources_dir, source_pdf_path="../academic-rag-model/temp_gcs_input_book.pdf"
            )
            self.assertIsNone(_locate_source_pdf(resources_dir))


class TestSplitBook(unittest.TestCase):
    def test_confident_book_writes_chapters_and_moves_source_to_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(_CONFIDENT_BOOK_TEXT)

            resources_dir = _book_dir(tmp, "academic_resources")
            status = split_book(resources_dir)

            self.assertIn("OK", status)
            chapters_dir = os.path.join(notes_dir, "chapters")
            self.assertEqual(
                set(os.listdir(chapters_dir)),
                {"00_front_matter.rag.md", "01_sets.rag.md", "02_logic.rag.md"},
            )
            self.assertFalse(os.path.exists(rag_path))  # moved out of academic_notes/
            moved_path = os.path.join(resources_dir, "Sample_Book_2020.rag.md")
            self.assertTrue(os.path.exists(moved_path))
            with open(moved_path, "r", encoding="utf-8") as f:
                self.assertEqual(f.read(), _CONFIDENT_BOOK_TEXT)

    def test_unconfident_book_is_skipped_and_left_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(_UNCONFIDENT_BOOK_TEXT)

            resources_dir = _book_dir(tmp, "academic_resources")
            status = split_book(resources_dir)

            self.assertIn("SKIP", status)
            self.assertTrue(os.path.exists(rag_path))  # left in place
            self.assertFalse(os.path.exists(os.path.join(notes_dir, "chapters")))

    def test_dry_run_reports_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(_CONFIDENT_BOOK_TEXT)

            resources_dir = _book_dir(tmp, "academic_resources")
            status = split_book(resources_dir, dry_run=True)

            self.assertIn("OK", status)
            self.assertTrue(os.path.exists(rag_path))  # nothing written or moved
            self.assertFalse(os.path.exists(os.path.join(notes_dir, "chapters")))

    def test_missing_rag_md_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            status = split_book(resources_dir)
            self.assertIn("SKIP", status)

    def test_falls_back_to_pdf_outline_when_folio_tags_are_missing(self):
        # Real case (Hansen): front-matter OCR never anchors a folio
        # offset, so no <!-- folio N --> tags exist anywhere in the body,
        # but the source PDF's own outline still gives exact chapter
        # page numbers.
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            no_folio_text = (
                _HAMMACK_STYLE_TOC
                + "\n<!-- page 4 -->\n\n# Sets\n\nChapter 1 body content.\n\n"
                + "<!-- page 35 -->\n\n# Logic\n\nChapter 2 body content.\n"
            )
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(no_folio_text)

            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            _write_metadata(resources_dir, source_pdf_filename="source.pdf")
            textbooks_dir = os.path.dirname(os.path.dirname(resources_dir))
            _write_pdf_with_outline(
                os.path.join(textbooks_dir, "source.pdf"), [("1. Sets", 4), ("2. Logic", 35)]
            )

            status = split_book(resources_dir)

            self.assertIn("OK", status)
            self.assertIn("PDF outline", status)
            chapters_dir = os.path.join(notes_dir, "chapters")
            self.assertEqual(
                set(os.listdir(chapters_dir)),
                {"00_front_matter.rag.md", "01_sets.rag.md", "02_logic.rag.md"},
            )
            self.assertFalse(os.path.exists(rag_path))
            self.assertTrue(os.path.exists(os.path.join(resources_dir, "Sample_Book_2020.rag.md")))

    def test_stays_skipped_when_neither_folio_tags_nor_a_usable_pdf_exist(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            no_folio_text = (
                _HAMMACK_STYLE_TOC + "\n<!-- page 4 -->\n\n# Sets\n\nChapter 1 body content.\n"
            )
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(no_folio_text)
            # No metadata.json at all -- no PDF to fall back to.

            resources_dir = _book_dir(tmp, "academic_resources")
            status = split_book(resources_dir)

            self.assertIn("SKIP", status)
            self.assertTrue(os.path.exists(rag_path))

    def test_falls_back_to_a_filled_in_manual_template_as_a_last_resort(self):
        # Real case (Simon): no folio tags, and the PDF has zero outline
        # entries -- a human-filled "Title | Page" template is the only
        # remaining source of chapter boundaries.
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            no_folio_text = (
                _HAMMACK_STYLE_TOC
                + "\n<!-- page 4 -->\n\n# Sets\n\nChapter 1 body content.\n\n"
                + "<!-- page 35 -->\n\n# Logic\n\nChapter 2 body content.\n"
            )
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(no_folio_text)

            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            # No metadata.json -- no PDF outline path available either.
            with open(_manual_chapter_list_path(resources_dir), "w", encoding="utf-8") as f:
                f.write("Sets | 4\nLogic | 35\n")

            status = split_book(resources_dir)

            self.assertIn("OK", status)
            self.assertIn("manual", status)
            chapters_dir = os.path.join(notes_dir, "chapters")
            self.assertEqual(
                set(os.listdir(chapters_dir)),
                {"00_front_matter.rag.md", "01_sets.rag.md", "02_logic.rag.md"},
            )


_NO_FOLIO_BUT_TOC_PARSES = (
    _HAMMACK_STYLE_TOC
    + "\n<!-- page 4 -->\n\n# Sets\n\nChapter 1 body content.\n\n"
    + "<!-- page 35 -->\n\n# Logic\n\nChapter 2 body content.\n"
)

_UNPARSEABLE_TOC_TEXT = (
    "Just some plain front matter prose with no chapter listing at all.\n\n"
    "<!-- page 4 -->\n\n# Sets\n\nChapter 1 body content.\n\n"
    "<!-- page 35 -->\n\n# Logic\n\nChapter 2 body content.\n"
)

_CLASSIFICATION_RESPONSE = '[{"title": "Sets", "page": 4}, {"title": "Logic", "page": 35}]'

_TABLE_REPAIR_RESPONSE = json.dumps({
    "toc_start_marker": "Just some plain front matter prose",
    "toc_end_marker": "no chapter listing at all.",
    "repaired_table_markdown": "# Contents\n\n| Clean | Table |",
})

# Matches _HAMMACK_STYLE_TOC (the TOC block inside _NO_FOLIO_BUT_TOC_PARSES).
_HAMMACK_TABLE_REPAIR_RESPONSE = json.dumps({
    "toc_start_marker": "## **Contents**",
    "toc_end_marker": "| 2. Logic                            |                         |                            | 34         |",
    "repaired_table_markdown": "# Contents\n\n| Clean | Table |",
})


class TestSplitBookGeminiRepair(unittest.TestCase):
    def test_uses_gemini_classification_when_everything_else_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            with open(os.path.join(notes_dir, "Sample_Book_2020.rag.md"), "w", encoding="utf-8") as f:
                f.write(_NO_FOLIO_BUT_TOC_PARSES)
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)

            client = _fake_gemini_client(
                repair_response=_HAMMACK_TABLE_REPAIR_RESPONSE, classification_response=_CLASSIFICATION_RESPONSE
            )
            status = split_book(resources_dir, gemini_client=client, gemini_model="test-model")

            self.assertIn("OK", status)
            self.assertIn("Gemini", status)
            self.assertEqual(client.models.generate_content.call_count, 2)  # repair, then classification
            template_path = _manual_chapter_list_path(resources_dir)
            with open(template_path, encoding="utf-8") as f:
                template_content = f.read()
            self.assertIn("AI-generated", template_content)
            self.assertIn("Sets | 4", template_content)
            chapters_dir = os.path.join(notes_dir, "chapters")
            self.assertEqual(
                set(os.listdir(chapters_dir)),
                {"00_front_matter.rag.md", "01_sets.rag.md", "02_logic.rag.md"},
            )

    def test_does_not_overwrite_a_template_with_real_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            with open(os.path.join(notes_dir, "Sample_Book_2020.rag.md"), "w", encoding="utf-8") as f:
                f.write(_NO_FOLIO_BUT_TOC_PARSES)
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            with open(_manual_chapter_list_path(resources_dir), "w", encoding="utf-8") as f:
                f.write("Sets | 4\nLogic | 35\n")

            client = _fake_gemini_client(repair_response=_HAMMACK_TABLE_REPAIR_RESPONSE)
            status = split_book(resources_dir, gemini_client=client, gemini_model="test-model")

            self.assertIn("OK", status)
            self.assertIn("manual", status)
            self.assertEqual(client.models.generate_content.call_count, 1)  # repair only, classification skipped
            with open(_manual_chapter_list_path(resources_dir), encoding="utf-8") as f:
                self.assertEqual(f.read(), "Sets | 4\nLogic | 35\n")  # untouched

    def test_overwrites_a_blank_scaffold_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            with open(os.path.join(notes_dir, "Sample_Book_2020.rag.md"), "w", encoding="utf-8") as f:
                f.write(_NO_FOLIO_BUT_TOC_PARSES)
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            with open(_manual_chapter_list_path(resources_dir), "w", encoding="utf-8") as f:
                f.write("# just a blank scaffold, no chapters filled in yet\n")

            client = _fake_gemini_client(
                repair_response=_HAMMACK_TABLE_REPAIR_RESPONSE, classification_response=_CLASSIFICATION_RESPONSE
            )
            status = split_book(resources_dir, gemini_client=client, gemini_model="test-model")

            self.assertIn("OK", status)
            self.assertIn("Gemini", status)
            self.assertEqual(client.models.generate_content.call_count, 2)  # repair, then classification

    def test_attempts_table_repair_even_when_the_toc_partially_parses(self):
        # Real bug (Simon): the TOC parsed to 27 correct entries (with
        # real folio numbers!) -- reason was "no folio tags found in the
        # body", not "no parseable table of contents". A narrower trigger
        # gated on that one exact reason string skipped repair entirely,
        # even though the same rendered table is just as unusable to a
        # human reader. Repair now fires whenever folio tags, PDF
        # outline, and manual template have all failed to produce a
        # split, regardless of the specific reason -- table repair and
        # chapter classification are independent jobs, and both apply
        # here.
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(_NO_FOLIO_BUT_TOC_PARSES)
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)

            client = _fake_gemini_client(
                repair_response=_HAMMACK_TABLE_REPAIR_RESPONSE, classification_response=_CLASSIFICATION_RESPONSE
            )
            split_book(resources_dir, gemini_client=client, gemini_model="test-model")

            self.assertEqual(client.models.generate_content.call_count, 2)
            self.assertTrue(os.path.exists(os.path.join(resources_dir, "Sample_Book_2020.rag.md.bak")))

    def test_repairs_the_toc_table_when_it_is_confirmed_unparseable(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(_UNPARSEABLE_TOC_TEXT)
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)

            client = _fake_gemini_client("placeholder")
            client.models.generate_content.side_effect = [
                MagicMock(text=_TABLE_REPAIR_RESPONSE),  # table repair, tried first
                MagicMock(text=_CLASSIFICATION_RESPONSE),  # classification, tried second
            ]

            status = split_book(resources_dir, gemini_client=client, gemini_model="test-model")

            self.assertIn("OK", status)
            self.assertEqual(client.models.generate_content.call_count, 2)

            backup_path = os.path.join(resources_dir, "Sample_Book_2020.rag.md.bak")
            self.assertTrue(os.path.exists(backup_path))
            with open(backup_path, encoding="utf-8") as f:
                self.assertEqual(f.read(), _UNPARSEABLE_TOC_TEXT)

            # The book split successfully and moved to resources -- the
            # repaired TOC table should be present in its front matter.
            moved_path = os.path.join(resources_dir, "Sample_Book_2020.rag.md")
            with open(os.path.join(notes_dir, "chapters", "00_front_matter.rag.md"), encoding="utf-8") as f:
                self.assertIn("Clean | Table", f.read())
            self.assertTrue(os.path.exists(moved_path))

    def test_repairs_toc_table_even_when_an_existing_manual_template_already_splits_it(self):
        # Real bug (Hayashi): a book can already have a real, filled-in
        # manual chapter_titles.txt that makes result.confident True on
        # its own -- table repair must still run when the printed TOC
        # itself is confirmed broken, since it exists to fix the file as
        # a standalone artifact, independent of whether splitting already
        # succeeded some other way. Classification, unlike table repair,
        # correctly stays skipped here (nothing left for it to do).
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(_UNPARSEABLE_TOC_TEXT)
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            with open(_manual_chapter_list_path(resources_dir), "w", encoding="utf-8") as f:
                f.write("Sets | 4\nLogic | 35\n")

            client = _fake_gemini_client(_TABLE_REPAIR_RESPONSE)
            status = split_book(resources_dir, gemini_client=client, gemini_model="test-model")

            self.assertIn("OK", status)
            self.assertIn("manual", status)
            client.models.generate_content.assert_called_once()  # table repair only
            self.assertTrue(os.path.exists(os.path.join(resources_dir, "Sample_Book_2020.rag.md.bak")))

    def test_skips_table_repair_when_a_backup_already_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            rag_path = os.path.join(notes_dir, "Sample_Book_2020.rag.md")
            with open(rag_path, "w", encoding="utf-8") as f:
                f.write(_UNPARSEABLE_TOC_TEXT)
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            with open(os.path.join(resources_dir, "Sample_Book_2020.rag.md.bak"), "w", encoding="utf-8") as f:
                f.write("already repaired once")

            client = _fake_gemini_client(_CLASSIFICATION_RESPONSE)
            split_book(resources_dir, gemini_client=client, gemini_model="test-model")

            client.models.generate_content.assert_called_once()  # classification only, no repair retry

    def test_gemini_repair_never_attempted_during_dry_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            notes_dir = _book_dir(tmp, "academic_notes")
            os.makedirs(notes_dir)
            with open(os.path.join(notes_dir, "Sample_Book_2020.rag.md"), "w", encoding="utf-8") as f:
                f.write(_UNPARSEABLE_TOC_TEXT)
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)

            client = _fake_gemini_client(_CLASSIFICATION_RESPONSE)
            status = split_book(resources_dir, dry_run=True, gemini_client=client, gemini_model="test-model")

            self.assertIn("SKIP", status)
            client.models.generate_content.assert_not_called()


class TestEnsureChapterTemplate(unittest.TestCase):
    def test_creates_template_when_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            status = ensure_chapter_template(resources_dir)
            self.assertIn("created", status)
            template_path = _manual_chapter_list_path(resources_dir)
            self.assertTrue(os.path.exists(template_path))
            with open(template_path, encoding="utf-8") as f:
                self.assertIn("Sample_Book_2020", f.read())

    def test_does_not_overwrite_an_existing_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            resources_dir = _book_dir(tmp, "academic_resources")
            os.makedirs(resources_dir)
            template_path = _manual_chapter_list_path(resources_dir)
            with open(template_path, "w", encoding="utf-8") as f:
                f.write("Sets | 4\nLogic | 35\n")

            status = ensure_chapter_template(resources_dir)

            self.assertIn("already exists", status)
            with open(template_path, encoding="utf-8") as f:
                self.assertEqual(f.read(), "Sets | 4\nLogic | 35\n")


class TestDiscoverBookDirs(unittest.TestCase):
    def test_finds_only_books_with_a_rag_md_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            has_rag = _book_dir(tmp, "academic_notes", book="Has_Rag_2020")
            os.makedirs(has_rag)
            with open(os.path.join(has_rag, "Has_Rag_2020.rag.md"), "w", encoding="utf-8") as f:
                f.write("content")

            no_rag = _book_dir(tmp, "academic_notes", book="No_Rag_2021")
            os.makedirs(no_rag)

            processed_outputs_dir = os.path.dirname(has_rag)
            dirs = discover_book_dirs(processed_outputs_dir)
            self.assertEqual([os.path.basename(d) for d in dirs], ["Has_Rag_2020"])


if __name__ == "__main__":
    unittest.main()


@pytest.fixture
def verified_cli(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    subdir = "academic_resources/math-camp/textbooks"
    book = hub / subdir / "processed_outputs" / "Fixturé"
    notes = hub / "academic_notes/math-camp/textbooks/processed_outputs" / book.name
    book.mkdir(parents=True)
    notes.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(hub)], check=True)
    subprocess.run(["git", "init", "-q", str(hub / "academic_notes")], check=True)
    monkeypatch.setattr(cli, "_hub_directory", lambda: hub)
    lock = cli.corpus_write_lock
    lock_state = tmp_path / "locks"

    def lease(roots, action):
        assert list(roots) == [hub, hub / "academic_notes"]
        assert action == "textbook split"
        return lock(roots, action, state_dir=lock_state)

    monkeypatch.setattr(cli, "corpus_write_lock", lease)

    def invoke(*flags, name=book.name, verified=True):
        monkeypatch.setattr(sys, "argv", [
            "split_chapters", "--textbook-subdir", subdir, "--book", name,
            "--boundaries", "verified" if verified else "auto", *map(str, flags),
        ])
        return cli.main()

    def inputs(data, rows, *, source_dir=book):
        (source_dir / f"{book.name}.rag.md").write_bytes(data)
        (book / "chapter_boundaries.txt").write_text(
            f"# verified: fixture\n# page-base: index\n# source-sha256: {sp.sha256(data)}\n"
            + "\n".join(f"{title} | {tag}" for title, tag in rows), encoding="utf-8",
        )

    return hub, book, notes, lock_state, invoke, inputs


def _fixture_pages(tags):
    return b"".join(f"<!-- page {tag} -->\nFixture page {tag}.\n".encode() for tag in tags)


def _snapshot_tree(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


def test_verified_discovery_unicode_reports_and_publish(verified_cli, tmp_path, capsys):
    hub, book, notes, _, invoke, inputs = verified_cli
    data = _fixture_pages(range(5))
    inputs(data, [("Contents", 0), ("1 Fixture", 2)])
    before = _snapshot_tree(hub)
    assert invoke("--report", verified=False) == 0
    assert "SKIP" in capsys.readouterr().out
    assert invoke("--report", name=unicodedata.normalize("NFD", book.name)) == 0
    assert "Read-only snapshot" in capsys.readouterr().out
    assert before == _snapshot_tree(hub)
    report = tmp_path / "report.json"
    assert invoke("--report", "--report-json", report) == 0
    preview = sp.read_json(report)
    assert preview["source_sha256"] == sp.sha256(data)
    assert before == _snapshot_tree(hub)
    assert invoke() == 0
    run, = (book / ".split_runs").iterdir()
    result = sp.read_json(run / "result.json")
    assert result["schema"] == "split-result-v1"
    assert result["status"] == "ok"
    assert result["cuts"] == preview["cuts"]
    assert result["source_kind"] == "resources"
    assert list(sorted(p.name for p in (notes / "chapters").iterdir())) == [
        "00a_contents.rag.md", "01_fixture.rag.md",
    ]
    assert (book / f"{book.name}.rag.md").read_bytes() == data


def test_verified_source_candidate_rules(verified_cli):
    _, book, notes, _, invoke, inputs = verified_cli
    data = _fixture_pages(range(2))
    assert invoke("--report") == 0
    inputs(data, [("1 Fixture", 0)], source_dir=notes)
    assert cli.find_merged_source(book).kind == "notes"
    target = book / f"{book.name}.rag.md"
    target.write_bytes(b"different")
    assert invoke() == 2
    assert not (book / ".split_runs").exists()
    target.write_bytes(data)
    assert cli.find_merged_source(book).kind == "resources"
    assert invoke() == 0
    assert target.read_bytes() == (notes / target.name).read_bytes() == data


def test_verified_scaffold_and_report_destinations(verified_cli, tmp_path):
    hub, book, notes, _, invoke, inputs = verified_cli
    assert invoke("--init-template") == 0
    template = book / "chapter_boundaries.txt"
    initial = template.read_bytes()
    assert b"# source-sha256:" in initial
    assert invoke("--init-template") == 0
    assert template.read_bytes() == initial
    assert not (book / ".split_runs").exists()
    with pytest.raises(SystemExit, match="2"):
        invoke("--init-template", "--report")
    inputs(_fixture_pages(range(2)), [("1 Fixture", 0)])
    existing = tmp_path / "existing.json"
    existing.write_text("existing")
    for folder in (notes, book, tmp_path / "chapters", tmp_path / ".split_runs"):
        folder.mkdir(exist_ok=True)
        with pytest.raises(SystemExit, match="2"):
            invoke("--report", "--report-json", folder / "report.json")
    with pytest.raises(SystemExit, match="2"):
        invoke("--report", "--report-json", existing)
    assert existing.read_text() == "existing"


def test_hayashi_shaped_anchors_gaps_and_pin(verified_cli, tmp_path):
    _, book, _, _, invoke, inputs = verified_cli
    rows = list(zip(
        ["Table of Contents", "Preface", *[f"{i} Fixture" for i in range(1, 11)]],
        [0, 14, 19, 104, 202, 274, 339, 381, 461, 523, 573, 639],
    ))
    original = _fixture_pages(t for t in range(650) if not (215 <= t <= 319 or t in {461, 573}))
    inputs(original, rows)
    report = tmp_path / "missing.json"
    assert invoke("--report", "--report-json", report) == 2
    reasons = sp.read_json(report)["reasons"][0]
    assert "tag 274 missing; nearest below 214, above 320" in reasons
    assert "tag 461 missing" in reasons and "tag 573 missing" in reasons
    assert not (book / ".split_runs").exists()
    recovered = _fixture_pages([0, *range(12, 650)])
    inputs(recovered, rows)
    target = book / f"{book.name}.rag.md"
    target.write_bytes(recovered + b"pin failure")
    assert invoke() == 2
    assert not (book / ".split_runs").exists()
    inputs(recovered, rows)
    assert invoke() == 0
    run, = (book / ".split_runs").iterdir()
    result = sp.read_json(run / "result.json")
    assert result["status"] == "ok"
    assert result["non_boundary_gaps"] == [[1, 11]]
    assert result["warnings"]
    assert [c["filename"] for c in result["cuts"][:3]] == [
        "00a_table_of_contents.rag.md", "00b_preface.rag.md", "01_fixture.rag.md",
    ]


def test_live_contention_explicit_retry_and_lock_order(verified_cli, monkeypatch, capsys):
    hub, book, notes, lock_state, invoke, inputs = verified_cli
    inputs(_fixture_pages(range(3)), [("1 Fixture", 0)], source_dir=notes)
    trace = []
    scan = sp.unfinished_runs
    journal = sp._journal
    lease = cli.corpus_write_lock

    @contextmanager
    def traced_lease(roots, action):
        with lease(roots, action):
            trace.append("acquire")
            yield

    def traced_scan(path):
        trace.append("scan")
        return scan(path)

    def traced_journal(*args, **kwargs):
        trace.append("journal")
        return journal(*args, **kwargs)

    monkeypatch.setattr(cli, "corpus_write_lock", traced_lease)
    monkeypatch.setattr(sp, "unfinished_runs", traced_scan)
    monkeypatch.setattr(sp, "_journal", traced_journal)
    from core.env.corpus_write_lock import corpus_write_lock

    with corpus_write_lock([hub, hub / "academic_notes"], "fixture image description", state_dir=lock_state):
        before = _snapshot_tree(hub)
        assert invoke(verified=False) == invoke() == 2
        out = capsys.readouterr().out
        assert "fixture image description" in out and str(os.getpid()) in out
        assert before == _snapshot_tree(hub)
        assert trace == []
        assert invoke("--report") == 0
    trace.clear()
    assert invoke() == 0
    assert trace[:3] == ["acquire", "scan", "journal"]
    trace.clear()
    assert invoke(verified=False) == 0
    assert trace == ["acquire", "scan"]
    assert "SKIP" in capsys.readouterr().out


def test_mid_run_contender_and_retry(verified_cli, monkeypatch):
    hub, book, _, _, _, inputs = verified_cli
    inputs(_fixture_pages(range(3)), [("1 Fixture", 0)])
    args = Namespace(
        report=False, audit_index=False, init_template=False, abandon_run=None,
        textbook_subdir="academic_resources/math-camp/textbooks", book=book.name,
        boundaries="verified", source=None, allow_gemini_repair=False, report_json=None,
    )
    entered, resume = threading.Event(), threading.Event()
    scan = sp.unfinished_runs

    def pause(path):
        entered.set()
        assert resume.wait(10)
        return scan(path)

    monkeypatch.setattr(sp, "unfinished_runs", pause)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(cli._run, args, hub)
        try:
            assert entered.wait(10)
            contender = Namespace(**vars(args))
            contender.boundaries = "auto"
            assert cli._run(contender, hub)[0] == 2
        finally:
            resume.set()
        assert first.result(10)[0] == 0
    run, = (book / ".split_runs").iterdir()
    assert sp.journal_state(run) == "done"
    assert cli._run(contender, hub)[0] == 0


def test_audit_paths_and_unavailable(verified_cli, capsys):
    from core.indexer import index_card

    hub, book, notes, _, invoke, inputs = verified_cli
    data = _fixture_pages(range(2))
    inputs(data, [("1 Fixture", 0)])
    chapters = notes / "chapters"
    chapters.mkdir()
    (chapters / "old.rag.md").write_bytes(b"old")
    assert invoke() == 0
    capsys.readouterr()
    assert invoke("--audit-index") == 3
    out = capsys.readouterr().out
    assert "AUDIT-UNAVAILABLE" in out and "STALE-CARDS" not in out
    prefix = chapters.relative_to(hub).as_posix()
    old, missing = f"{prefix}/old.rag.md", f"{prefix}/missing.rag.md"
    cards = [{"path": old}, {"rag_md_path": missing}, {"path": "old.rag.md"},
             {"path": f"{prefix}/01_fixture.rag.md", "content_hash": "stale"},
             {"path": prefix.replace(book.name, "Other") + "/old.rag.md"}]
    index_card.save_shard(str(hub), "math-camp", cards)
    before = _snapshot_tree(hub)
    assert invoke("--audit-index") == 2
    out = capsys.readouterr().out
    assert "STALE-CARDS 2" in out and old in out and missing in out
    assert "CONTENT-CHANGED" in out and "/Other/" not in out
    assert before == _snapshot_tree(hub)
    index_card.save_shard(str(hub), "math-camp", cards[2:])
    assert invoke("--audit-index") == 0
    assert "STALE-CARDS 0" in capsys.readouterr().out
    Path(index_card.shard_path(str(hub), "math-camp")).write_text("{corrupt")
    assert invoke("--audit-index") == 3
    assert "STALE-CARDS" not in capsys.readouterr().out


def test_wrong_auto_precedence_and_golden_first_split(verified_cli, tmp_path, monkeypatch, capsys):
    _, book, notes, _, invoke, inputs = verified_cli
    data = _CONFIDENT_BOOK_TEXT.replace(
        "<!-- page 4 -->", "<!-- page 3 -->\nVerified opening.\n<!-- page 4 -->"
    ).encode()
    inputs(data, [("1 Sets", 3), ("2 Logic", 35)], source_dir=notes)
    from core.env import gemini_utils

    def unexpected(*args, **kwargs):
        pytest.fail("verified mode attempted to construct a Gemini client")

    monkeypatch.setattr(gemini_utils, "get_gemini_client", unexpected)
    assert invoke("--init-template") == 0
    assert "Kept existing" in capsys.readouterr().out
    report = tmp_path / "cuts.json"
    assert invoke("--report", "--report-json", report, "--allow-gemini-repair") == 0
    preview = sp.read_json(report)
    assert preview["auto_comparison"]["method"] == "folio tags"
    assert preview["auto_comparison"]["differing_entries"] == [
        {"title": "1 Sets", "tag": 3, "auto_offset": data.index(b"<!-- page 4 -->")}
    ]
    assert invoke(verified=False) == 0
    chapters = notes / "chapters"
    golden = {
        "00_front_matter.rag.md": data[:data.index(b"<!-- page 4 -->")],
        "01_sets.rag.md": data[data.index(b"<!-- page 4 -->"):data.index(b"<!-- page 35 -->")],
        "02_logic.rag.md": data[data.index(b"<!-- page 35 -->"):],
    }
    assert sorted(p.name for p in chapters.iterdir()) == sorted(golden)
    for name, content in golden.items():
        assert (chapters / name).read_bytes() == content.replace(b"\n", os.linesep.encode())
    assert not (notes / f"{book.name}.rag.md").exists()
    assert (book / f"{book.name}.rag.md").read_bytes() == data
    assert invoke("--allow-gemini-repair") == 0
    assert (chapters / "01_sets.rag.md").read_bytes().startswith(b"<!-- page 3 -->")


def test_auto_refuses_active_run_and_pointer_but_not_aborted(verified_cli, capsys):
    _, book, notes, _, invoke, inputs = verified_cli
    data = _CONFIDENT_BOOK_TEXT.encode()
    inputs(data, [("1 Sets", 4), ("2 Logic", 35)], source_dir=notes)
    run = book / ".split_runs" / "fixture-run"
    run.mkdir(parents=True)
    sp._journal(run, "swapping")
    assert invoke(verified=False) == 2
    assert "REFUSED unfinished" in capsys.readouterr().out
    assert not (notes / "chapters").exists()
    sp._journal(run, "aborted")
    pointer = book / "split_source.json"
    sp._write_json(pointer, {"promoted": False})
    assert invoke(verified=False) == 2
    assert "REFUSED derivative pointer" in capsys.readouterr().out
    pointer.unlink()
    assert invoke(verified=False) == 0
    assert (notes / "chapters" / "01_sets.rag.md").is_file()


def test_audit_classification_and_walkers(verified_cli, capsys):
    from core.course_materials.classify import discover
    from core.indexer import index_card, index_search, markdown_sources, reconcile

    hub, book, notes, _, invoke, inputs = verified_cli
    inputs(_fixture_pages(range(4)), [("1 Fixture", 0), ("2 Fixture", 2)])
    chapters = notes / "chapters"
    chapters.mkdir()
    (chapters / "stale.rag.md").write_bytes(b"previous")
    sibling = notes.with_name(notes.name + ".backup-fixture") / "chapters"
    sibling.mkdir(parents=True)
    (sibling / "outside.rag.md").write_bytes(b"outside")
    assert invoke() == 0
    run, = (book / ".split_runs").iterdir()
    result = sp.read_json(run / "result.json")
    assert result["removed"] == ["stale.rag.md"]
    assert result["external_backups"] == [str(sibling.parent)]
    root = str(hub)
    course = "math-camp"
    index_card.save_shard(root, course, [{
        "doc_type": "textbook", "file_id": "fixture",
        "rag_md_path": (notes / f"{book.name}.rag.md").relative_to(hub).as_posix(),
    }])
    classification = markdown_sources.classify_markdown(root, course)
    rows = {row["path"]: row["classification"] for row in classification}
    assert all(rows[p.relative_to(hub).as_posix()] == "generated_companion"
               for p in chapters.iterdir())
    assert rows[(sibling / "outside.rag.md").relative_to(hub).as_posix()] == "unknown_origin"
    walkers = [
        markdown_sources._iter_notes(root, course, None),
        (item[-1] for item in index_search._textbook_book_dirs(root, course)),
        reconcile.snapshot(root),
        discover(root, course),
    ]
    for paths in walkers:
        items = list(paths)
        assert items
        assert all(".split_runs" not in str(path) for path in items)
    assert invoke("--audit-index") == 0
    assert "UNKNOWN-ORIGIN-BACKUPS 1" in capsys.readouterr().out


def test_cameron_verified_cuts_ignore_outline_decoy(verified_cli, tmp_path, monkeypatch):
    _, _, notes, _, invoke, inputs = verified_cli
    data = _fixture_pages(range(381)).replace(b"Fixture page 379.\n", b"\n")
    rows = [("1 Overview", 26), ("10 Numerical Optimization", 359),
            ("Part III Simulation Based Methods", 378), ("11 Bootstrap Methods", 380)]
    inputs(data, rows)
    pdf = tmp_path / "decoy.pdf"
    _write_pdf_with_outline(pdf, [("1 Overview", 28), ("10 Numerical Optimization", 359),
                                  ("11 Bootstrap Methods", 380)], num_pages=381)
    monkeypatch.setattr(cli, "_locate_source_pdf", lambda book: str(pdf))
    report = tmp_path / "outline.json"
    assert invoke("--report", "--report-json", report) == 0
    result = sp.read_json(report)
    comparison = result["auto_comparison"]
    assert comparison["method"] == "PDF outline"
    assert comparison["differing_entries"][0] == {
        "title": "1 Overview", "tag": 26, "auto_offset": data.index(b"<!-- page 28 -->"),
    }
    assert invoke() == 0
    chapters = notes / "chapters"
    assert (chapters / "01_overview.rag.md").read_bytes().startswith(b"<!-- page 26 -->")
    chapter_10 = (chapters / "10_numerical_optimization.rag.md").read_bytes()
    assert chapter_10 == data[data.index(b"<!-- page 359 -->"):data.index(b"<!-- page 378 -->")]
    divider = (chapters / "10a_part_iii_simulation_based_methods.rag.md").read_bytes()
    assert divider.endswith(b"<!-- page 379 -->\n\n")
    assert (chapters / "11_bootstrap_methods.rag.md").read_bytes().startswith(b"<!-- page 380 -->")
    assert b"".join(p.read_bytes() for p in sorted(chapters.iterdir())) == data


def test_verified_derivative_leaves_card_and_metadata_bytes_alone(verified_cli, tmp_path, monkeypatch):
    hub, book, notes, _, invoke, inputs = verified_cli
    data = _fixture_pages(range(2))
    inputs(data, [("1 Fixture", 0)])
    scratch = tmp_path / "recovered.rag.md"
    scratch.write_bytes(data)
    canonical = book / f"{book.name}.rag.md"
    metadata = book / "metadata.json"
    metadata.write_bytes(b'{"fixture": true}\n')
    shard = hub / ".index" / "math-camp.json"
    shard.parent.mkdir()
    shard.write_bytes(b"[]\n")
    preserved = {p: p.read_bytes() for p in (canonical, metadata, shard)}
    canonical.write_bytes(b"superseded fixture")
    preserved[canonical] = canonical.read_bytes()
    run = subprocess.run
    git_commands = []

    def trace_git(command, *args, **kwargs):
        git_commands.append(command)
        return run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", trace_git)
    assert invoke("--source", scratch) == 0
    assert git_commands and all(cmd[0] == "git" and "rev-parse" in cmd for cmd in git_commands)
    assert {p: p.read_bytes() for p in preserved} == preserved
    assert scratch.read_bytes() == data
    assert invoke(verified=False) == 2
    assert (notes / "chapters" / "01_fixture.rag.md").read_bytes() == data
