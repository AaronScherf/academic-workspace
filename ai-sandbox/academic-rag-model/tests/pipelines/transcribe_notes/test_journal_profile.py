"""Journal-article routing profile: publisher PDFs reach local extraction (tier 1/2) instead of tier 3.

Regression for .agent-reports/bugs/20261215-125500-journal-articles-tier3-routing: 42/48 real journal PDFs
were rejected by the note-oriented metadata gate, and accented author names counted as corruption."""
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from pipelines.transcribe_notes.transcribe_notes import (
    has_reliable_pagination,
    has_trusted_journal_pagination,
    page_looks_defective,
)

TN = "pipelines.transcribe_notes.transcribe_notes"
PROSE = "Referees " + " ".join(["José", "Müller", "Zürich", "Núñez", "Françoise", "Håkan"]) * 2 + " reported results."


class TestTrustedJournalPagination(unittest.TestCase):
    def test_publisher_producers_are_trusted(self):
        for prod in ("Acrobat Distiller 8.1.0", "Adobe PDF Library 15.0", "PDFlib+PDI 9.0.6", "Elsevier"):
            md = {"/Producer": prod}
            self.assertFalse(has_reliable_pagination(md))
            self.assertTrue(has_trusted_journal_pagination(md), prod)

    def test_missing_metadata_is_trusted(self):
        self.assertTrue(has_trusted_journal_pagination(None))
        self.assertTrue(has_trusted_journal_pagination({}))

    def test_messy_tablet_exports_stay_rejected(self):
        for prod in ("Nebo", "MyScript", "Microsoft® OneNote® for Microsoft 365"):
            self.assertFalse(has_trusted_journal_pagination({"/Producer": prod}), prod)

    def test_ocr_scans_stay_rejected(self):
        for md in ({"/Creator": "ABBYY FineReader 9.0", "/Producer": "iTextSharp"},
                   {"/Creator": "Acrobat 5.0 Paper Capture Plug-in"},
                   {"/Producer": "ocrmypdf 15"}):
            self.assertFalse(has_trusted_journal_pagination(md), md)


class TestAccentedProse(unittest.TestCase):
    def test_accented_names_flag_by_default_but_not_in_journal_profile(self):
        self.assertTrue(page_looks_defective(PROSE, check_math_notation=False))
        self.assertFalse(page_looks_defective(PROSE, check_math_notation=False, allow_accented_prose=True))

    def test_symbol_font_parentheses_still_flagged(self):
        garbled = "where f ðxÞ and g ðyÞ with h ðzÞ and k ðwÞ"
        self.assertTrue(page_looks_defective(garbled, check_math_notation=False, allow_accented_prose=True))

    def test_private_use_glyphs_still_flagged(self):
        pua = "alpha  beta  gamma  delta "
        self.assertTrue(page_looks_defective(pua, check_math_notation=False, allow_accented_prose=True))

    def test_standalone_accented_garbage_still_flagged(self):
        junk = "\n".join(["Õ", "«", "Õ", "«", "Õ"])
        self.assertTrue(page_looks_defective(junk, check_math_notation=False, allow_accented_prose=True))

    def test_copyright_and_section_signs_are_benign(self):
        text = "© 2019 Elsevier. See § 3 and ¶ 2 and © again and § 4 and ¶ 5."
        self.assertFalse(page_looks_defective(text, check_math_notation=False, allow_accented_prose=True))


class TestProcessPdfJournalProfile(unittest.TestCase):
    def _run(self, metadata, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = os.path.join(tmp, "econ", "paper.pdf")
            os.makedirs(os.path.dirname(pdf))
            with open(pdf, "wb") as f:
                f.write(b"%PDF-1.4 mock")
            reader = MagicMock()
            reader.pages = [MagicMock()]
            reader.metadata = metadata
            with patch("pypdf.PdfReader", return_value=reader), \
                    patch(f"{TN}.extract_all_page_texts", return_value=[PROSE]), \
                    patch(f"{TN}._write_markdown_and_index") as write:
                from pipelines.transcribe_notes.transcribe_notes import process_pdf
                process_pdf(pdf, None, None, tmp, driver=MagicMock(), **kw)
            return write.called

    def test_publisher_pdf_with_accents_goes_to_tier1(self):
        self.assertTrue(self._run({"/Producer": "Acrobat Distiller 8.1.0"},
                                  journal_profile=True, check_math_notation=False))

    def test_default_profile_does_not_use_local_extraction(self):
        with self.assertRaises(Exception):
            self._run({"/Producer": "Acrobat Distiller 8.1.0"}, check_math_notation=False)


if __name__ == "__main__":
    unittest.main()


class TestJournalHybridThreshold(unittest.TestCase):
    """1 defective page of 7 is 14%: over the notes threshold (10%), within the journal one (15%)."""

    def _batches(self, **kw):
        bad = "alpha  beta  gamma  delta "
        texts = [bad] + ["Clean prose about trial design."] * 6
        with tempfile.TemporaryDirectory() as tmp:
            pdf = os.path.join(tmp, "econ", "paper.pdf")
            os.makedirs(os.path.dirname(pdf))
            with open(pdf, "wb") as f:
                f.write(b"%PDF-1.4 mock")
            reader = MagicMock()
            reader.pages = [MagicMock() for _ in texts]
            reader.metadata = {"/Producer": "Acrobat Distiller 8.1.0"}
            driver = MagicMock()
            driver.transcribe_batch.return_value = {1: "fixed"}
            with patch("pypdf.PdfReader", return_value=reader), \
                    patch(f"{TN}.extract_all_page_texts", return_value=texts), \
                    patch(f"{TN}._write_markdown_and_index"):
                from pipelines.transcribe_notes.transcribe_notes import process_pdf
                process_pdf(pdf, None, None, tmp, driver=driver, check_math_notation=False, **kw)
            return [c.args[2] for c in driver.transcribe_batch.call_args_list]

    def test_journal_profile_repairs_only_the_bad_page(self):
        self.assertEqual(self._batches(journal_profile=True), [[1]])

    def test_journal_threshold_is_above_the_notes_threshold(self):
        from pipelines.transcribe_notes import transcribe_notes as tn
        self.assertEqual(tn._MAX_DEFECT_RATIO_FOR_HYBRID, 0.10)
        self.assertEqual(tn._MAX_DEFECT_RATIO_FOR_HYBRID_JOURNAL, 0.15)
