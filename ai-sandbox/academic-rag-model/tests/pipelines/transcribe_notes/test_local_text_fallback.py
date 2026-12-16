"""--keep-local-text-for-bounced: pages the model refused (copyright recitation filter) keep their local text.

Regression for .agent-reports/bugs/20261215-125500-journal-articles-tier3-routing follow-up: 5 journal PDFs stayed
unconverted because commercial-publisher cards were blocked and submit_doc waits on bounced cards forever."""
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import fitz

from pipelines.transcribe_notes.agent_submit import submit_doc
from pipelines.transcribe_notes.agent_work import (
    _AGENT_OUTPUT_HEADER, ManifestEntry, doc_work_dir, load_manifest, save_manifest,
)

TN = "pipelines.transcribe_notes.transcribe_notes"
BLOCKED = "blocked by content safety filter (RECITATION)"


def _write_text_pdf(path: str, pages: int = 2, producer: str | None = None) -> None:
    doc = fitz.open()
    for i in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((72, 72), f"Local prose for page {i} about trial design and value of information.")
    if producer:
        doc.set_metadata({"producer": producer})
    doc.save(path)
    doc.close()


class TestKeepLocalTextForBounced(unittest.TestCase):
    def _run(self, tier="batch", producer=None, **kw):
        with tempfile.TemporaryDirectory() as hub:
            pdf = os.path.join(hub, "econ", "paper.pdf")
            os.makedirs(os.path.dirname(pdf))
            _write_text_pdf(pdf, producer=producer)
            doc_dir = doc_work_dir(hub, "run-1", "paper")
            os.makedirs(doc_dir)
            with open(os.path.join(doc_dir, "task-0001.md"), "w", encoding="utf-8") as f:
                f.write(f"# card\n\n{_AGENT_OUTPUT_HEADER}\n\n")  # a staged card the agent left empty
            save_manifest(doc_dir, [ManifestEntry(
                task_id="task-0001", tier=tier, pages=[1, 2], status="bounced", bounce_reason=BLOCKED)])
            written = {}

            def fake_write(md_path, frontmatter, final_md, *_args, **_kwargs):
                os.makedirs(os.path.dirname(md_path), exist_ok=True)
                with open(md_path, "w", encoding="utf-8") as f:
                    f.write(frontmatter + final_md)
                written["md"] = frontmatter + final_md

            with patch(f"{TN}._write_markdown_and_index", side_effect=fake_write):
                status = submit_doc(hub, hub, "run-1", "paper", pdf, MagicMock(), None, force_vision=True, **kw)
            return status, written.get("md"), load_manifest(doc_dir)

    def test_default_leaves_bounced_cards_incomplete(self):
        status, md, _ = self._run(journal_profile=True, check_math_notation=False)
        self.assertTrue(status.startswith("incomplete"))
        self.assertIsNone(md)

    def test_flag_keeps_local_text_and_records_the_pages(self):
        status, md, entries = self._run(journal_profile=True, check_math_notation=False,
                                        keep_local_for_bounced=True)
        self.assertEqual(status, "complete")
        assert md is not None
        self.assertIn("Local prose for page 1", md)
        self.assertIn("Local prose for page 2", md)
        self.assertIn("local_text_pages", md)
        self.assertEqual(entries[0].status, "submitted")
        self.assertIn("local text kept", entries[0].bounce_reason or "")

    def test_tier3_cards_are_never_replaced_by_local_text(self):
        status, _md, entries = self._run(tier="tier3", journal_profile=True, check_math_notation=False,
                                        keep_local_for_bounced=True)
        self.assertTrue(status.startswith("incomplete"))
        self.assertEqual(entries[0].status, "bounced")

    def test_not_applied_outside_the_journal_profile(self):
        status, _, entries = self._run(keep_local_for_bounced=True)
        self.assertTrue(status.startswith("incomplete"))
        self.assertEqual(entries[0].status, "bounced")

    def test_ocr_scans_are_not_trusted(self):
        status, _, entries = self._run(producer="ABBYY FineReader 9.0", journal_profile=True,
                                       check_math_notation=False, keep_local_for_bounced=True)
        self.assertTrue(status.startswith("incomplete"))
        self.assertEqual(entries[0].status, "bounced")


if __name__ == "__main__":
    unittest.main()
