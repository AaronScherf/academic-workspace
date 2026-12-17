"""Retry of needs_indexing cards for journal-article transcripts (the layout `index_search rebuild --file` rejects)."""
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import fitz

from core.indexer.index_card import (
    compute_content_hash, compute_file_id, load_shard, make_failure_card, save_shard,
)
from pipelines.convert_journal_articles import reindex

COURSE = "voi-trial-design"


def _generated(file_id, path, **_kw):
    return {"file_id": file_id, "path": path, "course": COURSE, "doc_type": "journal_article",
            "title": "Real title", "summary": "A real summary.", "tags": [], "level": None,
            "has_solutions": False, "page_count": 2, "embedding": [0.1, 0.2], "embedding_model": "m",
            "source_updated_at": "2026-12-16T00:00:00Z", "content_hash": "h", "needs_indexing": False,
            "source_pdf_path": None, "source_asset_path": None, "offering_label": None, "rag_md_path": None}


class TestReindex(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        self.base = os.path.join(self.root, "journal-articles", COURSE)
        os.makedirs(os.path.join(self.base, "processed_outputs"))

    def _paper(self, name, **card_extra):
        pdf = os.path.join(self.base, f"{name}.pdf")
        doc = fitz.open()
        for i in range(2):
            doc.new_page().insert_text((72, 72), f"{name} page {i}")
        doc.save(pdf)
        doc.close()
        md = os.path.join(self.base, "processed_outputs", f"{name}.md")
        with open(md, "w", encoding="utf-8") as f:
            f.write(f"Transcript of {name}")
        rel = lambda p: os.path.relpath(p, self.root).replace(os.sep, "/")
        card = make_failure_card(compute_file_id(pdf), rel(md), rel(pdf), COURSE, "journal_article",
                                 content_hash=compute_content_hash(md))
        card.update(card_extra)
        return card

    def _save(self, cards):
        save_shard(self.root, COURSE, cards)

    def test_plan_lists_failure_cards_and_calls_nothing(self):
        self._save([self._paper("a"), self._paper("b")])
        with patch.object(reindex, "generate_index_card") as gen:
            p = reindex.plan(self.root)
        gen.assert_not_called()
        self.assertEqual(p["estimated_paid_cards"], 2)
        self.assertEqual(p["skipped"], [])

    def test_retry_replaces_the_stub_and_keeps_identity_fields(self):
        stub = self._paper("a", doi="10.1/x", title_from_sidecar="T")
        other = _generated("zzz", "other.md")  # a healthy card must be untouched
        self._save([stub, other])
        with patch.object(reindex, "generate_index_card", side_effect=_generated):
            result = reindex.retry_all(self.root, MagicMock())
        self.assertEqual(result["applied"], 1)
        cards = {c["file_id"]: c for c in load_shard(self.root, COURSE)}
        new = cards[stub["file_id"]]
        self.assertFalse(new["needs_indexing"])
        self.assertEqual(new["summary"], "A real summary.")
        self.assertEqual(new["doi"], "10.1/x")
        self.assertEqual(new["source_pdf_path"], stub["source_pdf_path"])
        self.assertEqual(new["page_count"], 2)
        self.assertEqual(cards["zzz"], other)

    def test_failed_generation_keeps_the_stub_and_continues(self):
        a, b = self._paper("a"), self._paper("b")
        self._save([a, b])

        def flaky(file_id, path, **_kw):
            if path.endswith("a.md"):
                raise RuntimeError("boom")
            return _generated(file_id, path)

        with patch.object(reindex, "generate_index_card", side_effect=flaky):
            result = reindex.retry_all(self.root, MagicMock())
        self.assertEqual(result["applied"], 1)
        self.assertEqual(len(result["failed"]), 1)
        cards = {c["file_id"]: c for c in load_shard(self.root, COURSE)}
        self.assertTrue(cards[a["file_id"]]["needs_indexing"])
        self.assertFalse(cards[b["file_id"]]["needs_indexing"])

    def test_mismatched_pdf_or_missing_markdown_is_skipped_not_called(self):
        wrong = self._paper("a")
        wrong["file_id"] = "0" * 16
        gone = self._paper("b")
        os.remove(os.path.join(self.root, *gone["path"].split("/")))
        self._save([wrong, gone])
        with patch.object(reindex, "generate_index_card") as gen:
            p = reindex.plan(self.root)
            result = reindex.retry_all(self.root, MagicMock())
        gen.assert_not_called()
        self.assertEqual(p["estimated_paid_cards"], 0)
        self.assertEqual(len(p["skipped"]), 2)
        self.assertEqual(result["applied"], 0)

    def test_cap_refuses_before_any_call(self):
        self._save([self._paper("a"), self._paper("b"), self._paper("c")])
        with patch.object(reindex, "generate_index_card") as gen:
            with self.assertRaises(ValueError):
                reindex.retry_all(self.root, MagicMock(), max_paid=2)
        gen.assert_not_called()

    def test_journal_doc_types_are_passed_to_generation(self):
        self._save([self._paper("a")])
        with patch.object(reindex, "generate_index_card", side_effect=_generated) as gen:
            reindex.retry_all(self.root, MagicMock())
        self.assertEqual(gen.call_args.kwargs["known_doc_types"], frozenset({"journal_article"}))


if __name__ == "__main__":
    unittest.main()
