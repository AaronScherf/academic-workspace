"""A passage's page range includes the page it starts on; stored ranges update without re-embedding."""
from __future__ import annotations

import subprocess

from core.indexer.chunk_index import _page_markers, _page_range_for_span, load_chunks, save_chunks
from tests.core.indexer.test_chunk_parent_passages import _book, _client, _run
from tools.refresh_page_ranges import refresh

BODY = "<!-- page 44 -->\n\nA.\n\nB starts here.\n\n<!-- page 45 -->\n\nC."


def _range(start_at: str, end_at: str | None = None, body: str = BODY):
    end = len(body) if end_at is None else body.index(end_at)
    return _page_range_for_span(body.index(start_at), end, _page_markers(body), body)


def test_passage_crossing_a_page_keeps_its_starting_page():
    assert _range("B starts") == [44, 45]


def test_passage_starting_at_a_marker_does_not_take_the_previous_page():
    assert _range("<!-- page 45") == [45, 45]
    assert _range("\n\n<!-- page 45") == [45, 45]


def test_trailing_marker_with_no_text_after_it_adds_no_page():
    assert _range("B starts", "C.") == [44, 44]


def test_refresh_rewrites_only_page_ranges(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    card = _book(tmp_path, "<!-- page 3 -->\n\n# Alpha\n\n" + "alpha words here. " * 9)
    _run(tmp_path, card, _client())
    stored = load_chunks(str(tmp_path), "econ")
    right = [c["page_range"] for c in stored]
    save_chunks(str(tmp_path), "econ", [{**c, "page_range": [99, 99]} for c in stored])

    assert refresh(str(tmp_path), apply=False)["changed"] == len(stored)
    assert load_chunks(str(tmp_path), "econ")[0]["page_range"] == [99, 99]
    assert refresh(str(tmp_path), apply=True)["changed"] == len(stored)
    after = load_chunks(str(tmp_path), "econ")
    assert [c["page_range"] for c in after] == right
    assert [c["embedding"] for c in after] == [c["embedding"] for c in stored]
