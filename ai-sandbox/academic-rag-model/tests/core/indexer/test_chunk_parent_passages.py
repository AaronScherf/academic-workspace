"""Textbook passages from the reading copy: vector reuse, stable ids, staleness, search dedupe."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from core.indexer.audit import MarkdownIndexTarget, audit_markdown_index
from core.indexer.chunk_index import chunk, generate_chunks_for_file, load_chunks
from core.indexer.index_card import compute_content_hash, save_shard
from core.indexer.index_search import search_passages

BOOK = "academic_resources/econ/textbooks/processed_outputs/Book"
CHAPTERS = "academic_notes/econ/textbooks/processed_outputs/Book/chapters"
ALPHA = "# Alpha\n\n" + "alpha text about preferences. " * 5
BETA = "# Beta\n\n![](img.png)\n\n" + "beta text about utility. " * 5
DESCRIBED = BETA.replace("![](img.png)", "![](img.png)\n\n> **Image description:** A curve.\nIt slopes down.")


def _client(vector=(1.0, 0.0, 0.0)):
    client = MagicMock()
    response = MagicMock()
    response.embeddings = [MagicMock(values=list(vector) + [0.0] * (768 - len(vector)))]
    client.models.embed_content.return_value = response
    return client


def _calls(client) -> int:
    return client.models.embed_content.call_count


def _write(hub: Path, rel: str, text: str) -> str:
    path = hub / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return compute_content_hash(str(path))


def _card(hub: Path, file_id: str, rel: str, text: str, **extra) -> dict:
    card = {
        "file_id": file_id, "path": rel, "course": "econ", "doc_type": "textbook",
        "content_hash": _write(hub, rel, text), "embedding": [1.0, 0.0] + [0.0] * 766, "summary": "s",
    }
    card.update(extra)
    return card


def _book(hub: Path, text: str = ALPHA + "\n\n" + BETA) -> dict:
    card = _card(hub, "book", f"{BOOK}/Book.md", text)
    save_shard(str(hub), "econ", [card])
    return card


def _run(hub: Path, card: dict, client=None):
    client = client or _client()
    generate_chunks_for_file(str(hub), "econ", card, client)
    return client, [c for c in load_chunks(str(hub), "econ") if c["file_id"] == card["file_id"]]


def test_textbook_passages_come_from_the_reading_copy(tmp_path):
    card = _book(tmp_path)
    _write(tmp_path, f"{BOOK}/Book.rag.md", ALPHA + "\n\n" + DESCRIBED)
    _, chunks = _run(tmp_path, card)
    assert "Image description" in chunks[1]["text"]
    assert chunks[1]["content_hash"] == card["content_hash"]


def test_new_reading_copy_rechunks_and_embeds_only_changed_passages(tmp_path):
    card = _book(tmp_path)
    _run(tmp_path, card)
    _write(tmp_path, f"{BOOK}/Book.rag.md", ALPHA + "\n\n" + DESCRIBED)
    client, chunks = _run(tmp_path, card)
    assert _calls(client) == 1
    assert "A curve." in chunks[1]["text"]
    client, _ = _run(tmp_path, card)
    assert _calls(client) == 0


def test_passage_that_only_gained_a_description_keeps_its_id(tmp_path):
    card = _book(tmp_path)
    _, before = _run(tmp_path, card)
    _write(tmp_path, f"{BOOK}/Book.rag.md", ALPHA + "\n\n" + DESCRIBED)
    _, after = _run(tmp_path, card)
    assert [c["chunk_id"] for c in after] == [c["chunk_id"] for c in before]


def test_changed_or_new_passage_never_takes_an_old_id(tmp_path):
    card = _book(tmp_path)
    _, before = _run(tmp_path, card)
    new = "# New\n\n" + "a passage inserted in front. " * 5
    rewritten = "# Beta\n\n" + "completely different words here. " * 5
    card = _book(tmp_path, new + "\n\n" + ALPHA + "\n\n" + rewritten)
    _, after = _run(tmp_path, card)
    old_ids = {c["chunk_id"]: c["text"] for c in before}
    assert after[1]["chunk_id"] == before[0]["chunk_id"]
    assert after[0]["chunk_id"] not in old_ids
    assert after[2]["chunk_id"] not in old_ids
    assert len({c["chunk_id"] for c in after}) == 3


def test_identical_text_in_another_file_is_not_embedded_again(tmp_path):
    book = _book(tmp_path)
    chapter = _card(tmp_path, "ch01", f"{CHAPTERS}/01_one.md", ALPHA + "\n\n" + BETA,
                    companion_of_file_id="book", companion_role="chapter")
    save_shard(str(tmp_path), "econ", [book, chapter])
    _run(tmp_path, book)
    client, chunks = _run(tmp_path, chapter)
    assert _calls(client) == 0
    assert [c["chunk_id"] for c in chunks] == ["ch01-000", "ch01-001"]


def test_vector_from_another_model_is_not_reused(tmp_path):
    book = _book(tmp_path)
    _run(tmp_path, book)
    stored = load_chunks(str(tmp_path), "econ")
    for c in stored:
        c["embedding_model"] = "other"
    from core.indexer.chunk_index import save_chunks
    save_chunks(str(tmp_path), "econ", stored)
    chapter = _card(tmp_path, "ch01", f"{CHAPTERS}/01_one.md", ALPHA)
    save_shard(str(tmp_path), "econ", [book, chapter])
    client, _ = _run(tmp_path, chapter)
    assert _calls(client) == 1


def test_front_matter_chapter_gets_no_passages(tmp_path):
    chapter = _card(tmp_path, "ch00", f"{CHAPTERS}/00_front_matter.md", ALPHA,
                    companion_of_file_id="book", companion_role="chapter")
    save_shard(str(tmp_path), "econ", [chapter])
    client, chunks = _run(tmp_path, chapter)
    assert chunks == [] and _calls(client) == 0


def test_dry_run_counts_reused_and_needed_embeddings_without_writing(tmp_path):
    card = _book(tmp_path)
    _run(tmp_path, card)
    _write(tmp_path, f"{BOOK}/Book.rag.md", ALPHA + "\n\n" + DESCRIBED)
    stored = load_chunks(str(tmp_path), "econ")
    stats = chunk(str(tmp_path), client=None, dry_run=True)
    assert stats["chunked"] == 1
    assert (stats["passages_reused"], stats["passages_to_embed"]) == (1, 1)
    assert stats["approx_tokens_to_embed"] > 0
    assert load_chunks(str(tmp_path), "econ") == stored


def test_audit_reports_stale_passages_when_the_reading_copy_changes(tmp_path):
    card = _book(tmp_path)
    rag = f"{BOOK}/Book.rag.md"
    _write(tmp_path, rag, ALPHA + "\n\n" + DESCRIBED)
    _run(tmp_path, card)

    def status():
        result = audit_markdown_index(tmp_path, [MarkdownIndexTarget(tmp_path / card["path"], card["path"])])
        return result.records[0].chunks_status

    assert status() == "current"
    _write(tmp_path, rag, ALPHA + "\n\n" + DESCRIBED.replace("A curve.", "A line."))
    assert status() == "stale_chunks"


def test_audit_does_not_ask_for_front_matter_passages(tmp_path):
    chapter = _card(tmp_path, "ch00", f"{CHAPTERS}/00_front_matter.md", ALPHA,
                    companion_of_file_id="book", companion_role="chapter")
    save_shard(str(tmp_path), "econ", [chapter])
    target = MarkdownIndexTarget(tmp_path / chapter["path"], chapter["path"])
    assert audit_markdown_index(tmp_path, [target]).records[0].chunks_status == "not_applicable"


def _family(tmp_path):
    book = _book(tmp_path, ALPHA + "\n\n" + BETA)
    chapters = [
        _card(tmp_path, f"ch0{i}", f"{CHAPTERS}/0{i}_part.md", ALPHA if i == 1 else f"# C{i}\n\n" + "other words. " * 10,
              companion_of_file_id="book", companion_role="chapter")
        for i in range(1, 6)
    ]
    other = _card(tmp_path, "notes", "academic_notes/econ/lecture_notes/n.md",
                  "# Notes\n\n" + "lecture words about demand. " * 5 + "\n\n# More\n\n" + "more words. " * 10,
                  doc_type="lecture_notes", embedding=[0.5, 0.5] + [0.0] * 766)
    cards = [book, *chapters, other]
    save_shard(str(tmp_path), "econ", cards)
    for card in cards:
        _run(tmp_path, card)


def test_passage_search_returns_one_copy_and_prefers_the_chapter(tmp_path):
    _family(tmp_path)
    results = search_passages([str(tmp_path)], "q", _client(), course="econ", top_k=50)
    alphas = [r for r in results if r.text.startswith("# Alpha")]
    assert [r.file_id for r in alphas] == ["ch01"]


def test_a_book_and_its_chapters_fill_one_shortlist_slot(tmp_path):
    _family(tmp_path)
    results = search_passages([str(tmp_path)], "q", _client(), course="econ", top_k=50, file_top_k=2)
    assert "notes" in {r.file_id for r in results}


def test_identical_text_in_unrelated_files_is_not_collapsed(tmp_path):
    _family(tmp_path)
    twin = _card(tmp_path, "twin", "academic_notes/econ/lecture_notes/t.md", ALPHA + "\n\n# Z\n\n" + "zz words. " * 10,
                 doc_type="lecture_notes")
    from core.indexer.index_card import load_shard
    save_shard(str(tmp_path), "econ", load_shard(str(tmp_path), "econ") + [twin])
    _run(tmp_path, twin)
    results = search_passages([str(tmp_path)], "q", _client(), course="econ", top_k=50, file_top_k=10)
    assert {r.file_id for r in results if r.text.startswith("# Alpha")} == {"ch01", "twin"}
