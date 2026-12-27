"""One chunk() run parses each course's passage file once, unless another writer changes it."""
from __future__ import annotations

from pathlib import Path

from core.indexer import chunk_index
from core.indexer.chunk_index import chunk, load_chunks, save_chunks
from core.indexer.index_card import save_shard

from tests.core.indexer.test_chunk_parent_passages import ALPHA, BETA, _card, _client


def _cards(hub: Path, count: int = 3) -> None:
    cards = [_card(hub, f"f{i}", f"notes/econ/n{i}.md", f"{ALPHA}\n\nfile {i}\n\n{BETA}",
                   doc_type="notes") for i in range(count)]
    save_shard(str(hub), "econ", cards)


def _count_loads(monkeypatch) -> list[str]:
    loads: list[str] = []
    real = chunk_index.load_chunks

    def counting(root, course):
        loads.append(course)
        return real(root, course)

    monkeypatch.setattr(chunk_index, "load_chunks", counting)
    return loads


def test_run_parses_the_passage_file_once(tmp_path, monkeypatch):
    _cards(tmp_path)
    chunk(str(tmp_path), _client())  # creates the passage file
    loads = _count_loads(monkeypatch)
    assert chunk(str(tmp_path), _client())["unchanged"] == 3
    assert loads == ["econ"]
    loads.clear()
    assert chunk(str(tmp_path), _client(), dry_run=True)["unchanged"] == 3
    assert loads == ["econ"]


def test_run_that_writes_does_not_reread_its_own_output(tmp_path, monkeypatch):
    _cards(tmp_path)
    loads = _count_loads(monkeypatch)
    assert chunk(str(tmp_path), _client())["chunked"] == 3
    assert loads == ["econ"]
    assert {c["file_id"] for c in load_chunks(str(tmp_path), "econ")} == {"f0", "f1", "f2"}


def test_another_writers_change_during_a_run_is_kept(tmp_path, monkeypatch):
    _cards(tmp_path)
    real = chunk_index.generate_chunks_for_file
    done: list[bool] = []

    def then_another_writer(root, *args, **kwargs):
        result = real(root, *args, **kwargs)
        if not done:
            done.append(True)
            save_chunks(root, "econ", load_chunks(root, "econ") + [{
                "chunk_id": "other-000", "file_id": "other", "text": "written elsewhere",
                "embedding": [], "content_hash": "x"}])
        return result

    monkeypatch.setattr(chunk_index, "generate_chunks_for_file", then_another_writer)
    chunk(str(tmp_path), _client())
    assert "other-000" in {c["chunk_id"] for c in load_chunks(str(tmp_path), "econ")}
