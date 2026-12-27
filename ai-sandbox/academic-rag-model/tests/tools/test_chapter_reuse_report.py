"""Fixture tests for tools.chapter_reuse_report (read-only; no index writes outside tmp_path)."""
from __future__ import annotations

import json

from core.indexer.chunk_index import save_chunks
from core.indexer.index_card import (
    EMBEDDING_DIMENSIONALITY, EMBEDDING_MODEL_ID, compute_content_hash, save_shard,
)
from tools import chapter_reuse_report as crr

VEC = [0.5] * EMBEDDING_DIMENSIONALITY


def stored(text, pages=(1, 1), model=EMBEDDING_MODEL_ID, vec=None, stale=False, file_id="P"):
    rec = {"chunk_id": f"{file_id}-0", "file_id": file_id, "text": text, "page_range": pages,
           "embedding": VEC if vec is None else vec, "embedding_model": model,
           "content_hash": "old" if stale else "h"}
    return crr.reduce_stored([rec], {file_id: "h"})[0]


def passage(text, pages=(1, 1)):
    return {"text": text, "page_range": pages}


def classify(chapter, stored_recs, parent=(), unstripped=(), merged=None, pbody="", mbody=None):
    rows = crr.compare([{"chapter": "c1.md", **c} for c in chapter], stored_recs, list(parent),
                       list(unstripped), merged, pbody, mbody)
    return [r["disposition"] for r in rows]


A = "alpha " * 30
B = "beta " * 30


def test_exact_and_page_mismatch():
    s = [stored(A, (3, 3))]
    assert classify([passage(A, (3, 3))], s) == ["exact"]
    assert classify([passage(A, (9, 9))], s) == ["text_match_page_differs"]


def test_repeated_text_on_other_page_reuses_vector():
    s = [stored(A, (3, 3)), stored(A, (7, 7))]
    assert classify([passage(A, (7, 7))], s) == ["exact"]


def test_vector_defects():
    assert classify([passage(A)], [stored(A, model="other:768")]) == ["vector_defect"]
    assert classify([passage(A)], [stored(A, vec=[0.1] * 10)]) == ["vector_defect"]
    assert classify([passage(A)], [stored(A, vec=[0.0] * EMBEDDING_DIMENSIONALITY)]) == ["vector_defect"]
    assert classify([passage(A)], [stored(A, vec=[float("nan")] * EMBEDDING_DIMENSIONALITY)]) == ["vector_defect"]


def test_whitespace_only_is_not_reusable():
    assert classify([passage(A.replace(" ", "  "))], [stored(A)]) == ["whitespace_only"]


def test_missing_stored_vector_when_parent_has_text_but_store_does_not():
    assert classify([passage(A)], [], parent=[passage(A)]) == ["missing_stored_vector"]


def test_front_matter_exclusion():
    assert classify([passage(B)], [], parent=[passage(A)], unstripped=[passage(A), passage(B)]) == ["front_back_matter"]


def test_recovered_source_change_uses_merged_control():
    assert classify([passage(B)], [], parent=[passage(A)], merged=[passage(B)]) == ["recovered_source_change"]


def test_rechunk_subtypes():
    big = A + B
    # trimmed passage lies inside one parent passage
    assert classify([passage(A)], [], parent=[passage(big)], pbody=big) == ["rechunk_sub_passage"]
    # chapter passage swallows two parent passages
    assert classify([passage(big)], [], parent=[passage(A), passage(B)], pbody=A + B) == ["rechunk_merged"]
    # present in body, aligned with no parent passage
    cut = A[40:] + B[:60]
    assert classify([passage(cut)], [], parent=[passage(A), passage(B)], pbody=A + B) == ["rechunk_boundary_shift"]


def test_residual():
    assert classify([passage("zzz " * 40)], [], parent=[passage(A)], pbody=A) == ["residual"]


def test_stale_stored_chunk_flag_is_separate_from_disposition():
    rows = crr.compare([{"chapter": "c1.md", **passage(A)}], [stored(A, stale=True)], [], [], None, "", None)
    assert rows[0]["disposition"] == "exact" and rows[0]["stale_stored_chunk"] is True


def test_summary_counts_tokens_for_passages_needing_vectors():
    rows = crr.compare([{"chapter": "c1.md", **passage("zzz " * 100)}, {"chapter": "c1.md", **passage(A)}],
                       [stored(A)], [], [], None, "", None)
    s = crr.summarize(rows)
    assert s["by_disposition"]["exact"] == 1 and s["by_disposition"]["residual"] == 1
    assert s["approx_tokens_needing_new_vectors"] == 100  # 400 chars / 4; exact passage costs nothing


def test_snippets_are_capped():
    rows = crr.compare([{"chapter": "c1.md", **passage("x" * 1000)}], [], [], [], None, "", None)
    assert len(rows[0]["snippet"]) == crr.SNIPPET_CHARS


def test_end_to_end_on_tmp_hub_flags_stale_parent_and_never_writes_index(tmp_path):
    hub = tmp_path / "hub"
    book_dir = hub / "academic_notes" / "econ" / "textbooks-and-papers" / "processed_outputs" / "book"
    chap_dir = tmp_path / "chapters"
    book_dir.mkdir(parents=True)
    chap_dir.mkdir()
    body = f"# One\n\n<!-- page 1 -->\n{A}\n\n# Two\n\n<!-- page 2 -->\n{B}\n"
    parent_md = book_dir / "book.md"
    parent_md.write_text(body, encoding="utf-8", newline="\n")
    (chap_dir / "ch1.md").write_text(f"# One\n\n<!-- page 1 -->\n{A}\n", encoding="utf-8", newline="\n")
    (chap_dir / "ch2.md").write_text(f"# Two\n\n<!-- page 2 -->\n{B}\n", encoding="utf-8", newline="\n")
    rel = "academic_notes/econ/textbooks-and-papers/processed_outputs/book/book.md"
    card = {"file_id": "P", "path": rel, "course": "econ", "doc_type": "textbook",
            "content_hash": compute_content_hash(str(parent_md)) + "-stale"}
    save_shard(str(hub), "econ", [card])
    chunks = [{"chunk_id": "P-000", "file_id": "P", "text": A.strip(), "page_range": [1, 1], "embedding": VEC,
               "embedding_model": EMBEDDING_MODEL_ID, "content_hash": card["content_hash"]}]
    save_chunks(str(hub), "econ", chunks)
    before = {p: p.read_bytes() for p in (hub / ".index").rglob("*") if p.is_file()}

    report = crr.run(str(hub), "P", str(chap_dir), None)
    json.dumps(report)  # serialisable

    assert report["parent"]["stale_parent_card"] is True
    by = {r["chapter"]: r["disposition"] for r in report["passages"]}
    # ch2 has a single heading, so the chunker falls back to page tier and drops the heading line:
    # a real re-chunk (trimmed copy of the parent's "# Two" passage), not a missing vector.
    assert by["ch1.md"] == "exact" and by["ch2.md"] == "rechunk_sub_passage"
    assert before == {p: p.read_bytes() for p in (hub / ".index").rglob("*") if p.is_file()}


def test_rag_derivative_is_separate_from_recovered_source():
    rows = crr.compare([{"chapter": "c1.md", **passage(B)}], [], [passage(A)], [passage(A)], None, "", None,
                       rag_passages=[passage(B)])
    assert rows[0]["disposition"] == "rag_derivative"


def test_parent_side_mode_counts_only_image_touched_passages_as_new(tmp_path):
    hub = tmp_path / "hub"
    book_dir = hub / "academic_notes" / "econ" / "textbooks-and-papers" / "processed_outputs" / "book"
    book_dir.mkdir(parents=True)
    plain = f"# One\n\n<!-- page 1 -->\n{A}\n\n# Two\n\n<!-- page 2 -->\n{B}\n"
    rag = plain.replace(B, B + "\n\n> **Image description:** a plotted curve " + "x " * 30)
    (book_dir / "book.md").write_text(plain, encoding="utf-8", newline="\n")
    (book_dir / "book.rag.md").write_text(rag, encoding="utf-8", newline="\n")
    rel = "academic_notes/econ/textbooks-and-papers/processed_outputs/book/book.md"
    card = {"file_id": "P", "path": rel, "course": "econ", "doc_type": "textbook",
            "content_hash": compute_content_hash(str(book_dir / "book.md"))}
    save_shard(str(hub), "econ", [card])
    parent_chunks = crr.chunk_file(plain, "textbook", "textbooks-and-papers", None)
    save_chunks(str(hub), "econ", [
        {"chunk_id": f"P-{i:03d}", "file_id": "P", "text": c["text"], "page_range": c["page_range"], "embedding": VEC,
         "embedding_model": EMBEDDING_MODEL_ID, "content_hash": card["content_hash"]}
        for i, c in enumerate(parent_chunks)])
    report = crr.run_parent(str(hub), "P")
    by = report["summary"]["by_disposition"]
    assert by["exact"] == 1 and by["rag_derivative"] == 1
