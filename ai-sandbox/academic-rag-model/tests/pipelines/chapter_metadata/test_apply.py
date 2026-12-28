"""Planning and applying validated chapter metadata as prefilled cards."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from core.indexer.index_card import EMBEDDING_DIMENSIONALITY, find_card_by_file_id, load_shard, reconcile_and_write
from pipelines.chapter_metadata.apply import apply_prefilled, plan_prefilled, summarize

SUMMARY = "Introduces probability distributions and expected values used by later chapters on inference."
PARENT = {"file_id": "parent-book", "doc_type": "textbook", "path": "academic_resources/c/Book.md"}


def client():
    c = MagicMock()
    emb = MagicMock()
    emb.values = [0.25] * EMBEDDING_DIMENSIONALITY
    c.models.embed_content.return_value = MagicMock(embeddings=[emb])
    return c


def row(name="02_review.rag.md", file_id="ch2", content_hash="h1", action="new"):
    return {"path": f"academic_notes/c/textbooks/processed_outputs/Book/chapters/{name}", "course": "c",
            "file_id": file_id, "content_hash": content_hash, "action": action, "folder_category": "textbooks",
            "source_kind": "generated_companion", "companion_of_file_id": "parent-book",
            "companion_role": "chapter", "relationship_basis": "textbook_chapter_path"}


def record(name="02_review.rag.md", content_hash="h1", split="S1", title="2 Review of Probability", summary=SUMMARY):
    return {"chapter_file": name, "content_hash": content_hash, "split_result_id": split, "title": title,
            "summary": summary, "level": "introductory", "has_solutions": False}


def write_card(root, r, rec, c):
    payload = {"title": rec["title"], "doc_type": "textbook", "summary": rec["summary"], "level": "introductory",
               "has_solutions": False, "split_result_id": rec["split_result_id"]}
    kw = {k: r[k] for k in ("file_id", "path", "course", "folder_category", "content_hash", "source_kind",
                            "companion_of_file_id", "companion_role", "relationship_basis")}
    return reconcile_and_write(root, source_pdf_path=None, content_sample="", page_count=None, client=c,
                               prefilled=payload, **kw)


def decisions(plan):
    return {e["chapter_file"]: e["decision"] for e in plan}


def test_new_chapter_is_created_with_one_embedding_and_no_generation(tmp_path):
    root, c = str(tmp_path), client()
    plan = plan_prefilled(root, PARENT, [record()], rows=[row()])
    assert decisions(plan) == {"02_review.rag.md": "create"} and summarize(plan)["paid_embeddings"] == 1
    out = apply_prefilled(root, plan, c, max_embeddings=1)
    assert out[0]["status"] == "applied"
    c.models.generate_content.assert_not_called()
    assert load_shard(root, "c")[0]["split_result_id"] == "S1"


def test_cap_below_need_raises_before_any_write(tmp_path):
    root = str(tmp_path)
    plan = plan_prefilled(root, PARENT, [record()], rows=[row()])
    with pytest.raises(ValueError):
        apply_prefilled(root, plan, client(), max_embeddings=0)
    assert find_card_by_file_id(root, "ch2") is None


def test_stale_payload_missing_row_and_no_payload_are_not_written(tmp_path):
    rows = [row(), row("03_x.rag.md", "ch3")]
    plan = plan_prefilled(str(tmp_path), PARENT, [record(content_hash="old"), record("09_gone.rag.md")], rows=rows)
    assert decisions(plan) == {"02_review.rag.md": "stale_payload", "03_x.rag.md": "no_payload",
                               "09_gone.rag.md": "no_plan_row"}
    assert summarize(plan)["paid_embeddings"] == 0


def test_same_split_result_is_unchanged_and_reformat_does_not_rebuild(tmp_path):
    root, c = str(tmp_path), client()
    write_card(root, row(), record(), c)
    plan = plan_prefilled(root, PARENT, [record()], rows=[row(action="unchanged")])
    assert decisions(plan)["02_review.rag.md"] == "unchanged"
    assert summarize(plan)["paid_embeddings"] == 0


def test_generated_card_is_kept_not_rebuilt_only_because_a_payload_exists(tmp_path):
    root = str(tmp_path)
    r = row()
    kw = {k: r[k] for k in ("file_id", "path", "course", "folder_category", "content_hash", "source_kind",
                            "companion_of_file_id", "companion_role", "relationship_basis")}
    gen = MagicMock()
    gen.models.generate_content.return_value = MagicMock(
        text='{"title": "G", "doc_type": "textbook", "summary": "Gen.", "level": "introductory", "has_solutions": false}')
    emb = MagicMock(); emb.values = [0.1] * EMBEDDING_DIMENSIONALITY
    gen.models.embed_content.return_value = MagicMock(embeddings=[emb])
    reconcile_and_write(root, source_pdf_path=None, content_sample="x", page_count=None, client=gen, **kw)
    plan = plan_prefilled(root, PARENT, [record()], rows=[row(action="unchanged")])
    assert decisions(plan)["02_review.rag.md"] == "keep_generated"


def test_changed_hash_replaces_and_reuses_embedding_when_title_and_summary_match(tmp_path):
    root, c = str(tmp_path), client()
    write_card(root, row(), record(), c)
    new_row, new_rec = row(content_hash="h2", action="refresh"), record(content_hash="h2")
    plan = plan_prefilled(root, PARENT, [new_rec], rows=[new_row])
    assert decisions(plan)["02_review.rag.md"] == "replace" and summarize(plan)["paid_embeddings"] == 0
    c2 = client()
    out = apply_prefilled(root, plan, c2, max_embeddings=0)
    assert out[0]["status"] == "applied"
    c2.models.embed_content.assert_not_called()
    assert find_card_by_file_id(root, "ch2")[1]["content_hash"] == "h2"


def test_new_split_result_with_new_summary_replaces_and_pays_one_embedding(tmp_path):
    root, c = str(tmp_path), client()
    write_card(root, row(), record(), c)
    new_rec = record(split="S2", summary=SUMMARY + " It also covers conditional expectation.")
    plan = plan_prefilled(root, PARENT, [new_rec], rows=[row(action="unchanged")])
    assert decisions(plan)["02_review.rag.md"] == "replace" and summarize(plan)["paid_embeddings"] == 1
    c2 = client()
    assert apply_prefilled(root, plan, c2, max_embeddings=1)[0]["status"] == "applied"
    assert find_card_by_file_id(root, "ch2")[1]["split_result_id"] == "S2"


def test_embedding_failure_on_replace_leaves_old_card(tmp_path):
    root, c = str(tmp_path), client()
    write_card(root, row(), record(), c)
    plan = plan_prefilled(root, PARENT, [record(split="S2", summary=SUMMARY + " Changed.")],
                          rows=[row(action="unchanged")])
    bad = MagicMock()
    bad.models.embed_content.side_effect = RuntimeError("quota")
    out = apply_prefilled(root, plan, bad, max_embeddings=1)
    assert out[0]["status"] == "failed"
    card = find_card_by_file_id(root, "ch2")[1]
    assert card["split_result_id"] == "S1" and not card.get("needs_indexing")


def test_replace_keeps_old_tags(tmp_path):
    root, c = str(tmp_path), client()
    write_card(root, row(), record(), c)
    course, old = find_card_by_file_id(root, "ch2")
    old["tags"] = ["demand"]
    from core.indexer.index_card import save_shard
    save_shard(root, course, [old])
    plan = plan_prefilled(root, PARENT, [record(split="S2", summary=SUMMARY + " Changed.")], rows=[row(action="unchanged")])
    apply_prefilled(root, plan, client(), max_embeddings=1)
    assert find_card_by_file_id(root, "ch2")[1]["tags"] == ["demand"]


def test_apply_plans_inside_the_lock(tmp_path, monkeypatch):
    import json
    from pipelines.chapter_metadata import apply as mod
    events = []
    class Lock:
        def __enter__(self): events.append("lock")
        def __exit__(self, *a): events.append("unlock")
    monkeypatch.setattr(mod, "corpus_write_lock", lambda *a, **k: Lock())
    monkeypatch.setattr(mod, "find_parent", lambda r, p: ("c", PARENT))
    monkeypatch.setattr(mod, "plan_prefilled", lambda *a, **k: events.append("plan") or [])
    monkeypatch.setattr(mod, "apply_prefilled", lambda *a, **k: events.append("apply") or [])
    f = tmp_path / "a.json"; f.write_text(json.dumps({"accepted": []}))
    mod.main(["--hub-root", str(tmp_path), "--parent", "x", "--accepted", str(f), "--apply", "--max-embeddings", "0"])
    assert events == ["lock", "plan", "apply", "unlock"]


def test_move_and_metadata_updates_are_deferred(tmp_path):
    plan = plan_prefilled(str(tmp_path), PARENT, [record()], rows=[row(action="move")])
    assert decisions(plan)["02_review.rag.md"] == "defer"


def test_unknown_parent_doc_type_is_refused(tmp_path):
    with pytest.raises(ValueError):
        plan_prefilled(str(tmp_path), {**PARENT, "doc_type": "blog"}, [record()], rows=[row()])


def test_apply_stops_before_any_write_when_there_is_no_client(tmp_path, monkeypatch):
    import json
    import core.env.gemini_utils as gu
    from pipelines.chapter_metadata import apply as mod
    events = []
    class Lock:
        def __enter__(self): pass
        def __exit__(self, *a): pass
    monkeypatch.setattr(mod, "corpus_write_lock", lambda *a, **k: Lock())
    monkeypatch.setattr(mod, "find_parent", lambda r, p: ("c", PARENT))
    monkeypatch.setattr(mod, "plan_prefilled", lambda *a, **k: [{"decision": "create", "paid_embeddings": 1, "chapter_file": "x"}])
    monkeypatch.setattr(mod, "apply_prefilled", lambda *a, **k: events.append("apply") or [])
    monkeypatch.setattr(gu, "load_dotenv_override", lambda: events.append("env"))
    monkeypatch.setattr(gu, "get_gemini_client", lambda key="": None)
    f = tmp_path / "a.json"; f.write_text(json.dumps({"accepted": []}))
    with pytest.raises(SystemExit):
        mod.main(["--hub-root", str(tmp_path), "--parent", "x", "--accepted", str(f), "--apply", "--max-embeddings", "1"])
    assert events == ["env"]
