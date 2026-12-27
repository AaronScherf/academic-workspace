"""Prefilled chapter cards: no metered generation call, one new field, ordinary cards unchanged."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from core.indexer.index_card import (
    EMBEDDING_DIMENSIONALITY, EMBEDDING_MODEL_ID, load_shard, reconcile_and_write,
)

SUMMARY = "Introduces probability distributions and expected values used by later chapters on inference."


def fake_client(dim=EMBEDDING_DIMENSIONALITY):
    client = MagicMock()
    client.models.generate_content.return_value = MagicMock(
        text='{"title": "Generated", "doc_type": "textbook", "summary": "Generated.", '
             '"level": "intermediate", "has_solutions": true}')
    embedding = MagicMock()
    embedding.values = [0.25] * dim
    client.models.embed_content.return_value = MagicMock(embeddings=[embedding])
    return client


def prefilled(**overrides):
    base = {"title": "2 Review of Probability", "doc_type": "textbook", "summary": SUMMARY,
            "level": "introductory", "has_solutions": False, "split_result_id": "20261226T163926.933222Z"}
    base.update(overrides)
    return base


def kwargs(client, **overrides):
    base = dict(
        file_id="ch2", path="academic_notes/c/textbooks/processed_outputs/Book/chapters/02_review.rag.md",
        source_pdf_path="academic_resources/c/Book.pdf", course="c", folder_category="textbooks",
        content_sample="chapter text", page_count=48, client=client, content_hash="hash-1",
        source_kind="generated_companion", companion_of_file_id="parent-book",
        companion_role="chapter", relationship_basis="textbook_chapter_path",
    )
    base.update(overrides)
    return base


def test_prefilled_card_makes_no_generation_call_and_one_embedding_call(tmp_path):
    client = fake_client()
    card = reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(client))
    client.models.generate_content.assert_not_called()
    assert client.models.embed_content.call_count == 1
    assert client.models.embed_content.call_args.kwargs["contents"] == f"2 Review of Probability\n\n{SUMMARY}"
    assert (card["title"], card["summary"], card["level"], card["has_solutions"], card["doc_type"]) == (
        "2 Review of Probability", SUMMARY, "introductory", False, "textbook")
    assert card["split_result_id"] == "20261226T163926.933222Z"
    assert card["content_hash"] == "hash-1"
    assert (card["source_kind"], card["companion_role"], card["companion_of_file_id"]) == (
        "generated_companion", "chapter", "parent-book")
    assert card["tags"] == [] and card["needs_indexing"] is False
    assert load_shard(str(tmp_path), "c")[0]["split_result_id"] == card["split_result_id"]


def test_ordinary_card_is_unchanged_and_has_no_split_result_id(tmp_path):
    client = fake_client()
    card = reconcile_and_write(str(tmp_path), **kwargs(client, source_kind=None, companion_of_file_id=None,
                                                         companion_role=None, relationship_basis=None))
    client.models.generate_content.assert_called_once()
    assert card["title"] == "Generated" and "split_result_id" not in card


@pytest.mark.parametrize("bad", [
    {"tags": ["x"]}, {"pages": [1, 2]}, {"title": ""}, {"summary": "  "}, {"level": "expert"},
    {"has_solutions": "yes"}, {"doc_type": "not-a-type"}, {"split_result_id": ""},
])
def test_invalid_prefilled_is_refused_before_anything_is_written(tmp_path, bad):
    client = fake_client()
    with pytest.raises(ValueError):
        reconcile_and_write(str(tmp_path), prefilled=prefilled(**bad), **kwargs(client))
    client.models.embed_content.assert_not_called()
    assert load_shard(str(tmp_path), "c") == []


def test_missing_prefilled_key_is_refused(tmp_path):
    payload = prefilled()
    payload.pop("level")
    with pytest.raises(ValueError):
        reconcile_and_write(str(tmp_path), prefilled=payload, **kwargs(fake_client()))


@pytest.mark.parametrize("override", [
    {"source_kind": None}, {"source_kind": "markdown_only"}, {"companion_role": "questions"},
    {"companion_role": None}, {"companion_of_file_id": None},
])
def test_prefilled_requires_a_chapter_companion_of_a_book(tmp_path, override):
    with pytest.raises(ValueError):
        reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(fake_client(), **override))


def test_rebuild_with_unchanged_hash_keeps_split_result_id(tmp_path):
    first = reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(fake_client()))
    client = fake_client()
    again = reconcile_and_write(str(tmp_path), **kwargs(client))
    client.models.generate_content.assert_not_called()
    client.models.embed_content.assert_not_called()
    assert again["split_result_id"] == first["split_result_id"]
    assert load_shard(str(tmp_path), "c")[0]["split_result_id"] == "20261226T163926.933222Z"


def test_same_hash_same_id_payload_leaves_the_existing_card_as_it_is(tmp_path):
    first = reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(fake_client()))
    client = fake_client()
    again = reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(client))
    client.models.generate_content.assert_not_called()
    client.models.embed_content.assert_not_called()
    assert again == first and load_shard(str(tmp_path), "c")[0] == first


def _stored(tmp_path):
    return load_shard(str(tmp_path), "c")[0]


def test_payload_for_a_changed_chapter_is_refused_and_the_card_is_not_touched(tmp_path):
    reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(fake_client()))
    before = _stored(tmp_path)
    client = fake_client()
    with pytest.raises(ValueError, match="different content_hash"):
        reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(client, content_hash="hash-2"))
    client.models.embed_content.assert_not_called()
    assert _stored(tmp_path) == before and before["content_hash"] == "hash-1"


def test_payload_with_a_different_split_result_id_is_refused(tmp_path):
    reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(fake_client()))
    before = _stored(tmp_path)
    with pytest.raises(ValueError, match="split_result_id"):
        reconcile_and_write(str(tmp_path), prefilled=prefilled(split_result_id="20270101T000000Z"),
                            **kwargs(fake_client()))
    assert _stored(tmp_path) == before


def test_payload_for_a_card_built_the_usual_way_is_refused(tmp_path):
    reconcile_and_write(str(tmp_path), **kwargs(fake_client()))  # no payload: generated, no split_result_id
    before = _stored(tmp_path)
    assert "split_result_id" not in before
    with pytest.raises(ValueError, match="split_result_id"):
        reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(fake_client()))
    assert _stored(tmp_path) == before


def test_payload_for_a_needs_indexing_card_is_refused(tmp_path):
    failing = fake_client()
    failing.models.embed_content.side_effect = RuntimeError("quota")
    reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(failing))
    before = _stored(tmp_path)
    assert before["needs_indexing"] is True
    with pytest.raises(ValueError, match="needs_indexing"):
        reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(fake_client()))
    assert _stored(tmp_path) == before


def test_rebuild_with_no_payload_still_refreshes_the_hash_as_before(tmp_path):
    reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(fake_client()))
    card = reconcile_and_write(str(tmp_path), **kwargs(fake_client(), content_hash="hash-2"))
    assert card["content_hash"] == "hash-2" and card["split_result_id"] == "20261226T163926.933222Z"


@pytest.mark.parametrize("empty", [None, ""])
def test_prefilled_requires_a_content_hash(tmp_path, empty):
    client = fake_client()
    with pytest.raises(ValueError, match="content_hash"):
        reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(client, content_hash=empty))
    client.models.embed_content.assert_not_called()
    assert load_shard(str(tmp_path), "c") == []


def test_previous_card_embedding_is_reused_only_for_identical_title_and_summary(tmp_path):
    vector = [0.5] * EMBEDDING_DIMENSIONALITY
    previous = {"title": "2 Review of Probability", "summary": SUMMARY, "embedding": vector,
                "embedding_model": EMBEDDING_MODEL_ID}
    client = fake_client()
    card = reconcile_and_write(str(tmp_path), prefilled=prefilled(), previous_card=previous, **kwargs(client))
    client.models.embed_content.assert_not_called()
    assert card["embedding"] == vector

    client2 = fake_client()
    changed = dict(previous, summary=SUMMARY + " It also covers sampling.")
    reconcile_and_write(str(tmp_path), prefilled=prefilled(), previous_card=changed, **kwargs(client2, file_id="ch3"))
    client2.models.embed_content.assert_called_once()

    client3 = fake_client()
    wrong_model = dict(previous, embedding_model="other:768")
    reconcile_and_write(str(tmp_path), prefilled=prefilled(), previous_card=wrong_model, **kwargs(client3, file_id="ch4"))
    client3.models.embed_content.assert_called_once()


def test_embedding_failure_writes_the_usual_needs_indexing_card_without_a_generation_call(tmp_path):
    client = fake_client()
    client.models.embed_content.side_effect = RuntimeError("quota")
    card = reconcile_and_write(str(tmp_path), prefilled=prefilled(), **kwargs(client))
    client.models.generate_content.assert_not_called()
    assert card["needs_indexing"] is True and "split_result_id" not in card
