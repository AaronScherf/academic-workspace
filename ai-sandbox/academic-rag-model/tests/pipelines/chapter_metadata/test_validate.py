"""Fixture tests for the mechanical chapter-metadata validator (no model, no index)."""
from __future__ import annotations

import copy
import json

from pipelines.chapter_metadata import validate as v

TEXT = (
    "# 2 Review of Probability\n\n<!-- page 55 -->\nThe probability of an event is the proportion of "
    "the time that the event occurs in the long run.\n\n<!-- page 56 -->\nSolution: the expected value "
    "equals the sum of each outcome times its probability.\n"
)
SUMMARY = ("Introduces probability distributions, expected values and the joint, marginal and conditional "
           "distributions that later chapters use for inference.")


def facts(**kw):
    base = dict(book="Book_2019", chapter_file="02_review.rag.md", content_hash="h1", split_result_id="run1",
                title="2 Review of Probability", first_page=55, last_page=56, text=TEXT)
    base.update(kw)
    return v.ChapterFacts(**base)


def good():
    return {
        "book": "Book_2019", "chapter_file": "02_review.rag.md", "content_hash": "h1", "split_result_id": "run1",
        "summary": SUMMARY, "level": "introductory", "has_solutions": True,
        "evidence": [{"supports": "has_solutions", "page": 56,
                      "quote": "Solution: the expected value equals the sum of each outcome times its probability."}],
    }


def errors(mutate=None, **fact_kw):
    p = copy.deepcopy(good())
    if mutate:
        mutate(p)
    return v.validate_payload(p, facts(**fact_kw))


def test_good_payload_is_accepted():
    assert errors() == []


def test_model_may_not_set_identity_fields():
    assert any("unexpected keys" in e for e in errors(lambda p: p.update(title="Anything", tags=["x"])))


def test_missing_keys_rejected():
    assert any("missing keys" in e for e in errors(lambda p: p.pop("summary")))


def test_stale_identity_rejected():
    out = errors(lambda p: p.update(content_hash="old", split_result_id="run0"))
    assert any("content_hash" in e for e in out) and any("split_result_id" in e for e in out)
    assert any("chapter_file" in e for e in errors(lambda p: p.update(chapter_file="03_other.rag.md")))


def test_summary_rules():
    assert any("length" in e for e in errors(lambda p: p.update(summary="Too short.")))
    assert any("length" in e for e in errors(lambda p: p.update(summary="x " * 1000)))
    assert any("repeats" in e for e in errors(lambda p: p.update(summary="  2 review of PROBABILITY "),
                                              title="2 Review of Probability"))
    assert any("Markdown" in e for e in errors(lambda p: p.update(summary="# Heading " + SUMMARY)))


def test_level_and_flag_types():
    assert any("level" in e for e in errors(lambda p: p.update(level="expert")))
    assert any("boolean" in e for e in errors(lambda p: p.update(has_solutions="yes")))


def test_quote_must_be_verbatim_on_the_stated_page():
    wrong_page = lambda p: p["evidence"][0].update(page=55)
    assert any("verbatim on page 55" in e for e in errors(wrong_page))
    invented = lambda p: p["evidence"][0].update(quote="The chapter contains fully worked solutions to every exercise.")
    assert any("verbatim" in e for e in errors(invented))


def test_whitespace_differences_in_quotes_are_tolerated():
    spaced = lambda p: p["evidence"][0].update(
        quote="Solution:  the expected value\nequals the sum of each outcome times its probability.")
    assert errors(spaced) == []


def test_page_outside_the_chapter_rejected():
    assert any("outside the chapter's pages" in e for e in errors(lambda p: p["evidence"][0].update(page=99)))


def test_short_quote_rejected():
    assert any("quote length" in e for e in errors(lambda p: p["evidence"][0].update(quote="Solution")))


def test_has_solutions_true_needs_supporting_evidence():
    only_summary = lambda p: p["evidence"][0].update(supports="summary")
    assert any("without a verified quote" in e for e in errors(only_summary))
    assert any("without a verified quote" in e for e in errors(lambda p: p.update(evidence=[])))


def test_has_solutions_false_needs_no_evidence():
    assert errors(lambda p: p.update(has_solutions=False, evidence=[])) == []


def test_evidence_item_shape_and_support_value():
    assert any("exactly supports" in e for e in errors(lambda p: p["evidence"][0].update(extra=1)))
    assert any("supports" in e for e in errors(lambda p: p["evidence"][0].update(supports="difficulty")))


def test_non_object_payload():
    assert v.validate_payload(["not", "a", "dict"], facts()) == ["payload is not a JSON object"]


def test_page_texts_handles_repeated_markers_and_missing_markers():
    assert v.page_texts("no markers here") == {}
    pages = v.page_texts("<!-- page 1 -->\nalpha\n<!-- page 2 -->\nbeta\n<!-- page 1 -->\ngamma")
    assert pages[1] == "alpha gamma" and pages[2] == "beta"


def test_batch_uses_live_hash_title_and_pages_from_the_cut(tmp_path):
    chapters = tmp_path / "chapters"
    chapters.mkdir()
    (chapters / "02_review.rag.md").write_text(TEXT, encoding="utf-8", newline="\n")
    split = {"book": "Book_2019", "runid": "run1",
             "cuts": [{"filename": "02_review.rag.md", "title": "2 Review of Probability",
                       "first_tag": 55, "last_tag": 56}]}
    live_hash = v.compute_content_hash(str(chapters / "02_review.rag.md"))
    ok = good() | {"content_hash": live_hash}
    stale = good() | {"content_hash": "not-the-live-hash"}
    unknown = good() | {"chapter_file": "99_missing.rag.md"}
    out = v.validate_batch([ok, stale, unknown, "garbage"], str(chapters), split)
    assert [a["chapter_file"] for a in out["accepted"]] == ["02_review.rag.md"]
    accepted = out["accepted"][0]
    assert accepted["title"] == "2 Review of Probability" and (accepted["first_page"], accepted["last_page"]) == (55, 56)
    assert len(out["rejected"]) == 3
    json.dumps(out)
