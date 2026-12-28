"""search_passages: no book-plus-chapters family fills more than half the final results."""
from core.indexer.index_search import PassageResult, _cap_per_family


def item(family, score):
    return (("root", family), PassageResult(chunk_id=f"{family}-{score}", file_id=family, path="p", course="c",
                                           score=score, text="t", citation="", root="root"))


def ids(results):
    return [r.chunk_id for r in results]


def test_a_family_gets_at_most_half_and_the_rest_come_from_others():
    kept = sorted([item("book", s / 10) for s in range(9, 3, -1)] + [item("notes", 0.35), item("recitation", 0.3)],
                  key=lambda x: x[1].score, reverse=True)
    out = _cap_per_family(kept, top_k=4)
    assert [r.chunk_id.split("-")[0] for r in out].count("book") == 2
    assert len(out) == 4 and ids(out)[-2:] == ["notes-0.35", "recitation-0.3"]


def test_odd_top_k_rounds_the_cap_up():
    kept = [item("book", 0.9 - i / 100) for i in range(5)] + [item("a", 0.1), item("b", 0.09)]
    out = _cap_per_family(kept, top_k=5)
    assert sum(r.file_id == "book" for r in out) == 3 and len(out) == 5


def test_skipped_passages_fill_the_rest_when_only_one_family_matches():
    kept = [item("book", 0.9 - i / 100) for i in range(8)]
    out = _cap_per_family(kept, top_k=5)
    assert ids(out) == [f"book-{0.9 - i / 100}" for i in range(5)]


def test_fill_takes_skipped_passages_by_score_and_the_result_is_sorted():
    kept = sorted([item("book", 0.9), item("book", 0.8), item("book", 0.7), item("book", 0.6), item("other", 0.5)],
                  key=lambda x: x[1].score, reverse=True)
    out = _cap_per_family(kept, top_k=4)
    assert [r.score for r in out] == [0.9, 0.8, 0.7, 0.5]
    assert {r.chunk_id for r in out} == {"book-0.9", "book-0.8", "other-0.5", "book-0.7"}


def test_fewer_matches_than_top_k_returns_them_all():
    out = _cap_per_family([item("book", 0.9), item("book", 0.8), item("book", 0.7)], top_k=8)
    assert len(out) == 3


def test_top_k_one_returns_the_best_passage():
    assert ids(_cap_per_family([item("a", 0.9), item("b", 0.8)], top_k=1)) == ["a-0.9"]
