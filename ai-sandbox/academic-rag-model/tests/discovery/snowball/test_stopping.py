from discovery.snowball.stopping import (
    Batch,
    caps,
    combine,
    decide,
    no_new_in_k_batches,
    round_yield_below,
    seed_recovery,
)


def _b(index, new, examined=50, **kw):
    return Batch(index=index, examined=examined, new_included=new, **kw)


def _log(*news, **kw):
    return [_b(i, n, **kw) for i, n in enumerate(news)]


def test_no_new_in_k_batches_stops_after_two_empty_batches():
    assert no_new_in_k_batches(_log(1, 3, 0, 0), k=2).stop is True
    assert no_new_in_k_batches(_log(1, 0, 2), k=2).stop is False
    short = no_new_in_k_batches(_log(0), k=2)
    assert short.stop is False
    assert short.reason == "too few batches"


def test_no_new_respects_min_examined_and_source():
    quiet = _log(0, 0)  # 100 examined
    assert no_new_in_k_batches(quiet, k=2, min_examined=200).stop is False
    assert no_new_in_k_batches(quiet, k=2, min_examined=100).stop is True
    mixed = [_b(0, 0, source="a"), _b(1, 5, source="b"), _b(2, 0, source="a")]
    assert no_new_in_k_batches(mixed, k=2, source="a").stop is True
    assert no_new_in_k_batches(mixed, k=2).stop is False


def test_round_yield_below_five_percent():
    below = round_yield_below([_b(0, 4, examined=100), _b(1, 5, examined=100)], x=0.05)
    assert below.stop is True
    assert below.numbers["yield"] == 0.045
    at = round_yield_below([_b(0, 5, examined=100), _b(1, 5, examined=100)], x=0.05)
    assert at.stop is False


def test_round_yield_filters_by_round():
    log = [_b(0, 10, examined=50, round=1), _b(1, 0, examined=50, round=2)]
    assert round_yield_below(log, x=0.05, round=1).stop is False
    assert round_yield_below(log, x=0.05, round=2).stop is True


def test_round_yield_zero_examined_is_exhausted_not_error():
    result = round_yield_below([_b(0, 0, examined=0)], x=0.05)
    assert result.stop is True
    assert "exhausted" in result.reason
    assert round_yield_below([], x=0.05).stop is True


def test_seed_recovery_share():
    log = [_b(0, 2, included_ids=("a", "b")), _b(1, 1, included_ids=("c", "z"))]
    target = ["a", "b", "c", "d"]
    assert seed_recovery(log, target, min_share=0.75).stop is True
    assert seed_recovery(log[:1], target, min_share=0.75).stop is False
    assert seed_recovery(log, [], min_share=0.5).refused is True


def test_caps_always_stop():
    log = [_b(0, 1, round=1, calls=40, cost=0.4, seconds=30),
           _b(1, 1, round=2, calls=40, cost=0.4, seconds=30)]
    assert caps(log, max_rounds=2).stop is True
    assert "max_rounds" in caps(log, max_rounds=2).reason
    assert caps(log, max_calls=80).stop is True
    assert caps(log, max_cost=0.8).stop is True
    assert caps(log, max_seconds=60).stop is True
    assert caps(log, max_rounds=3, max_calls=81, max_cost=0.9, max_seconds=61).stop is False
    assert caps(log).stop is False


def test_combine_all_needs_every_rule_and_any_needs_one():
    stop = lambda log: caps(log, max_calls=0)  # noqa: E731  (0 calls reached)
    go = lambda log: caps(log, max_calls=10**9)  # noqa: E731
    log = _log(1)
    assert combine(log, [stop, go], mode="any").stop is True
    assert combine(log, [stop, go], mode="all").stop is False
    assert combine(log, [stop, stop], mode="all").stop is True


def test_decide_is_advisory_flag_only_and_lists_every_result():
    log = _log(0, 0)
    rules = [lambda l: no_new_in_k_batches(l, k=2), lambda l: round_yield_below(l, x=0.05)]
    decision = decide(log, rules)
    assert decision.advisory is True
    assert decision.stop is True
    assert len(decision.results) == 2
    assert decide(log, rules, advisory=False).advisory is False


def test_defaults_are_labelled_untested_draft():
    log = _log(0, 0)
    assert no_new_in_k_batches(log).numbers["defaults"] == "UNTESTED_DRAFT"
    assert round_yield_below(log).numbers["defaults"] == "UNTESTED_DRAFT"
    assert no_new_in_k_batches(log, k=2).numbers["defaults"] == "explicit"
    assert round_yield_below(log, x=0.05).numbers["defaults"] == "explicit"
