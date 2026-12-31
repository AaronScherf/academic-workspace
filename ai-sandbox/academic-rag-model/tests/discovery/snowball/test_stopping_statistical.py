import pytest

from discovery.snowball.stopping import Batch, capture_recapture, chao_lower_bound, knee


def _ranked(*news, examined=100):
    return [Batch(index=i, examined=examined, new_included=n, ranked=True) for i, n in enumerate(news)]


def test_knee_refuses_unranked_log():
    log = [Batch(index=0, examined=1000, new_included=5)]
    result = knee(log)
    assert result.refused is True
    assert result.stop is False
    assert "ranked" in result.reason


def test_knee_too_few_examined_does_not_stop():
    result = knee(_ranked(30, 0, 0, 0, 0))  # 500 examined, below the source's 1000 minimum
    assert result.stop is False
    assert "too few examined" in result.reason


def test_knee_stops_on_flattened_curve():
    # 1000 examined with 300 found, then 1000 more with none: slope ratio 300 >= 156 - min(300, 150) = 6.
    # Slope ratio is the restated Cormack and Grossman rule (Bron et al.); see the survey note.
    flat = knee(_ranked(*([30] * 10 + [0] * 10)))
    assert flat.stop is True
    assert flat.numbers["slope_ratio"] >= flat.numbers["bound"]
    assert flat.numbers["bound"] == 6


def test_knee_does_not_stop_on_steady_curve():
    steady = knee(_ranked(*([15] * 20)))
    assert steady.stop is False
    assert steady.numbers["slope_ratio"] < steady.numbers["bound"]


def _found_by(counts):
    """counts: {captures: number of items captured that many times}; returns a one-batch log."""
    found_by, i = {}, 0
    for captures, n in counts.items():
        for _ in range(n):
            found_by[f"i{i}"] = tuple(f"r{c}" for c in range(captures))
            i += 1
    return [Batch(index=0, examined=100, new_included=i, included_ids=tuple(found_by), found_by=found_by)]


def test_chao_lower_bound_known_values():
    result = chao_lower_bound(_found_by({1: 10, 2: 5, 3: 15}))  # n=30, f1=10, f2=5
    assert result.numbers["observed"] == 30
    assert result.numbers["unseen_lower_bound"] == 10.0  # f1**2 / (2 * f2)
    assert result.numbers["estimated_total"] == 40.0


def test_chao_interval_brackets_the_estimate():
    result = chao_lower_bound(_found_by({1: 10, 2: 5, 3: 15}))
    assert 30 < result.numbers["interval_low"] < 40.0 < result.numbers["interval_high"]


def test_chao_bias_corrected_form_only_when_no_doubletons_allowed():
    log = _found_by({1: 10, 3: 20})
    assert chao_lower_bound(log).refused is True
    allowed = chao_lower_bound(log, min_doubletons=0)
    assert allowed.refused is False
    assert allowed.numbers["unseen_lower_bound"] == pytest.approx(10 * 9 / 2)  # f1(f1-1) / (2 (f2+1))


def test_chao_refuses_when_no_doubletons():
    result = chao_lower_bound(_found_by({1: 10, 3: 20}))
    assert result.refused is True
    assert result.stop is False
    assert "doubletons" in result.reason
    assert "estimated_total" not in result.numbers


def test_chao_refuses_without_found_by():
    result = chao_lower_bound([Batch(index=0, examined=10, new_included=2, included_ids=("a", "b"))])
    assert result.refused is True


def _routes(only_a, only_b, both):
    found_by = {}
    for i in range(only_a):
        found_by[f"a{i}"] = ("A",)
    for i in range(only_b):
        found_by[f"b{i}"] = ("B",)
    for i in range(both):
        found_by[f"c{i}"] = ("A", "B")
    return [Batch(index=0, examined=200, new_included=len(found_by), included_ids=tuple(found_by),
                  found_by=found_by)]


def test_capture_recapture_chapman():
    result = capture_recapture(_routes(only_a=40, only_b=20, both=20), "A", "B")  # A=60, B=40, overlap 20
    assert result.numbers["estimated_total"] == pytest.approx(61 * 41 / 21 - 1, abs=0.1)
    assert result.numbers["unseen"] == pytest.approx(61 * 41 / 21 - 1 - 80, abs=0.1)


def test_capture_recapture_refuses_small_overlap_and_flags_dependence():
    assert capture_recapture(_routes(40, 20, 1), "A", "B").refused is True
    assert "independence" in capture_recapture(_routes(40, 20, 20), "A", "B").reason


def test_estimators_label_themselves_as_bounds():
    assert chao_lower_bound(_found_by({1: 10, 2: 5, 3: 15})).numbers["kind"] == "bound"
    assert capture_recapture(_routes(40, 20, 20), "A", "B").numbers["kind"] == "bound"
