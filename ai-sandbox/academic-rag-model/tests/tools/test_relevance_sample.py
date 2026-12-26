import json

import pytest

from tools.relevance_sample import build_sample, evaluate, main


def _entry(title, abstract=None):
    entry = {"title": title, "status": "relevant"}
    if abstract is not None:
        entry["candidate"] = {"title": title, "abstract": abstract}
    return entry


def _write(path, manifest):
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _manifest(count=20):
    return {f"10.1/{i}": _entry(f"Title {i}", f"Abstract {i}" if i % 2 else None) for i in range(count)}


def test_build_sample_is_reproducible_for_a_seed(tmp_path):
    manifest = _manifest()
    first = _write(tmp_path / "a.json", manifest)
    second = _write(tmp_path / "b.json", dict(reversed(list(manifest.items()))))

    sample = build_sample(first, 8, seed=3)

    assert len(sample) == 8
    assert len({item["key"] for item in sample}) == 8
    assert build_sample(second, 8, seed=3) == sample
    assert build_sample(first, 8, seed=4) != sample


def test_build_sample_takes_everything_when_n_exceeds_the_population(tmp_path):
    manifest = {
        "old": {"title": "Only a title"},
        "new": _entry("With abstract", "Some text"),
        "untitled": {"status": "failed"},
    }

    sample = build_sample(_write(tmp_path / "seen.json", manifest), 100, seed=0)

    by_key = {item["key"]: item for item in sample}
    assert by_key == {
        "old": {"key": "old", "title": "Only a title", "abstract": None, "scored_from": "title", "label": None},
        "new": {"key": "new", "title": "With abstract", "abstract": "Some text", "scored_from": "abstract",
                "label": None},
    }
    assert build_sample(tmp_path / "missing.json", 5, seed=0) == []


def _item(title, label, abstract=None):
    return {"title": title, "abstract": abstract, "label": label}


def test_evaluate_reports_title_and_abstract_scored_separately():
    scores = {"a-hit": 0.9, "a-miss": 0.2, "a-false": 0.6, "t-hit": 0.4, "t-false": 0.5}
    labelled = [
        _item("x", True, "a-hit"),
        _item("x", True, "a-miss"),
        _item("x", False, "a-false"),
        _item("t-hit", True),
        _item("t-false", False),
        _item("unlabelled", None),
    ]

    report = evaluate(labelled, scores.__getitem__, [0.4, 0.95])

    assert report["unlabelled"] == 1
    abstract, title = report["abstract"], report["title"]
    assert (abstract["count"], abstract["relevant"]) == (3, 2)
    assert (title["count"], title["relevant"]) == (2, 1)
    assert abstract["thresholds"][0] == {
        "threshold": 0.4, "tp": 1, "fp": 1, "fn": 1, "tn": 0, "precision": 0.5, "recall": 0.5,
    }
    assert title["thresholds"][0] == {
        "threshold": 0.4, "tp": 1, "fp": 1, "fn": 0, "tn": 0, "precision": 0.5, "recall": 1.0,
    }
    # nothing selected: precision is undefined, recall is zero
    assert abstract["thresholds"][1]["precision"] is None
    assert abstract["thresholds"][1]["recall"] == 0.0


def test_evaluate_handles_empty_groups():
    report = evaluate([], lambda text: 1.0, [0.5])

    for group in ("abstract", "title"):
        assert report[group]["count"] == 0
        assert report[group]["thresholds"][0]["precision"] is None
        assert report[group]["thresholds"][0]["recall"] is None


def test_evaluate_rejects_a_label_that_is_not_a_boolean():
    with pytest.raises(ValueError):
        evaluate([_item("t", "no")], lambda text: 1.0, [0.5])


def test_cli_writes_the_sample_as_json(tmp_path):
    seen = _write(tmp_path / "seen.json", _manifest())
    out = tmp_path / "sample.json"

    assert main(["--seen", str(seen), "--out", str(out), "--n", "5", "--seed", "1"]) == 0

    assert json.loads(out.read_text(encoding="utf-8")) == build_sample(seen, 5, seed=1)
