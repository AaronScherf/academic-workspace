from discovery.snowball.roundlog import append_record, batches_from_records, load_records, rounds_path


def test_append_and_load_roundtrip_ascii(tmp_path):
    append_record(tmp_path, {"kind": "batch", "run_id": "r1", "title": "Caf\u00e9 \u2013 study"})
    append_record(tmp_path, {"kind": "round", "run_id": "r2"})
    raw = rounds_path(tmp_path).read_bytes()
    raw.decode("ascii")  # no non-ASCII bytes on disk
    assert [r["run_id"] for r in load_records(tmp_path)] == ["r1", "r2"]
    assert load_records(tmp_path, run_id="r2") == [{"kind": "round", "run_id": "r2"}]
    assert load_records(tmp_path)[0]["title"] == "Caf\u00e9 \u2013 study"


def test_load_skips_truncated_last_line_and_next_append_starts_fresh(tmp_path):
    append_record(tmp_path, {"kind": "batch", "run_id": "r1"})
    with rounds_path(tmp_path).open("ab") as f:
        f.write(b'{"kind": "batch", "run_')  # a write that died part way
    assert len(load_records(tmp_path)) == 1
    append_record(tmp_path, {"kind": "round", "run_id": "r1"})
    assert [r["kind"] for r in load_records(tmp_path)] == ["batch", "round"]


def test_load_missing_file_is_empty(tmp_path):
    assert load_records(tmp_path) == []


def test_batches_from_records_maps_fields_and_ignores_other_kinds():
    records = [
        {"kind": "round", "run_id": "r"},
        {"kind": "batch", "run_id": "r", "index": 3, "round": 2, "examined": 50, "new_included": 4,
         "included_ids": ["a", "b"], "found_by": {"a": ["references:W1"], "b": ["citations:W1", "references:W2"]},
         "calls": 7, "cost": 0.07, "seconds": 12.5},
    ]
    (batch,) = batches_from_records(records)
    assert (batch.index, batch.round, batch.examined, batch.new_included) == (3, 2, 50, 4)
    assert batch.included_ids == ("a", "b")
    assert batch.found_by == {"a": ("references:W1",), "b": ("citations:W1", "references:W2")}
    assert (batch.calls, batch.cost, batch.seconds) == (7, 0.07, 12.5)
