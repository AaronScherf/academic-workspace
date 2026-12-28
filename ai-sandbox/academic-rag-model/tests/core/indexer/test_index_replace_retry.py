"""On Windows a scanner or reader can hold an index file open for a moment, so the atomic
replace raises PermissionError. It happened after paid embedding calls, which were then lost."""
import os
from unittest.mock import patch

import pytest

from core.indexer.chunk_index import load_chunks, save_chunks
from core.indexer.index_card import load_courses, load_shard, save_courses, save_shard

SAVES = {
    "cards": (lambda root: save_shard(root, "math-camp", [{"file_id": "a"}]),
              lambda root: load_shard(root, "math-camp")),
    "courses": (lambda root: save_courses(root, {"math-camp": {"course": "math-camp"}}),
                lambda root: load_courses(root)),
    "chunks": (lambda root: save_chunks(root, "math-camp", [{"file_id": "a"}]),
               lambda root: load_chunks(root, "math-camp")),
}


def _denied(times):
    real, calls = os.replace, []

    def replace(source, target):
        calls.append(target)
        if times is None or len(calls) <= times:
            raise PermissionError(13, "Access is denied")
        real(source, target)

    return replace, calls


def _temporaries(root):
    return [name for _, _, names in os.walk(root) for name in names if name.endswith(".tmp")]


@pytest.mark.parametrize("name", SAVES)
def test_a_briefly_denied_replace_is_retried(tmp_path, name):
    save, load = SAVES[name]
    replace, calls = _denied(2)
    with patch("os.replace", replace), patch("time.sleep"):
        save(str(tmp_path))
    assert load(str(tmp_path))
    assert len(calls) == 3
    assert not _temporaries(tmp_path)


@pytest.mark.parametrize("name", SAVES)
def test_a_replace_that_stays_denied_raises_after_a_bounded_wait(tmp_path, name):
    save, _ = SAVES[name]
    replace, calls = _denied(None)
    with patch("os.replace", replace), patch("time.sleep") as sleep:
        with pytest.raises(PermissionError):
            save(str(tmp_path))
    assert len(calls) == 6
    assert sum(call.args[0] for call in sleep.call_args_list) < 5
    assert not _temporaries(tmp_path)
