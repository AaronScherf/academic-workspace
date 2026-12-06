import unittest
from pathlib import Path

from tools.run_tests_chunked import (
    ChunkResult,
    discover_chunks,
    discover_root_test_files,
    main,
    run_all,
)


def test_discover_chunks_lists_immediate_subdirs_only(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "agent").mkdir()
    (tests_dir / "core").mkdir()
    (tests_dir / "__pycache__").mkdir()
    (tests_dir / "conftest.py").write_text("", encoding="utf-8")

    assert discover_chunks(tests_dir) == ["agent", "core"]


def test_run_all_runs_one_subprocess_per_chunk_and_aggregates_failure(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "agent").mkdir()
    (tests_dir / "core").mkdir()

    calls = []

    class FakeCompleted:
        def __init__(self, returncode, stdout):
            self.returncode = returncode
            self.stdout = stdout

    def fake_runner(cmd, **kwargs):
        calls.append(cmd)
        if "tests/agent" in cmd:
            return FakeCompleted(1, "FAILED agent test")
        return FakeCompleted(0, "ok")

    status, results, seconds = run_all(tmp_path, runner=fake_runner)

    assert status == "failed"
    assert [r.name for r in results] == ["agent", "core"]
    assert [r.returncode for r in results] == [1, 0]
    assert len(calls) == 2
    assert all("-m" in cmd and "not local_llm" in cmd for cmd in calls)


def test_run_all_adds_ignore_only_to_the_owning_chunk(tmp_path):
    for name in ("agent", "tools"):
        (tmp_path / "tests" / name).mkdir(parents=True)
    root_test = "tests/test_root.py"
    (tmp_path / root_test).touch()
    (tmp_path / "tests/test_other_root.py").touch()
    calls = []

    def runner(cmd, **_kwargs):
        calls.append(cmd)
        return type("Completed", (), {"returncode": 0, "stdout": "ok"})()

    tool_test = "tests/tools/test_deferred.py"
    status, _, _ = run_all(tmp_path, runner=runner, ignore=[tool_test, root_test])
    assert status == "passed"
    assert [[arg for arg in cmd if arg.startswith("--ignore=")] for cmd in calls] == [
        [], [f"--ignore={tool_test}"], [f"--ignore={root_test}"],
    ]


def test_run_all_does_not_pass_an_ignored_root_file_as_an_explicit_target(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_keep.py").write_text("def test_keep(): pass\n", encoding="utf-8")
    (tests / "test_defer.py").write_text("def test_defer(): assert False\n", encoding="utf-8")

    status, results, _ = run_all(tmp_path, ignore=["tests/test_defer.py"])
    assert status == "passed", results[0].stdout
    assert "1 passed" in results[0].stdout


def test_run_all_deferral_cannot_hide_a_chunk_with_no_tests(tmp_path):
    path = "tests/tools/test_only.py"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).touch()

    class Empty:
        returncode = 5
        stdout = "no tests ran"

    status, results, _ = run_all(tmp_path, runner=lambda *_a, **_kw: Empty(), ignore=[path])
    assert status == "failed"
    assert results[0].name == "tools"
    assert "no tests" in results[0].stdout


def test_run_all_treats_no_tests_collected_as_not_failed(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "empty_pkg").mkdir()

    class FakeCompleted:
        returncode = 5  # pytest's "no tests collected"
        stdout = "no tests ran"

    status, results, seconds = run_all(tmp_path, runner=lambda cmd, **kw: FakeCompleted())

    assert status == "passed"
    assert results[0].returncode == 5


def test_run_all_passes_when_every_chunk_passes(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "agent").mkdir()

    class FakeCompleted:
        returncode = 0
        stdout = "ok"

    status, results, seconds = run_all(tmp_path, runner=lambda cmd, **kw: FakeCompleted())

    assert status == "passed"


def test_run_all_treats_collection_error_as_failed(tmp_path):
    """Finding (final review, Critical): pytest exit code 2 is a collection
    error -- e.g. this branch's own jsonschema ModuleNotFoundError. Only
    checking `returncode == 1` let that pass as green."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "broken").mkdir()

    class FakeCompleted:
        returncode = 2
        stdout = "ImportError: No module named 'jsonschema'"

    status, results, seconds = run_all(tmp_path, runner=lambda cmd, **kw: FakeCompleted())

    assert status == "failed"


def test_run_all_treats_a_crash_exit_code_as_failed(tmp_path):
    """Finding (final review, Critical): a crashed/killed subprocess (e.g.
    Windows access-violation 0xC0000005, or an internal pytest error = 3)
    returns a code that is neither 0, 1 nor 5 -- must still count as
    failed, which is the exact scenario the OOM this branch fixes used to
    produce."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "crashy").mkdir()

    class FakeCompleted:
        returncode = 0xC0000005
        stdout = ""

    status, results, seconds = run_all(tmp_path, runner=lambda cmd, **kw: FakeCompleted())

    assert status == "failed"


def test_discover_root_test_files_lists_top_level_test_py_only(tmp_path):
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_a.py").write_text("", encoding="utf-8")
    (tests_dir / "test_b.py").write_text("", encoding="utf-8")
    (tests_dir / "conftest.py").write_text("", encoding="utf-8")
    (tests_dir / "agent").mkdir()

    assert discover_root_test_files(tests_dir) == ["tests/test_a.py", "tests/test_b.py"]


def test_run_all_also_runs_top_level_test_files(tmp_path):
    """Finding (final review, Important): discover_chunks only lists
    directories, so a loose tests/test_*.py file (this branch added one:
    tests/test_pytest_ini_markers.py) was silently dropped by both the
    chunked runner and, through it, the land_branch landing gate."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_root.py").write_text("", encoding="utf-8")

    calls = []

    class FakeCompleted:
        returncode = 0
        stdout = "ok"

    def fake_runner(cmd, **kwargs):
        calls.append(cmd)
        return FakeCompleted()

    status, results, seconds = run_all(tmp_path, runner=fake_runner)

    assert any("tests/test_root.py" in cmd for cmd in calls)
    assert any(r.name == "(root)" for r in results)


def test_run_all_reports_a_chunk_whose_subprocess_cannot_start(tmp_path):
    """Review Focus: a subprocess that can't start (bad interpreter path,
    permissions, etc.) must surface as a clear failure naming the attempted
    command, not an uncaught traceback with no chunk name."""
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "agent").mkdir()

    def broken_runner(cmd, **kwargs):
        raise OSError("[WinError 2] The system cannot find the file specified")

    status, results, seconds = run_all(tmp_path, runner=broken_runner)

    assert status == "failed"
    assert results[0].name == "agent"
    assert "cannot find the file" in results[0].stdout
    assert "pytest" in results[0].stdout  # names the attempted command


def test_main_returns_nonzero_and_prints_failing_chunk_stdout(monkeypatch, capsys):
    # Patches run_all itself, not subprocess.run: run_all's `runner=subprocess.run`
    # default is bound once at import time, so patching the subprocess module's
    # attribute afterward would not reach it -- main() looks up `run_all` as a
    # bare module-global name on every call, so patching that name does.
    fake_results = [ChunkResult(name="agent", returncode=1, seconds=1.0, stdout="AssertionError: boom")]
    monkeypatch.setattr(
        "tools.run_tests_chunked.run_all",
        lambda project_root, include_local_llm=False: ("failed", fake_results, 1.0),
    )

    exit_code = main([])

    assert exit_code == 1
    captured = capsys.readouterr()
    assert "agent" in captured.out
    assert "boom" in captured.out


class _Done:
    def __init__(self, returncode=0, stdout="ok"):
        self.returncode = returncode
        self.stdout = stdout


def _ok(cmd, **kwargs):
    return _Done()


def test_run_all_fails_when_tests_dir_is_missing(tmp_path):
    status, results, _ = run_all(tmp_path, runner=_ok)
    assert (status, results) == ("failed", [])


def test_run_all_fails_when_only_matches_nothing(tmp_path):
    (tmp_path / "tests" / "core").mkdir(parents=True)
    status, results, _ = run_all(tmp_path, runner=_ok, only=["gone"])
    assert (status, results) == ("failed", [])


def test_local_llm_pass_alone_does_not_make_an_empty_run_pass(tmp_path):
    (tmp_path / "tests").mkdir()
    status, _, _ = run_all(tmp_path, runner=_ok, include_local_llm=True)
    assert status == "failed"


def test_main_says_so_when_no_chunks_ran(monkeypatch, capsys):
    monkeypatch.setattr("tools.run_tests_chunked.run_all", lambda *a, **k: ("failed", [], 0.0))
    assert main([]) == 1
    assert "No test chunks found" in capsys.readouterr().out


def test_run_selected_runs_one_subprocess_per_package(tmp_path):
    from tools.run_tests_chunked import run_selected
    calls = []

    def fake_runner(cmd, **kwargs):
        calls.append(cmd)
        return _Done()

    status, results, _ = run_selected(
        tmp_path,
        ["tests/core/test_a.py", "tests/agent/x/test_c.py", "tests/core/test_b.py", "tests/test_root.py"],
        runner=fake_runner,
    )

    assert status == "passed"
    assert [r.name for r in results] == ["(root)", "agent", "core"]
    core = next(c for c in calls if "tests/core/test_a.py" in c)
    assert core[core.index("tests/core/test_a.py"):core.index("tests/core/test_a.py") + 2] == [
        "tests/core/test_a.py", "tests/core/test_b.py"]
    assert all("not local_llm" in c for c in calls)


def test_run_selected_splits_a_large_package_into_batches(tmp_path):
    from tools.run_tests_chunked import run_selected
    files = [f"tests/core/test_{n:02d}.py" for n in range(5)]
    calls = []

    def fake_runner(cmd, **kwargs):
        calls.append([a for a in cmd if a.startswith("tests/")])
        return _Done()

    _, results, _ = run_selected(tmp_path, files, runner=fake_runner, max_files=2)

    assert calls == [files[0:2], files[2:4], files[4:5]]
    assert [r.name for r in results] == ["core [1/3]", "core [2/3]", "core [3/3]"]


def test_run_selected_reports_failure_but_not_no_tests_collected(tmp_path):
    from tools.run_tests_chunked import run_selected
    codes = iter([1, 5])
    status, results, _ = run_selected(
        tmp_path, ["tests/agent/test_a.py", "tests/core/test_b.py"],
        runner=lambda cmd, **kw: _Done(next(codes)))
    assert status == "failed"
    assert [r.returncode for r in results] == [1, 5]


def test_run_selected_with_nothing_selected_passes_without_running(tmp_path):
    from tools.run_tests_chunked import run_selected
    status, results, _ = run_selected(
        tmp_path, [], runner=lambda cmd, **kw: (_ for _ in ()).throw(AssertionError("ran")))
    assert (status, results) == ("passed", [])


class OnlyChunksTests(unittest.TestCase):
    def test_only_limits_the_run_to_the_named_chunks(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from tools.run_tests_chunked import run_all
        with tempfile.TemporaryDirectory() as directory:
            tests = Path(directory) / "tests"
            for name in ("core", "tools"):
                (tests / name).mkdir(parents=True)
            (tests / "test_root.py").write_text("", encoding="utf-8")

            def fake(cmd, **kwargs):
                return SimpleNamespace(returncode=0, stdout="")

            def names(only):
                return [r.name for r in run_all(Path(directory), runner=fake, only=only)[1]]

            self.assertEqual(names(["tools"]), ["tools"])
            self.assertEqual(names(["(root)"]), ["(root)"])
            self.assertEqual(names(None), ["core", "tools", "(root)"])
