"""Run the pytest suite as one subprocess per top-level tests/ package, so
memory is released between chunks instead of accumulating across one long
process (see docs/superpowers/specs/2026-10-16-test-suite-memory.md).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# pytest exit codes that are not a real failure of the tests themselves:
# 0 = all passed, 5 = no tests were collected for that target.
# Everything else (1 = test failures, 2 = collection error, 3 = internal
# error, 4 = usage error, or a crash/kill code) counts as failed -- the
# chunked gate must not be weaker than a plain `pytest tests/ -q` run,
# whose caller already treated `returncode != 0` as failed.
_NON_FAILING_RETURNCODES = {0, 5}


def chunk_failed(returncode: int) -> bool:
    return returncode not in _NON_FAILING_RETURNCODES


def discover_chunks(tests_dir: Path) -> list[str]:
    if not tests_dir.is_dir():
        return []
    return sorted(
        p.name
        for p in tests_dir.iterdir()
        if p.is_dir() and p.name != "__pycache__"
    )


def discover_root_test_files(tests_dir: Path) -> list[str]:
    """Loose tests/test_*.py files that discover_chunks (directories only)
    would otherwise silently drop."""
    if not tests_dir.is_dir():
        return []
    return sorted(
        f"tests/{p.name}"
        for p in tests_dir.iterdir()
        if p.is_file() and p.name.startswith("test_") and p.suffix == ".py"
    )


@dataclass
class ChunkResult:
    name: str
    returncode: int
    seconds: float
    stdout: str


# Sentinel returncode for a subprocess that never ran at all (e.g. the
# interpreter path was wrong) -- not in _NON_FAILING_RETURNCODES, so
# chunk_failed() correctly flags it, and distinct from any real pytest
# exit code.
_COULD_NOT_START = -1
# Sentinel for a chunk killed at its time limit; also counts as failed.
TIMED_OUT = -2
_EMPTY_AFTER_DEFERRAL = -3
# A healthy chunk takes a few minutes. The limit only exists so that an
# unattended run cannot wait forever on a test that never returns.
CHUNK_TIMEOUT_SECONDS = 3600


def _kill_tree(proc: subprocess.Popen) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       capture_output=True, stdin=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.kill()


def run_tree(cmd: list[str], *, timeout: float | None = None,
             capture_output: bool = False, **kwargs) -> subprocess.CompletedProcess:
    """`subprocess.run` whose timeout holds when the command has children.

    `subprocess.run` kills only the direct child on timeout and then waits, with no
    limit, for the output pipes; a grandchild that inherited them keeps it blocked.
    This kills the whole process tree. stdin is closed so nothing can wait on input.
    """
    if capture_output:
        kwargs["stdout"] = kwargs["stderr"] = subprocess.PIPE
    kwargs.setdefault("stdin", subprocess.DEVNULL)
    if os.name != "nt":
        kwargs.setdefault("start_new_session", True)
    proc = subprocess.Popen(cmd, **kwargs)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:  # an orphan still holds a pipe: give up on its output
            stdout = stderr = None
        raise subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr) from None
    except BaseException:
        _kill_tree(proc)
        raise
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def _run_one(name: str, cmd: list[str], project_root: Path, runner) -> ChunkResult:
    started = time.monotonic()
    try:
        proc = runner(
            cmd,
            cwd=project_root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=CHUNK_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        partial = exc.output if isinstance(exc.output, str) else ""
        return ChunkResult(
            name=name,
            returncode=TIMED_OUT,
            seconds=time.monotonic() - started,
            stdout=f"{partial}\nchunk timed out after {CHUNK_TIMEOUT_SECONDS}s; process tree killed",
        )
    except OSError as exc:
        return ChunkResult(
            name=name,
            returncode=_COULD_NOT_START,
            seconds=time.monotonic() - started,
            stdout=f"could not start subprocess for {cmd!r}: {exc}",
        )
    return ChunkResult(
        name=name,
        returncode=proc.returncode,
        seconds=time.monotonic() - started,
        stdout=proc.stdout,
    )


def run_all(
    project_root: Path,
    *,
    include_local_llm: bool = False,
    runner=run_tree,
    only: list[str] | None = None,
    ignore: list[str] | None = None,
) -> tuple[str, list[ChunkResult], float]:
    """Run the selected test chunks, with `only` matching ChunkResult.name.

    A run without a package or root test chunk fails. The opt-in local_llm
    pass does not count toward that requirement.
    """
    tests_dir = project_root / "tests"
    results: list[ChunkResult] = []
    total_started = time.monotonic()

    ignored = sorted(set(ignore or ()))

    def run_chunk(name: str, targets: list[str], excluded: list[str]) -> None:
        cmd = [sys.executable, "-m", "pytest", *targets, "-q", "-m", "not local_llm"]
        cmd.extend(f"--ignore={path}" for path in excluded)
        if targets:
            result = _run_one(name, cmd, project_root, runner)
        else:
            result = ChunkResult(name, 5, 0.0, "")
        if excluded and result.returncode == 5:
            result.returncode = _EMPTY_AFTER_DEFERRAL
            result.stdout += "\nNo tests collected with deferrals. Run the full check without deferrals."
        results.append(result)

    for chunk in discover_chunks(tests_dir):
        if only is not None and chunk not in only:
            continue
        run_chunk(chunk, [f"tests/{chunk}"], [path for path in ignored if path.startswith(f"tests/{chunk}/")])

    root_files = discover_root_test_files(tests_dir)
    if root_files and (only is None or "(root)" in only):
        root_ignored = [path for path in ignored if path in root_files]
        # pytest collects explicitly named files even when --ignore names them.
        run_chunk("(root)", [path for path in root_files if path not in root_ignored], root_ignored)

    # A moved or missing tests/ folder must not read as a pass.
    no_chunks = not results

    if include_local_llm:
        cmd = [sys.executable, "-m", "pytest", "tests/", "-q", "-m", "local_llm"]
        results.append(_run_one("local_llm (opt-in)", cmd, project_root, runner))

    failed = no_chunks or any(chunk_failed(r.returncode) for r in results)
    return "failed" if failed else "passed", results, time.monotonic() - total_started


MAX_FILES_PER_PROCESS = 60


def run_selected(
    project_root: Path,
    test_files: list[str],
    *,
    runner=run_tree,
    max_files: int = MAX_FILES_PER_PROCESS,
) -> tuple[str, list[ChunkResult], float]:
    """Run selected test files, one subprocess per top-level package (and per
    `max_files` batch within a large package), so a wide selection keeps the memory
    behaviour of run_all instead of becoming one long-lived pytest process."""
    groups: dict[str, list[str]] = {}
    for path in sorted(test_files):
        parts = path.split("/")
        groups.setdefault(parts[1] if len(parts) > 2 else "(root)", []).append(path)
    results: list[ChunkResult] = []
    total_started = time.monotonic()
    for name in sorted(groups):
        files = groups[name]
        batches = [files[i:i + max_files] for i in range(0, len(files), max_files)]
        for number, batch in enumerate(batches, 1):
            label = name if len(batches) == 1 else f"{name} [{number}/{len(batches)}]"
            cmd = [sys.executable, "-m", "pytest", *batch, "-q", "-m", "not local_llm"]
            results.append(_run_one(label, cmd, project_root, runner))
    status = "failed" if any(chunk_failed(r.returncode) for r in results) else "passed"
    return status, results, time.monotonic() - total_started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-local-llm",
        action="store_true",
        help="also run local_llm-marked tests as one additional pass",
    )
    args = parser.parse_args(argv)

    status, results, total_seconds = run_all(
        PROJECT_ROOT, include_local_llm=args.include_local_llm
    )

    for r in results:
        outcome = "FAILED" if chunk_failed(r.returncode) else "passed"
        print(f"[{outcome}] tests/{r.name} ({r.seconds:.1f}s)")
        if chunk_failed(r.returncode):
            print(r.stdout[-4000:])

    if not results:
        print(f"No test chunks found under {PROJECT_ROOT / 'tests'}")
    print(f"=== {status} in {total_seconds:.1f}s across {len(results)} chunk(s) ===")
    return 1 if status == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
