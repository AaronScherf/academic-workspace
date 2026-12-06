"""Guards that keep the unattended full-main run from blocking forever."""
import faulthandler
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from git_fixture import make_repo
from tools import git_workflow, land_branch
from tools import run_tests_chunked as chunked


class RunTreeTests(unittest.TestCase):
    def test_returns_output_and_exit_code(self):
        done = chunked.run_tree(
            [sys.executable, "-c", "print('hi'); raise SystemExit(3)"],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual((done.returncode, done.stdout.strip()), (3, "hi"))

    def test_timeout_is_not_held_open_by_a_grandchild_that_has_the_pipes(self):
        child = (
            "import subprocess, sys, time;"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)']);"
            "time.sleep(90)"
        )
        started = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            chunked.run_tree([sys.executable, "-c", child], capture_output=True, timeout=5)
        self.assertLess(time.monotonic() - started, 25)


class ChunkTimeoutTests(unittest.TestCase):
    def test_timed_out_chunk_is_a_failure_and_later_chunks_still_run(self):
        seen = []

        def runner(cmd, **kwargs):
            seen.append(kwargs["timeout"])
            if "tests/a" in cmd:
                raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], output="partial")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        with tempfile.TemporaryDirectory() as directory:
            for name in ("a", "b"):
                (Path(directory) / "tests" / name).mkdir(parents=True)
            status, results, _ = chunked.run_all(Path(directory), runner=runner)
        self.assertEqual(status, "failed")
        self.assertEqual([r.name for r in results], ["a", "b"])
        self.assertEqual(results[0].returncode, chunked.TIMED_OUT)
        self.assertIn("timed out", results[0].stdout)
        self.assertIn("partial", results[0].stdout)
        self.assertEqual(seen, [chunked.CHUNK_TIMEOUT_SECONDS] * 2)


class RunGitTests(unittest.TestCase):
    def test_git_never_prompts_and_has_a_time_limit(self):
        done = subprocess.CompletedProcess([], 0, "out", "")
        with patch("tools.git_workflow.run_tree", return_value=done) as runner:
            self.assertEqual(git_workflow.run_git(["status"], Path(".")), "out")
        kwargs = runner.call_args.kwargs
        self.assertEqual(kwargs["env"]["GIT_TERMINAL_PROMPT"], "0")
        self.assertEqual(kwargs["timeout"], git_workflow.GIT_TIMEOUT_SECONDS)

    def test_git_timeout_is_a_git_error(self):
        expired = subprocess.TimeoutExpired("git", 1)
        with patch("tools.git_workflow.run_tree", side_effect=expired):
            with self.assertRaisesRegex(git_workflow.GitError, "timed out"):
                git_workflow.run_git(["fetch"], Path("."))


class FullMainUnattendedTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = make_repo(Path(self._tmp.name) / "repo")

    def tearDown(self):
        faulthandler.cancel_dump_traceback_later()
        if land_branch._trace_file is not None:
            land_branch._trace_file.close()
            land_branch._trace_file = None
        self._tmp.cleanup()

    def test_fetch_is_retried_once(self):
        calls = []

        def flaky(args, cwd):
            calls.append(args)
            if len(calls) == 1:
                raise land_branch.GitError("git fetch timed out")
            return ""

        with patch("tools.land_branch.run_git", side_effect=flaky):
            land_branch.fetch_main(self.repo)
        self.assertEqual(len(calls), 2)

    def test_full_main_command_traces_its_stages_and_arms_the_stack_dump(self):
        entry = {"sha": "a" * 40, "result": "passed", "seconds": 1.0,
                 "failed_chunks": [], "flaky_chunks": []}
        with patch("tools.land_branch.full_main", return_value=entry), \
                patch.dict("os.environ", {}), \
                patch("faulthandler.dump_traceback_later") as arm:
            code = land_branch.main(["full-main", "--worktree", str(self.repo)])
        self.assertEqual(code, 0)
        self.assertTrue(arm.call_args.kwargs["repeat"])
        trace = (self.repo / ".git" / land_branch.TRACE_NAME).read_text(encoding="utf-8")
        for stage in ("started", "run finished: passed", "returning 0"):
            self.assertIn(stage, trace)


if __name__ == "__main__":
    unittest.main()
