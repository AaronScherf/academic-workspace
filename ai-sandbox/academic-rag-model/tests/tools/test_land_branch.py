import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from git_fixture import git, make_repo, write_and_commit
from tools.git_workflow import dirty_files
from tools import land_branch as lb
from reference_checker import review as reference_review
from tools.land_branch import (
    LandingError,
    check,
    find_overlaps,
    preflight,
    project_relative,
    rebase_onto_main,
    run_checks,
    select_test_targets,
)
from tools.run_tests_chunked import ChunkResult


class LandBranchTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.repo = make_repo(self.tmp / "repo")
        self.wt = self.tmp / "wt"
        git(self.repo, "worktree", "add", "-q", "-b", "claude/t", str(self.wt), "main")

    def tearDown(self):
        self._tmp.cleanup()

    def test_check_records_and_prints_deferrals_only_when_full_is_not_requested(self):
        write_and_commit(self.wt, {"ai-sandbox/academic-rag-model/agent/unmapped.py": "x = 1\n"}, "code")
        lb.append_log(self.wt, {"event": "scheduled_full", "result": "passed",
                               "sha": git(self.repo, "rev-parse", "main").strip()})
        expected = [
            "tests/tools/test_audit_website_sync.py",
            "tests/tools/test_audit_website_sync_git.py",
            "tests/tools/test_land_branch.py",
            "tests/tools/test_land_website.py",
            "tests/tools/test_website_sync_scan.py",
        ]
        for full in (False, True):
            with self.subTest(full=full), patch("tools.land_branch.run_all",
                                               return_value=("passed", [], 0.1)) as run:
                result = check(self.wt, full=full)
                self.assertEqual(result.deferred_tests, [] if full else expected)
                self.assertEqual(lb.read_log(self.wt)[-1]["deferred_tests"], result.deferred_tests)
                if full:
                    run.assert_called_once_with(self.wt / lb.PROJECT_SUBDIR)
                else:
                    self.assertEqual(run.call_args.kwargs["ignore"], expected)
                with patch("builtins.print") as output:
                    lb.print_summary(result)
                lines = [str(c.args[0]) for c in output.call_args_list]
                deferred = [line for line in lines if line.startswith("Deferred to the nightly run:")]
                self.assertEqual(deferred, [] if full else ["Deferred to the nightly run: " + ", ".join(expected)])

    def test_changed_research_note_scope_excludes_delete_and_pure_rename(self):
        note = "ai-sandbox/research/notes/new.md"
        write_and_commit(self.wt, {note: "# source\n"}, "add research note")
        self.assertEqual(lb.changed_research_notes(self.wt), [note])
        git(self.wt, "mv", note, "ai-sandbox/research/notes/renamed.md")
        git(self.wt, "commit", "-qm", "rename note")
        self.assertEqual(lb.changed_research_notes(self.wt), ["ai-sandbox/research/notes/renamed.md"])
        git(self.wt, "rm", "ai-sandbox/research/notes/renamed.md")
        git(self.wt, "commit", "-qm", "delete note")
        self.assertEqual(lb.changed_research_notes(self.wt), [])
        write_and_commit(self.wt, {"docs/other.md": "# elsewhere\n"}, "outside research")
        self.assertEqual(lb.changed_research_notes(self.wt), [])

        # A pure rename of a note already on main is not a new citation check.
        original = "ai-sandbox/research/notes/original.md"
        write_and_commit(self.repo, {original: "# source\n"}, "main note")
        lb.rebase_onto_main(self.wt)
        git(self.wt, "mv", original, "ai-sandbox/research/notes/moved.md")
        git(self.wt, "commit", "-qm", "pure rename")
        self.assertEqual(lb.changed_research_notes(self.wt), [])

    def test_code_only_check_does_not_construct_citation_client(self):
        write_and_commit(self.wt, {"core/new.py": "x = 1\n"}, "code only")
        with patch("tools.land_branch.RegistryClient") as client, \
             patch("tools.land_branch.run_checks", return_value=("passed", [], 0.1)):
            result = check(self.wt, subdir="")
        client.assert_not_called()
        self.assertEqual(result.citation_gate, [])

    def test_check_stops_on_recorded_citation_defect(self):
        note = "ai-sandbox/research/notes/cited.md"
        write_and_commit(self.wt, {note: "# References\n"}, "research note")
        real_gate = reference_review.gate
        store = self.tmp / "review"

        def isolated_gate(paths, client, *, repo_root):
            return real_gate(paths, client, repo_root=repo_root, store=store)

        row = {"identifier": "10.1234/issue", "citation": "Smith (2020)", "line": 1,
               "tier": "TITLE_WRONG", "reason": "wrong title", "evidence": "",
               "registry_answer": {"record": {"title": "Right title"}}}
        with patch("tools.land_branch.run_checks", return_value=("passed", [], 0.1)), \
             patch("tools.land_branch.reference_review.gate", side_effect=isolated_gate), \
             patch("reference_checker.review.check_note", return_value=[row]):
            with self.assertRaisesRegex(LandingError, "citation gate: .*defects=1.*fix the note"):
                check(self.wt, subdir="")
        self.assertEqual(git(self.repo, "rev-parse", "main"), git(self.repo, "rev-parse", "HEAD"))

    def test_land_reruns_citation_gate_before_merge(self):
        note = "ai-sandbox/research/notes/cited.md"
        write_and_commit(self.wt, {note: "# References\n"}, "research note")
        clean = reference_review.GateResult([reference_review.NoteGateResult(note, 0, 0, 0, 1)])
        defect = reference_review.GateResult([reference_review.NoteGateResult(note, 1, 0, 0, 1)])
        with patch("tools.land_branch.run_checks", return_value=("passed", [], 0.1)), \
             patch("tools.land_branch.reference_review.gate", return_value=clean):
            result = check(self.wt, subdir="")
        self.assertEqual(result.citation_gate[0]["url_only"], 1)
        with patch("tools.land_branch.reference_review.gate", return_value=defect):
            with self.assertRaisesRegex(LandingError, "citation gate: .*defects=1"):
                lb.land(self.wt, result.change_id, subdir="")
        self.assertNotEqual(git(self.repo, "rev-parse", "main"), git(self.wt, "rev-parse", "HEAD"))

    def test_preflight_refuses_main(self):
        with self.assertRaisesRegex(LandingError, "on main"):
            preflight(self.repo)

    def test_preflight_refuses_published_branch(self):
        write_and_commit(self.wt, {"core/b.py": "b = 1\n"}, "branch work")
        git(self.repo, "update-ref", "refs/remotes/origin/claude/t", "claude/t")
        with self.assertRaisesRegex(LandingError, "published"):
            preflight(self.wt)

    def test_preflight_refuses_detached_head(self):
        git(self.wt, "checkout", "-q", "--detach")
        with self.assertRaisesRegex(LandingError, "detached"):
            preflight(self.wt)

    def test_preflight_refuses_dirty_worktree(self):
        (self.wt / "scratch.txt").write_text("x", encoding="utf-8")
        with self.assertRaisesRegex(LandingError, "uncommitted"):
            preflight(self.wt)

    def test_rebase_is_noop_when_branch_already_has_main(self):
        self.assertFalse(rebase_onto_main(self.wt))

    def test_rebase_onto_moved_main_changes_sha(self):
        write_and_commit(self.wt, {"core/branch.py": "b = 1\n"}, "branch work")
        write_and_commit(self.repo, {"core/other.py": "o = 1\n"}, "main work")
        before = git(self.wt, "rev-parse", "HEAD").strip()
        self.assertTrue(rebase_onto_main(self.wt))
        self.assertNotEqual(git(self.wt, "rev-parse", "HEAD").strip(), before)

    def test_conflicting_rebase_is_aborted_and_named(self):
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        write_and_commit(self.repo, {"core/a.py": "x = 3\n"}, "main edit")
        before = git(self.wt, "rev-parse", "HEAD").strip()
        with self.assertRaises(LandingError) as ctx:
            rebase_onto_main(self.wt)
        self.assertIn("core/a.py", str(ctx.exception))
        self.assertEqual(git(self.wt, "rev-parse", "HEAD").strip(), before)
        self.assertEqual(dirty_files(self.wt), set())

    def test_conflicting_rebase_names_files_with_spaces_whole(self):
        write_and_commit(self.wt, {"core/a b.py": "x = 2\n"}, "branch edit")
        write_and_commit(self.repo, {"core/a b.py": "x = 3\n"}, "main edit")
        with self.assertRaises(LandingError) as ctx:
            rebase_onto_main(self.wt)
        self.assertIn("core/a b.py", str(ctx.exception))

    def test_rebase_abort_failure_does_not_replace_the_conflict_error(self):
        from unittest.mock import patch
        import tools.land_branch as land_branch
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        write_and_commit(self.repo, {"core/a.py": "x = 3\n"}, "main edit")
        real_run_git = land_branch.run_git

        def fake_run_git(args, cwd):
            if args[0] == "rebase" and args[-1] != "--abort":
                raise land_branch.GitError("conflict")
            if args == ["rebase", "--abort"]:
                raise land_branch.GitError("abort also failed")
            return real_run_git(args, cwd)

        with patch("tools.land_branch.run_git", side_effect=fake_run_git):
            with self.assertRaises(LandingError):
                rebase_onto_main(self.wt)

    def test_overlap_ignores_paths_only_main_changed(self):
        write_and_commit(self.wt, {"core/branch.py": "b = 1\n"}, "branch work")
        write_and_commit(self.repo, {"core/main_only.py": "m = 1\n"}, "main work")
        self.assertEqual(find_overlaps(self.wt, {"core/branch.py"}), [])

    def test_overlap_reports_uncommitted_main_checkout_edit(self):
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        (self.repo / "core" / "a.py").write_text("x = 9\n", encoding="utf-8")
        self.assertEqual(find_overlaps(self.wt, {"core/a.py"}), ["core/a.py"])

    def test_test_targets_maps_changed_packages(self):
        (self.repo / "tests" / "core").mkdir(parents=True)
        (self.repo / "tests" / "core" / "test_a.py").write_text("from core.a import x\n", encoding="utf-8")
        (self.repo / "tests" / "core" / "test_x.py").write_text("", encoding="utf-8")
        self.assertEqual(
            select_test_targets({"core/a.py", "docs/readme.md"}, self.repo),
            ["tests/core/test_a.py"],
        )

    def test_project_relative_strips_subproject_prefix(self):
        self.assertEqual(
            project_relative({"ai-sandbox/academic-rag-model/core/a.py", "docs/x.md"},
                             "ai-sandbox/academic-rag-model"),
            {"core/a.py"},
        )

    def test_check_passes_with_passing_mapped_tests(self):
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        write_and_commit(self.wt, {"tests/core/test_ok.py": "from core.a import x\n\ndef test_ok():\n    assert x == 2\n"}, "add test")
        result = check(self.wt, subdir="")
        self.assertEqual(result.checks, "passed")
        self.assertEqual(result.check_targets, ["tests/core/test_ok.py"])
        self.assertEqual(result.branch, "claude/t")

    def test_check_fails_with_failing_test(self):
        write_and_commit(self.wt, {"tests/core/test_bad.py": "def test_bad():\n    assert False\n"}, "add bad test")
        result = check(self.wt, subdir="")
        self.assertEqual(result.checks, "failed")

    def test_check_run_from_subfolder_uses_worktree_root(self):
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        result = check(self.wt / "core", subdir="")
        self.assertEqual(result.overlaps, [])
        self.assertEqual(result.branch, "claude/t")
        # "run everything" now goes through the chunked runner (final
        # review, Important), which reports the real chunks it found
        # instead of the literal "tests/" placeholder -- this fixture has
        # no tests/ directory at all, so that's an empty chunk list.
        self.assertEqual(result.check_targets, [])

    def test_check_maps_test_helper_only_change_to_its_directory(self):
        (self.repo / "tests" / "core").mkdir(parents=True)
        write_and_commit(
            self.repo,
            {"tests/core/test_existing.py": "def test_existing():\n    assert True\n"},
            "seed existing passing test",
        )
        wt2 = self.tmp / "wt2"
        git(self.repo, "worktree", "add", "-q", "-b", "claude/t2", str(wt2), "main")
        write_and_commit(wt2, {"tests/core/fixture.py": "VALUE = 1\n"}, "add helper fixture")
        result = check(wt2, subdir="")
        self.assertEqual(result.checks, "passed")
        self.assertEqual(result.check_targets, ["tests/core/test_existing.py"])

    def test_check_skips_docs_only_branch(self):
        write_and_commit(self.wt, {"docs/note.md": "hi\n"}, "docs only")
        result = check(self.wt, subdir="")
        self.assertEqual(result.checks, "skipped")
        self.assertEqual(result.check_targets, [])

    def test_check_runs_full_suite_for_non_py_non_doc_change(self):
        # A dependency pin, lockfile, or test fixture can change what the
        # suite does without touching a .py file -- must not be treated as
        # skippable the way a Markdown-only branch is.
        (self.repo / "tests" / "core").mkdir(parents=True)
        write_and_commit(
            self.repo, {"tests/core/test_existing.py": "def test_existing():\n    assert True\n"},
            "seed existing passing test",
        )
        wt2 = self.tmp / "wt2"
        git(self.repo, "worktree", "add", "-q", "-b", "claude/t2", str(wt2), "main")
        write_and_commit(wt2, {"requirements.txt": "pytest==9\n"}, "pin a dependency")
        result = check(wt2, subdir="")
        self.assertEqual(result.checks, "passed")
        # Real chunk list (this fixture has tests/core/), not the literal
        # "tests/" placeholder -- see test_check_run_from_subfolder_uses_worktree_root.
        self.assertEqual(result.check_targets, ["tests/core"])

    def test_check_runs_full_suite_for_docs_mixed_with_other_change(self):
        write_and_commit(self.wt, {"docs/note.md": "hi\n", "requirements.txt": "pytest==9\n"}, "mixed")
        result = check(self.wt, subdir="")
        self.assertNotEqual(result.checks, "skipped")
        # This fixture has no tests/ directory, so the real chunk list is empty.
        self.assertEqual(result.check_targets, [])

    def test_check_skips_tests_for_outside_project_data(self):
        write_and_commit(self.wt, {"other/data.json": "{}\n"}, "non-project data")
        with patch("tools.land_branch.run_all") as runner:
            result = check(self.wt, subdir="ai-sandbox/academic-rag-model")
        runner.assert_not_called()
        self.assertEqual(result.checks, "skipped")
        self.assertEqual(result.selection_reason, "outside_project_only")
        self.assertEqual(result.outside_paths, 1)

    def test_check_skips_tests_for_one_transcribed_pdf(self):
        # The logged 912.8 s case: hub Markdown plus two regenerated index shards.
        hub = "ai-sandbox/academic-hub"
        write_and_commit(self.wt, {
            f"{hub}/academic_notes/microecon/lecture_notes/processed_outputs/L1.md": "# L1\n",
            f"{hub}/.index/courses.json": "{}\n",
            f"{hub}/.index/microecon.json": "[]\n",
        }, "transcribe one pdf")
        with patch("tools.land_branch.run_all") as runner:
            result = check(self.wt, subdir="ai-sandbox/academic-rag-model")
        runner.assert_not_called()
        self.assertEqual(result.checks, "skipped")
        self.assertEqual(result.selection_reason, "outside_project_only")

    def test_core_to_agent_rename_runs_full(self):
        (self.wt / "agent").mkdir()
        git(self.wt, "mv", "core/a.py", "agent/a.py")
        git(self.wt, "commit", "-qm", "move core file")
        with patch("tools.land_branch.run_all", return_value=("passed", [], 0.1)) as runner:
            result = check(self.wt, subdir="")
        self.assertEqual(result.selection_reason, "moved_or_deleted_file")
        runner.assert_called_once()


class LandingLogTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.repo = make_repo(self.tmp / "repo")
        self.wt = self.tmp / "wt"
        git(self.repo, "worktree", "add", "-q", "-b", "claude/t", str(self.wt), "main")

    def tearDown(self):
        self._tmp.cleanup()

    def _entries(self):
        import json
        from tools.land_branch import log_path
        return [json.loads(line) for line in log_path(self.wt).read_text(encoding="utf-8").splitlines()]

    def test_log_lives_in_shared_git_dir(self):
        from tools.land_branch import log_path
        from tools.git_workflow import git_common_dir
        self.assertEqual(log_path(self.wt).parent.resolve(), git_common_dir(self.wt).resolve())

    def test_refused_check_is_logged_then_raised(self):
        from tools.land_branch import LandingError, check
        (self.wt / "scratch.txt").write_text("x", encoding="utf-8")
        with self.assertRaises(LandingError):
            check(self.wt, subdir="")
        entries = self._entries()
        self.assertEqual(entries[-1]["event"], "refused")
        self.assertIn("uncommitted", entries[-1]["reason"])

    def test_successful_check_is_logged(self):
        from tools.land_branch import check
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        check(self.wt, subdir="")
        entry = self._entries()[-1]
        self.assertEqual(entry["event"], "check")
        self.assertEqual(entry["branch"], "claude/t")
        self.assertIn("rebased", entry)
        self.assertIn("check_seconds", entry)
        self.assertEqual(entry["selection_reason"], "no_tests_for_code")
        self.assertNotIn("full_reason", entry)
        self.assertEqual(entry["changed_packages"], ["core"])
        self.assertEqual(entry["changed_extensions"], [".py"])
        self.assertIn("chunk_timings", entry)

    def test_targeted_check_logs_timing_and_returncode(self):
        (self.repo / "tests" / "agent").mkdir(parents=True)
        write_and_commit(self.repo, {"tests/agent/test_ok.py": "from agent.a import x\n\ndef test_ok():\n    assert x == 1\n",
                                     "agent/a.py": "x = 1\n"}, "seed tests")
        git(self.wt, "rebase", "main")
        write_and_commit(self.wt, {"agent/a.py": "x = 1  # edited\n"}, "agent change")
        result = check(self.wt, subdir="")
        self.assertEqual(result.checks, "passed")
        self.assertEqual(result.selection_reason, "targeted")
        self.assertEqual(result.check_targets, ["tests/agent/test_ok.py"])
        self.assertEqual(len(result.chunk_timings), 1)
        self.assertEqual(result.chunk_timings[0]["name"], "agent")
        self.assertEqual(result.chunk_timings[0]["returncode"], 0)
        self.assertGreater(result.chunk_timings[0]["seconds"], 0)
        self.assertEqual(self._entries()[-1]["chunk_timings"], result.chunk_timings)

    def test_check_computes_selection_reason_once(self):
        from tools.land_branch import selection_reason
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        with patch("tools.land_branch.selection_reason", wraps=selection_reason) as classify:
            check(self.wt, subdir="")
        self.assertEqual(classify.call_count, 1)

    def test_record_writes_outcome_for_sha(self):
        from tools.land_branch import record
        record(self.wt, "abc123", "landed")
        entry = self._entries()[-1]
        self.assertEqual(entry["event"], "outcome")
        self.assertEqual(entry["sha"], "abc123")
        self.assertEqual(entry["outcome"], "landed")

    def test_record_rejects_unknown_outcome(self):
        from tools.land_branch import record
        with self.assertRaises(ValueError):
            record(self.wt, "abc123", "merged")

    def test_approved_check_prefers_stronger_pass(self):
        from tools.land_branch import append_log, approved_check
        base = {"event": "check", "branch": "claude/t", "change_id": "same",
                "checks": "passed", "sha": "a", "base": "base"}
        append_log(self.wt, {**base, "selection_reason": "explicit_full", "full": True})
        append_log(self.wt, {**base, "selection_reason": "targeted", "full": False, "sha": "b"})
        self.assertEqual(approved_check(self.wt, "claude/t", "same")["sha"], "a")

    def test_approved_check_newer_skip_beats_stale_policy_pass(self):
        # An older pass under superseded policy (non_py_file) must not outrank
        # a newer check of the same diff that the current policy skips.
        from tools.land_branch import append_log, approved_check
        base = {"event": "check", "branch": "claude/t", "change_id": "same", "full": False}
        append_log(self.wt, {**base, "checks": "passed", "selection_reason": "non_py_file", "sha": "old"})
        append_log(self.wt, {**base, "checks": "skipped", "selection_reason": "outside_project_only", "sha": "new"})
        self.assertEqual(approved_check(self.wt, "claude/t", "same")["sha"], "new")

    def test_approved_check_newest_wins_without_explicit_full(self):
        from tools.land_branch import append_log, approved_check
        base = {"event": "check", "branch": "claude/t", "change_id": "same", "full": False}
        append_log(self.wt, {**base, "checks": "passed", "selection_reason": "core_change", "sha": "old"})
        append_log(self.wt, {**base, "checks": "passed", "selection_reason": "targeted", "sha": "new"})
        self.assertEqual(approved_check(self.wt, "claude/t", "same")["sha"], "new")


class RunChecksFullSuiteTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_full_run_reports_missing_test_chunks(self):
        from contextlib import redirect_stdout
        from io import StringIO

        output = StringIO()
        with redirect_stdout(output):
            result = run_checks(self.tmp, set(), True)

        self.assertEqual(result[:2], ("failed", []))
        self.assertIn(f"No test chunks found under {self.tmp / 'tests'}", output.getvalue())

    def test_python_with_unreferenced_data_runs_only_the_selected_tests(self):
        (self.tmp / "tests" / "agent").mkdir(parents=True)
        (self.tmp / "agent").mkdir()
        (self.tmp / "agent" / "a.py").write_text("x = 1\n", encoding="utf-8")
        (self.tmp / "tests" / "agent" / "test_a.py").write_text("from agent.a import x\n", encoding="utf-8")
        fake = [ChunkResult(name="agent", returncode=0, seconds=1.0, stdout="ok")]
        with patch("tools.land_branch.run_all") as everything, \
                patch("tools.land_branch.run_selected", return_value=("passed", fake, 1.0)) as selected:
            status, targets, _ = run_checks(self.tmp, {"agent/a.py", "agent/data.json"}, False)
        everything.assert_not_called()
        selected.assert_called_once()
        self.assertEqual(selected.call_args.args[1], ["tests/agent/test_a.py"])
        self.assertEqual((status, targets), ("passed", ["tests/agent/test_a.py"]))

    def test_unreferenced_data_skips_tests(self):
        with patch("tools.land_branch.run_all") as everything:
            result = run_checks(self.tmp, {"docs/trackers/unused.json"}, False)
        everything.assert_not_called()
        self.assertEqual(result, ("skipped", [], 0.0))

    def test_selection_rules(self):
        from tools.land_branch import selection_reason
        for rel, text in {
            "core/a.py": "x = 1\n", "agent/a.py": "x = 1\n", "pipelines/b.py": "x = 1\n",
            "mystery/a.py": "x = 1\n",
            "tests/core/test_a.py": "from core.a import x\n",
            "tests/agent/test_a.py": "from agent.a import x\n",
            "tests/pipelines/test_b.py": "from pipelines.b import x\n",
        }.items():
            (self.tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / rel).write_text(text, encoding="utf-8")
        cases = [
            ({"docs/a.md", "core/a.py"}, False, "targeted"),  # core no longer means everything
            ({"agent/a.py", "agent/data.json"}, False, "targeted"),  # unreferenced data adds nothing
            ({"agent/a.py", "pipelines/b.py"}, False, "targeted_multi"),
            ({"core/a.py"}, False, "targeted"),
            ({"agent/unused.json"}, False, "data_unreferenced"),
            ({"conftest.py"}, False, "helper_change"),
            ({"requirements.txt"}, False, "config_change"),
            ({"mystery/a.py"}, False, "no_tests_for_code"),
            ({"core/gone.py"}, False, "moved_or_deleted_file"),
            ({"docs/a.md"}, False, "doc_only"),
            ({"agent/a.py"}, True, "explicit_full"),
        ]
        for changed, full, expected in cases:
            with self.subTest(changed=changed):
                self.assertEqual(selection_reason(changed, self.tmp, full), expected)

    def test_empty_diff_skips(self):
        from tools.land_branch import selection_reason
        self.assertEqual(selection_reason(set(), self.tmp), "doc_only")

    @patch("tools.land_branch.OUTSIDE_TEST_TARGETS", {"sample/config.json": ("tests/core/test_sample.py",)})
    def test_outside_project_selection_rules(self):
        from tools.land_branch import selection_reason
        for rel, text in {"agent/a.py": "x = 1\n", "tests/agent/test_a.py": "from agent.a import x\n",
                          "tests/tools/test_t.py": "import os\n"}.items():
            (self.tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / rel).write_text(text, encoding="utf-8")
        hub = "ai-sandbox/academic-hub"
        cases = [
            (set(), {f"{hub}/.index/courses.json", f"{hub}/.index/microecon.json",
                     f"{hub}/academic_notes/microecon/x.md"}, "outside_project_only"),
            (set(), {"ai-sandbox/research/helper.py"}, "outside_project_only"),
            (set(), {"sample/config.json"}, "targeted_outside"),
            ({"agent/a.py"}, {"sample/config.json"}, "targeted"),
            ({"docs/a.md"}, {"sample/config.json"}, "targeted_outside"),
            (set(), {"sample/config.json", "examples/sample.txt"}, "allowlist_hit"),
            (set(), {"examples/sample.txt"}, "allowlist_hit"),
            (set(), {"ai-sandbox/.obsidian/app.json"}, "outside_project_only"),
            (set(), {"ai-sandbox/research/independent-research/notes/00_overview-and-strategy/"
                     "03_novelty-check/Novelty Check - Summary - v3.md"}, "doc_only"),
            (set(), {".githooks/pre-commit"}, "guard_policy_change"),
            ({"tools/land_branch.py"}, set(), "guard_policy_change"),
            ({"tools/guard_binaries_allow.txt"}, set(), "guard_policy_change"),
            ({"tools/impact_selection.py"}, set(), "guard_policy_change"),
            ({"tools/run_tests_chunked.py"}, set(), "guard_policy_change"),
            ({"agent/a.py"}, {f"{hub}/.index/courses.json"}, "targeted"),
            ({"docs/a.md"}, {f"{hub}/.index/courses.json"}, "outside_project_only"),
        ]
        for changed, outside, expected in cases:
            with self.subTest(changed=changed, outside=outside):
                self.assertEqual(selection_reason(changed, self.tmp, False, outside), expected)

    def test_live_hub_config_does_not_select_tests(self):
        from tools.land_branch import selection_reason

        outside = {"ai-sandbox/academic-hub/hub_config.json"}
        self.assertEqual(selection_reason(set(), self.tmp, False, outside), "outside_project_only")

    def test_outside_project_only_skips_without_running_tests(self):
        with patch("tools.land_branch.run_all") as runner:
            status, targets, seconds = run_checks(
                self.tmp, set(), False, outside={"ai-sandbox/academic-hub/.index/courses.json"})
        runner.assert_not_called()
        self.assertEqual((status, targets, seconds), ("skipped", [], 0.0))

    def test_allowlist_hit_and_guard_change_run_full_suite(self):
        (self.tmp / "tests" / "agent").mkdir(parents=True)
        fake = [ChunkResult(name="agent", returncode=0, seconds=1.0, stdout="ok")]
        for changed, outside in (
            (set(), {"examples/sample.txt"}),
            ({"tools/land_branch.py"}, set()),
        ):
            with self.subTest(changed=changed, outside=outside), \
                    patch("tools.land_branch.run_all", return_value=("passed", fake, 1.0)) as runner:
                run_checks(self.tmp, changed, False, outside=outside)
            runner.assert_called_once_with(self.tmp)

    @patch("tools.land_branch.OUTSIDE_TEST_TARGETS", {"sample/config.json": ("tests/core/test_sample.py",)})
    def test_mapped_config_change_runs_only_its_target(self):
        sample_test = "tests/core/test_sample.py"
        (self.tmp / sample_test).parent.mkdir(parents=True)
        (self.tmp / sample_test).write_text("def test_x():\n    pass\n", encoding="utf-8")
        outside = {"sample/config.json"}
        with patch("tools.land_branch.run_all") as full, \
                patch("tools.land_branch.run_selected", return_value=("passed", [], 1.0)) as selected:
            status, targets, _ = run_checks(self.tmp, set(), False, outside=outside)
        full.assert_not_called()
        selected.assert_called_once_with(self.tmp, [sample_test])
        self.assertEqual((status, targets), ("passed", [sample_test]))

    @patch("tools.land_branch.OUTSIDE_TEST_TARGETS", {"sample/config.json": ("tests/core/test_sample.py",)})
    def test_mapped_config_target_is_added_to_code_targets(self):
        from tools.land_branch import OUTSIDE_TEST_TARGETS
        sample_test = "tests/core/test_sample.py"
        self.assertEqual(OUTSIDE_TEST_TARGETS["sample/config.json"], (sample_test,))
        for rel, text in {sample_test: "def test_x():\n    pass\n", "agent/a.py": "x = 1\n",
                          "tests/agent/test_a.py": "from agent.a import x\n"}.items():
            (self.tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / rel).write_text(text, encoding="utf-8")
        with patch("tools.land_branch.run_selected", return_value=("passed", [], 1.0)):
            _, targets, _ = run_checks(self.tmp, {"agent/a.py"}, False,
                                       outside={"sample/config.json"})
        self.assertEqual(sorted(targets), ["tests/agent/test_a.py", sample_test])

    def test_full_run_uses_chunked_runner_and_reports_failure(self):
        fake_results = [
            ChunkResult(name="agent", returncode=0, seconds=1.0, stdout="ok"),
            ChunkResult(name="core", returncode=1, seconds=2.0, stdout="boom"),
        ]
        with patch(
            "tools.land_branch.run_all",
            return_value=("failed", fake_results, 3.0),
        ) as mock_run_all:
            status, targets, seconds = run_checks(self.tmp, changed=set(), full=True)

        mock_run_all.assert_called_once_with(self.tmp)
        self.assertEqual(status, "failed")
        self.assertEqual(targets, ["tests/agent", "tests/core"])
        self.assertEqual(seconds, 3.0)

    def test_full_run_reports_failure_for_a_non_one_exit_code(self):
        """Final review, Critical: a collection error (exit 2) or a crash
        must still fail the gate, not just exit code 1."""
        fake_results = [ChunkResult(name="tools", returncode=2, seconds=1.0, stdout="ImportError")]
        with patch("tools.land_branch.run_all", return_value=("failed", fake_results, 1.0)):
            status, targets, seconds = run_checks(self.tmp, changed=set(), full=True)

        self.assertEqual(status, "failed")

    def test_non_full_run_with_no_mapped_targets_also_uses_chunked_runner(self):
        """Final review, Important: `full=False` with no mapped test targets
        falls back to running tests/ as a whole -- that fallback must go
        through the chunked runner too, or a routine incremental
        `land_branch check` (e.g. after a requirements.txt pin, which maps
        to no test directory) can OOM the same way `--full` used to."""
        fake_results = [ChunkResult(name="agent", returncode=0, seconds=1.0, stdout="ok")]
        with patch(
            "tools.land_branch.run_all",
            return_value=("passed", fake_results, 1.0),
        ) as mock_run_all:
            status, targets, seconds = run_checks(
                self.tmp, changed={"requirements.txt"}, full=False
            )

        mock_run_all.assert_called_once_with(self.tmp)
        self.assertEqual(status, "passed")
        self.assertEqual(targets, ["tests/agent"])


class RetestDecisionTests(unittest.TestCase):
    """What a land-time re-test must run (TODO-0103)."""

    HUB = "ai-sandbox/academic-hub"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _tree(self, files):
        for rel, text in files.items():
            (self.tmp / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.tmp / rel).write_text(text, encoding="utf-8")

    def test_overlap_table(self):
        from tools.land_branch import overlap_tests
        self.assertEqual(overlap_tests({"a", "b"}, {"b", "c"}), {"b"})
        self.assertEqual(overlap_tests(None, {"c"}), {"c"})
        self.assertEqual(overlap_tests({"a"}, None), {"a"})
        self.assertIsNone(overlap_tests(None, None))
        self.assertEqual(overlap_tests({"a"}, {"c"}), set())

    def test_shared_dependency_is_in_the_overlap(self):
        from tools.land_branch import affected_tests, overlap_tests
        self._tree({"core/a.py": "A = 1\n", "core/b.py": "B = 1\n",
                    "core/x.py": "from core.a import A\nfrom core.b import B\n",
                    "tests/core/test_x.py": "import core.x\n"})
        both = overlap_tests(affected_tests({"core/a.py"}, set(), self.tmp),
                             affected_tests({"core/b.py"}, set(), self.tmp))
        self.assertIn("tests/core/test_x.py", both)

    def test_unbounded_sides(self):
        from tools.land_branch import affected_tests
        self._tree({"conftest.py": "", "requirements.txt": "", "tools/land_branch.py": ""})
        for changed, outside in (({"conftest.py"}, set()), ({"requirements.txt"}, set()),
                                 ({"tools/land_branch.py"}, set()), ({"core/gone.py"}, set()),
                                 (set(), {"examples/sample.txt"})):
            with self.subTest(changed=changed, outside=outside):
                self.assertIsNone(affected_tests(changed, outside, self.tmp))

    def test_a_python_file_outside_the_graph_is_unbounded(self):
        from tools.land_branch import affected_tests
        self._tree({"archive/old.py": "x = 1\n"})
        self.assertIsNone(affected_tests({"archive/old.py"}, set(), self.tmp))

    @patch("tools.land_branch.OUTSIDE_TEST_TARGETS", {"sample/config.json": ("tests/core/test_sample.py",)})
    def test_mapped_outside_target_counts(self):
        from tools.land_branch import affected_tests
        sample_test = "tests/core/test_sample.py"
        self._tree({sample_test: "def test_x():\n    pass\n"})
        self.assertEqual(affected_tests(set(), {"sample/config.json"}, self.tmp), {sample_test})

    def test_narrowing_off_reasons(self):
        from datetime import datetime, timedelta, timezone
        from tools.land_branch import narrowing_off_reason
        repo = make_repo(self.tmp / "repo")
        sha = git(repo, "rev-parse", "main").strip()
        git(repo, "checkout", "-q", "-b", "side")
        write_and_commit(repo, {"side.txt": "x\n"}, "side")
        side = git(repo, "rev-parse", "HEAD").strip()
        now = datetime(2026, 11, 26, 12, tzinfo=timezone.utc)

        def run(hours=1, result="passed", commit=sha):
            return {"event": "scheduled_full", "at": (now - timedelta(hours=hours)).isoformat(),
                    "sha": commit, "result": result}

        self.assertEqual(narrowing_off_reason([run()], repo, now), "")
        cases = {"none": [], "other events": [{"event": "land"}], "failed": [run(result="failed")],
                 "stale": [run(hours=49)], "side branch": [run(commit=side)],
                 "unknown sha": [run(commit="0" * 40)],
                 "newer failure": [run(hours=5), run(hours=1, result="failed")],
                 "no at": [{k: v for k, v in run().items() if k != "at"}],
                 "bad at": [{**run(), "at": "yesterday"}],
                 "no sha": [{k: v for k, v in run().items() if k != "sha"}],
                 "no result": [{k: v for k, v in run().items() if k != "result"}]}
        for name, entries in cases.items():
            with self.subTest(name):
                self.assertTrue(narrowing_off_reason(entries, repo, now))


class MainGuardLookupTests(unittest.TestCase):
    """`main_guard` when main has no module at GUARD_MODULE_PATH."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.repo = make_repo(tmp / "repo")
        self.wt = tmp / "wt"
        git(self.repo, "worktree", "add", "-q", "-b", "claude/t", str(self.wt), "main")

    def tearDown(self):
        self._tmp.cleanup()

    def test_judge_inside_the_judged_worktree_is_refused(self):
        with self.assertRaisesRegex(LandingError, "run it from the main checkout"):
            lb.require_main_judge(self.wt, self.wt / "tools/land_branch.py")

    def test_judge_in_the_main_checkout_is_accepted(self):
        lb.require_main_judge(self.wt, self.repo / lb.PROJECT_SUBDIR / "tools/land_branch.py")

    def test_judge_in_another_linked_worktree_is_refused(self):
        other = self.repo / ".worktrees/other"
        git(self.repo, "worktree", "add", "-qb", "codex/other", str(other), "main")
        running = other / lb.PROJECT_SUBDIR / "tools/land_branch.py"
        with self.assertRaisesRegex(LandingError, "run it from the main checkout"):
            lb.require_main_judge(self.wt, running)

    def test_judge_refuses_main_file_at_wrong_path(self):
        with self.assertRaisesRegex(LandingError, "run it from the main checkout"):
            lb.require_main_judge(self.wt, self.repo / "tools/land_branch.py")

    def test_judge_refuses_subdirectory_as_worktree(self):
        docs = self.wt / "docs"
        docs.mkdir()
        running = self.repo / lb.PROJECT_SUBDIR / "tools/land_branch.py"
        with self.assertRaisesRegex(LandingError, "worktree root"):
            lb.require_main_judge(docs, running)
        with self.assertRaisesRegex(LandingError, "worktree root"):
            lb.require_main_judge(docs, self.wt / lb.PROJECT_SUBDIR / "tools/land_branch.py")

    def test_judge_with_uncommitted_import_edits_is_refused(self):
        running = self.repo / lb.PROJECT_SUBDIR / "tools/land_branch.py"
        for package in ("tools", "reference_checker", "core"):
            with self.subTest(package=package):
                rel = f"{lb.PROJECT_SUBDIR}/{package}/module.py"
                write_and_commit(self.repo, {rel: "x = 1"}, "imported file")
                (self.repo / rel).write_text("x = 2", encoding="utf-8")
                with self.assertRaisesRegex(LandingError, "uncommitted"):
                    lb.require_main_judge(self.wt, running)
                git(self.repo, "restore", "--", rel)

    def test_judge_with_uncommitted_tool_edits_is_refused(self):
        rel = f"{lb.PROJECT_SUBDIR}/tools/land_branch.py"
        write_and_commit(self.repo, {rel: "x = 1"}, "add tool")
        (self.repo / rel).write_text("x = 2", encoding="utf-8")
        with self.assertRaisesRegex(LandingError, "uncommitted"):
            lb.require_main_judge(self.wt, self.repo / rel)

    def test_main_guard_refuses_when_project_is_on_main_without_a_guard(self):
        from tools.land_branch import main_guard
        write_and_commit(self.repo, {"ai-sandbox/academic-rag-model/core/x.py": "x = 1\n"}, "project")
        with self.assertRaisesRegex(LandingError, "binary guard"):
            main_guard(self.wt)

    def test_main_guard_refuses_when_the_guard_has_moved_on_main(self):
        from tools.land_branch import main_guard
        write_and_commit(self.repo, {"elsewhere/tools/guard_binaries.py": "x = 1\n"}, "moved")
        with self.assertRaisesRegex(LandingError, "binary guard"):
            main_guard(self.wt)

    def test_missing_privacy_guard_on_main_raises_once_main_uses_it(self):
        write_and_commit(self.repo, {f"{lb.PROJECT_SUBDIR}/tools/land_branch.py":
                                    "from tools import guard_privacy\n"}, "wire privacy guard")
        with self.assertRaisesRegex(LandingError, "privacy guard"):
            lb.main_privacy_guard(self.wt)

    def test_main_guard_uses_running_copy_for_a_bare_repo_bootstrap(self):
        self.assertIs(lb.main_guard(self.wt), lb.guard_binaries)


class LandByChangeIdTests(unittest.TestCase):
    """`land` lands an approved change, re-checking only what main's movement could affect."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.repo = make_repo(self.tmp / "repo")
        self._put_real_guard_on_main()
        self.origin = self.tmp / "origin.git"
        git(self.tmp, "init", "-q", "--bare", str(self.origin))
        git(self.repo, "remote", "add", "origin", str(self.origin))
        git(self.repo, "push", "-q", "origin", "main")
        self.wt = self.tmp / "wt"
        git(self.repo, "worktree", "add", "-q", "-b", "claude/t", str(self.wt), "main")

    def tearDown(self):
        self._tmp.cleanup()

    def _head(self, cwd, ref="HEAD"):
        return git(cwd, "rev-parse", ref).strip()

    def _approve(self, checks="passed"):
        from tools.land_branch import check
        with patch("tools.land_branch.run_checks", return_value=(checks, ["tests/core"], 0.1)):
            return check(self.wt, subdir="")

    def _approve_project(self):
        with patch("tools.land_branch.run_checks", return_value=("passed", ["tests/agent"], 0.1)):
            return check(self.wt)

    def _entries(self):
        import json
        from tools.land_branch import log_path
        return [json.loads(l) for l in log_path(self.wt).read_text(encoding="utf-8").splitlines()]

    # --- overlap re-test (TODO-0103) ---------------------------------------------------------

    P = "ai-sandbox/academic-rag-model/"

    def _project(self, cwd, files, message):
        write_and_commit(cwd, {self.P + rel: text for rel, text in files.items()}, message)

    def _branch_edits_a(self, extra_tests=(), full=False):
        """main has agent/a, b, c with tests; the branch edits agent/a and is approved."""
        seed = {"agent/a.py": "x = 0\n", "agent/b.py": "y = 0\n", "agent/c.py": "z = 0\n",
                "tests/agent/test_a.py": "import agent.a\n", "tests/tools/test_b.py": "import agent.b\n"}
        for first, second in extra_tests:
            seed[f"tests/tools/test_{first}{second}.py"] = f"import agent.{first}\nimport agent.{second}\n"
        self._project(self.repo, seed, "seed project")
        rebase_onto_main(self.wt)
        self._project(self.wt, {"agent/a.py": "x = 1\n"}, "branch edit")
        with patch("tools.land_branch.run_checks",
                   return_value=("passed", ["tests/agent/test_a.py"], 0.1)):
            return check(self.wt, full=full).change_id

    def _nightly_passed(self):
        from tools.land_branch import append_log
        append_log(self.wt, {"event": "scheduled_full", "result": "passed",
                             "sha": self._head(self.repo, "main")})

    def _land(self, cid):
        from tools.land_branch import land
        with patch("tools.land_branch.run_checks", return_value=("passed", ["t"], 0.1)) as rerun:
            return land(self.wt, cid), rerun

    def test_main_dependency_change_restores_deferred_landing_tests(self):
        landing = "tests/tools/test_land_branch.py"
        website_landing = "tests/tools/test_land_website.py"
        self._project(self.repo, {
            "tools/git_workflow.py": "x = 1\n",
            landing: "def test_landing(): pass\n",
            website_landing: "def test_website_landing(): pass\n",
            "tests/tools/test_other.py": "import tools.git_workflow\n",
        }, "seed disjoint tests")
        rebase_onto_main(self.wt)
        self._project(self.wt, {"agent/unmapped.py": "x = 2\n"}, "unbounded branch change")
        self._nightly_passed()
        approved = self._approve_project()
        self.assertIn(landing, approved.deferred_tests)
        self.assertIn(website_landing, approved.deferred_tests)

        self._project(self.repo, {"tools/git_workflow.py": "x = 2\n"}, "main changes Git workflow")
        result, rerun = self._land(approved.change_id)
        self.assertTrue(result.retested)
        self.assertEqual(rerun.call_args.kwargs["selected_targets"],
                         [landing, website_landing, "tests/tools/test_other.py"])

    def test_retest_runs_a_new_main_test_that_depends_on_the_branch(self):
        cid = self._branch_edits_a()
        self._project(self.repo, {"tests/tools/test_new.py": "import agent.a\n"}, "main adds a test")
        _, rerun = self._land(cid)
        self.assertIn("tests/tools/test_new.py", rerun.call_args.kwargs["selected_targets"])

    def test_overlap_retest_runs_only_shared_tests(self):
        cid = self._branch_edits_a(extra_tests=[("a", "b")])
        self._nightly_passed()
        self._project(self.repo, {"agent/b.py": "y = 1\n"}, "main code")
        result, rerun = self._land(cid)
        self.assertEqual(rerun.call_args.kwargs["selected_targets"], ["tests/tools/test_ab.py"])
        self.assertEqual(rerun.call_args.kwargs["reason"], "targeted")
        self.assertEqual((result.retest_mode, result.retest_files, result.narrowing_off), ("overlap", 1, ""))

    def test_empty_overlap_runs_nothing_and_lands(self):
        cid = self._branch_edits_a()
        self._nightly_passed()
        self._project(self.repo, {"agent/b.py": "y = 1\n"}, "main code")
        result, rerun = self._land(cid)
        rerun.assert_not_called()
        self.assertEqual((result.retested, result.retest_mode), (False, "overlap"))
        self.assertEqual(self._head(self.repo, "main"), self._head(self.wt))

    def test_narrowing_off_keeps_the_approved_selection(self):
        cid = self._branch_edits_a(extra_tests=[("a", "b")])
        self._project(self.repo, {"agent/b.py": "y = 1\n"}, "main code")
        result, rerun = self._land(cid)
        self.assertEqual(rerun.call_args.kwargs["selected_targets"],
                         ["tests/agent/test_a.py", "tests/tools/test_ab.py"])
        self.assertEqual(result.retest_mode, "approved")
        self.assertIn("no full-main run", result.narrowing_off)

    def test_explicit_full_is_never_narrowed(self):
        cid = self._branch_edits_a(full=True)
        self._nightly_passed()
        self._project(self.repo, {"agent/b.py": "y = 1\n"}, "main code")
        result, rerun = self._land(cid)
        self.assertIs(rerun.call_args.args[2], True)
        self.assertEqual(result.retest_mode, "approved")

    def test_main_changing_the_selector_is_not_narrowed(self):
        cid = self._branch_edits_a()
        self._nightly_passed()
        self._project(self.repo, {"tools/impact_selection.py": "x = 1\n"}, "main selector")
        result, rerun = self._land(cid)
        rerun.assert_called_once()
        self.assertEqual(result.retest_mode, "approved")

    def test_main_deleting_a_module_runs_the_branch_tests(self):
        cid = self._branch_edits_a()
        self._nightly_passed()
        git(self.repo, "rm", "-q", self.P + "agent/c.py")
        git(self.repo, "commit", "-q", "-m", "main deletes")
        result, rerun = self._land(cid)
        self.assertEqual(rerun.call_args.kwargs["selected_targets"], ["tests/agent/test_a.py"])
        self.assertEqual(result.retest_mode, "overlap")

    def test_both_sides_unbounded_runs_the_full_suite(self):
        self._branch_edits_a()
        self._nightly_passed()
        self._project(self.wt, {"conftest.py": "\n"}, "branch conftest")
        with patch("tools.land_branch.run_checks", return_value=("passed", ["tests/"], 0.1)):
            cid = check(self.wt).change_id
        self._project(self.repo, {"requirements.txt": "x\n"}, "main pin")
        result, rerun = self._land(cid)
        self.assertIs(rerun.call_args.args[2], True)
        self.assertEqual(result.retest_mode, "full")

    def test_second_main_move_selects_from_the_new_delta_only(self):
        from tools.land_branch import land
        cid = self._branch_edits_a(extra_tests=[("a", "b"), ("a", "c")])
        self._nightly_passed()
        wrapped, _ = self._move_main_then_ff([{self.P + "agent/b.py": "y = 1\n"},
                                              {self.P + "agent/c.py": "z = 1\n"}])
        with patch("tools.land_branch._ff_main", side_effect=wrapped), \
             patch("tools.land_branch.run_checks", return_value=("passed", ["t"], 0.1)) as rerun:
            land(self.wt, cid)
        self.assertEqual([c.kwargs["selected_targets"] for c in rerun.call_args_list],
                         [["tests/tools/test_ab.py"], ["tests/tools/test_ac.py"]])

    def test_selector_change_on_an_earlier_move_still_blocks_narrowing(self):
        from tools.land_branch import land
        cid = self._branch_edits_a(extra_tests=[("a", "b")])
        self._nightly_passed()
        wrapped, _ = self._move_main_then_ff([{self.P + "tools/impact_selection.py": "x = 1\n"},
                                              {self.P + "agent/b.py": "y = 1\n"}])
        with patch("tools.land_branch._ff_main", side_effect=wrapped), \
             patch("tools.land_branch.run_checks", return_value=("passed", ["t"], 0.1)):
            result = land(self.wt, cid)
        self.assertEqual((result.retest_mode, result.narrowing_off),
                         ("approved", "main changed the test selection code"))

    def test_branch_changing_selection_or_guard_code_is_never_narrowed(self):
        for rel in ("tools/impact_selection.py", "tools/land_branch.py"):
            with self.subTest(rel):
                self.tearDown()
                self.setUp()
                self._branch_edits_a(extra_tests=[("a", "b")])
                self._project(self.wt, {rel: "x = 1\n"}, "branch edits the machinery")
                with patch("tools.land_branch.run_checks", return_value=("passed", ["tests/"], 0.1)):
                    cid = check(self.wt).change_id
                self._nightly_passed()
                self._project(self.repo, {"agent/b.py": "y = 1\n"}, "main code")
                result, rerun = self._land(cid)
                self.assertIs(rerun.call_args.args[2], True)
                self.assertEqual(result.retest_mode, "full")

    def test_change_id_is_stable_across_clean_rebase(self):
        from tools.land_branch import change_id
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        before = change_id(self.wt)
        write_and_commit(self.repo, {"docs/n.md": "note\n"}, "unrelated docs on main")
        rebase_onto_main(self.wt)
        self.assertEqual(change_id(self.wt), before)

    def test_change_id_differs_for_whitespace_only_edit(self):
        from tools.land_branch import change_id
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        before = change_id(self.wt)
        write_and_commit(self.wt, {"core/a.py": "x =  2\n"}, "whitespace")
        self.assertNotEqual(change_id(self.wt), before)

    def test_check_reports_change_id_and_base(self):
        from tools.land_branch import change_id
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        result = self._approve()
        self.assertEqual(result.change_id, change_id(self.wt))
        self.assertEqual(result.base, self._head(self.repo, "main"))
        self.assertEqual(self._entries()[-1]["change_id"], result.change_id)

    def test_land_after_docs_only_main_commit_skips_retest_and_pushes(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        write_and_commit(self.repo, {"docs/n.md": "note\n"}, "docs on main")
        with patch("tools.land_branch.run_checks") as rerun:
            result = land(self.wt, cid, subdir="")
        rerun.assert_not_called()
        self.assertFalse(result.retested)
        self.assertEqual(self._head(self.repo, "main"), self._head(self.wt))
        self.assertEqual(git(self.origin, "rev-parse", "main").strip(), self._head(self.wt))

    def test_land_reruns_tests_when_main_gains_code_and_stops_on_failure(self):
        from tools.land_branch import LandingError, land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        write_and_commit(self.repo, {"core/b.py": "y = 1\n"}, "code on main")
        main_before = self._head(self.repo, "main")
        with patch("tools.land_branch.run_checks", return_value=("failed", ["tests/core"], 0.1)) as rerun:
            with self.assertRaisesRegex(LandingError, "tests failed"):
                land(self.wt, cid, subdir="")
        rerun.assert_called_once()
        self.assertEqual(self._head(self.repo, "main"), main_before)

    def test_outside_main_json_does_not_retest_project_check(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"ai-sandbox/academic-rag-model/agent/a.py": "x = 1\n"}, "branch edit")
        cid = self._approve_project().change_id
        write_and_commit(self.repo, {"ai-sandbox/research/.index/x.json": "{}\n"}, "index churn")
        with patch("tools.land_branch.run_checks") as rerun:
            result = land(self.wt, cid)
        rerun.assert_not_called()
        self.assertFalse(result.retested)

    def test_example_change_retests_project_check(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"ai-sandbox/academic-rag-model/agent/a.py": "x = 1\n"}, "branch edit")
        cid = self._approve_project().change_id
        write_and_commit(self.repo, {"examples/sample.txt": "sample\n"}, "update example")
        with patch("tools.land_branch.run_checks", return_value=("passed", [], 0.1)) as rerun:
            result = land(self.wt, cid)
        rerun.assert_called_once()
        self.assertTrue(result.retested)

    def test_root_gitignore_only_change_skips_full_suite_and_landing_retest(self):
        from tools.land_branch import land

        with patch("tools.land_branch.run_all") as full:
            status, targets, _ = run_checks(self.wt, set(), False, outside={".gitignore"})
        full.assert_not_called()
        self.assertEqual((status, targets), ("skipped", []))

        write_and_commit(self.wt, {"ai-sandbox/academic-rag-model/agent/a.py": "x = 1\n"}, "branch edit")
        cid = self._approve_project().change_id
        write_and_commit(self.repo, {".gitignore": "*.cache\n"}, "ignore change")
        with patch("tools.land_branch.run_checks") as rerun:
            result = land(self.wt, cid)
        rerun.assert_not_called()
        self.assertFalse(result.retested)

    def test_obsidian_change_does_not_retest_project_check(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"ai-sandbox/academic-rag-model/agent/a.py": "x = 1\n"}, "branch edit")
        cid = self._approve_project().change_id
        write_and_commit(self.repo, {"ai-sandbox/.obsidian/app.json": "{}\n"}, "vault config")
        with patch("tools.land_branch.run_checks", return_value=("passed", [], 0.1)) as rerun:
            result = land(self.wt, cid)
        rerun.assert_not_called()
        self.assertFalse(result.retested)

    @patch("tools.land_branch.OUTSIDE_TEST_TARGETS", {"sample/config.json": ("tests/core/test_sample.py",)})
    def test_mapped_outside_input_on_main_retests_project_check(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"ai-sandbox/academic-rag-model/agent/a.py": "x = 1\n"}, "branch edit")
        cid = self._approve_project().change_id
        write_and_commit(self.repo, {"sample/config.json": "{}\n"}, "confirm a folder")
        with patch("tools.land_branch.run_checks", return_value=("passed", [], 0.1)) as rerun:
            result = land(self.wt, cid)
        rerun.assert_called_once()
        self.assertTrue(result.retested)

    def test_project_main_python_change_retests_project_check(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"ai-sandbox/academic-rag-model/agent/a.py": "x = 1\n"}, "branch edit")
        cid = self._approve_project().change_id
        write_and_commit(self.repo, {"ai-sandbox/academic-rag-model/agent/b.py": "y = 1\n"}, "main code")
        with patch("tools.land_branch.run_checks", return_value=("passed", ["tests/agent"], 0.1)) as rerun:
            result = land(self.wt, cid)
        rerun.assert_called_once()
        self.assertEqual(rerun.call_args.kwargs["outside"], set())
        self.assertTrue(result.retested)

    def test_project_retest_preserves_branch_outside_paths(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {
            "ai-sandbox/academic-rag-model/agent/a.py": "x = 1\n",
            "ai-sandbox/research/branch.json": "{}\n",
        }, "mixed branch")
        cid = self._approve_project().change_id
        write_and_commit(self.repo, {"ai-sandbox/academic-rag-model/agent/b.py": "y = 1\n"}, "main code")
        with patch("tools.land_branch.run_checks", return_value=("passed", ["tests/agent"], 0.1)) as rerun:
            land(self.wt, cid)
        self.assertEqual(rerun.call_args.kwargs["outside"], {"ai-sandbox/research/branch.json"})

    def test_retest_uses_approved_reason(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"ai-sandbox/academic-rag-model/agent/a.py": "x = 1\n"}, "branch edit")
        with patch("tools.land_branch.selection_reason", return_value="targeted"):
            cid = self._approve_project().change_id
        write_and_commit(self.repo, {"ai-sandbox/academic-rag-model/agent/b.py": "y = 1\n"}, "main code")
        with patch("tools.land_branch.selection_reason", return_value="core_change"), \
             patch("tools.land_branch.affected_tests", return_value=set()), \
             patch("tools.land_branch.run_checks", return_value=("passed", [], 0.1)) as rerun:
            land(self.wt, cid)
        self.assertEqual(rerun.call_args.kwargs["reason"], "targeted")
        self.assertEqual(rerun.call_args.kwargs["selected_targets"], ["tests/agent"])

    def test_land_stops_when_main_touched_a_branch_file_without_conflict(self):
        from tools.land_branch import LandingError, land
        lines = "".join(f"line {i}\n" for i in range(20))
        write_and_commit(self.repo, {"docs/guide.md": lines}, "seed guide")
        rebase_onto_main(self.wt)
        write_and_commit(self.wt, {"docs/guide.md": "edited\n" + lines[len("line 0\n"):]}, "branch edits top")
        cid = self._approve(checks="skipped").change_id
        write_and_commit(self.repo, {"docs/guide.md": lines.replace("line 19\n", "main edit\n")}, "main edits bottom")
        with self.assertRaisesRegex(LandingError, "docs/guide.md"):
            land(self.wt, cid, subdir="")

    def test_land_stops_when_change_id_differs(self):
        from tools.land_branch import LandingError, land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        write_and_commit(self.wt, {"core/c.py": "z = 3\n"}, "more work after approval")
        with self.assertRaisesRegex(LandingError, "change"):
            land(self.wt, cid, subdir="")

    def test_check_reports_guard_failure_with_path(self):
        write_and_commit(self.wt, {"ai-sandbox/academic-hub/c/slide.svg": "<svg/>"}, "add hub svg")
        result = self._approve()
        self.assertEqual(result.guard, "failed")
        self.assertTrue(any("ai-sandbox/academic-hub/c/slide.svg" in v for v in result.guard_violations))

    def test_check_guard_passes_for_normal_branch(self):
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        self.assertEqual(self._approve().guard, "passed")

    def test_check_flags_changes_to_guard_policy_files(self):
        from tools.land_branch import GUARD_POLICY_PATHS
        path = GUARD_POLICY_PATHS[1]  # the allowlist
        write_and_commit(self.wt, {path: "ai-sandbox/x/*.json  # reason\n"}, "edit allowlist")
        result = self._approve()
        self.assertEqual(result.guard_policy_changed, [path])

    def test_check_does_not_flag_ordinary_branches(self):
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        self.assertEqual(self._approve().guard_policy_changed, [])

    def test_summary_prints_guard_policy_warning(self):
        import io
        from contextlib import redirect_stdout
        from tools.land_branch import GUARD_POLICY_PATHS, print_summary
        write_and_commit(self.wt, {GUARD_POLICY_PATHS[0]: "x = 1\n"}, "edit guard")
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_summary(self._approve())
        self.assertIn("GUARD POLICY CHANGED", buf.getvalue())
        self.assertIn(GUARD_POLICY_PATHS[0], buf.getvalue())

    def test_land_refuses_when_guard_fails(self):
        from tools.land_branch import LandingError, land
        write_and_commit(self.wt, {"ai-sandbox/academic-hub/c/slide.svg": "<svg/>"}, "add hub svg")
        cid = self._approve().change_id
        with self.assertRaisesRegex(LandingError, r"(?s)binary guard.*slide.svg"):
            land(self.wt, cid, subdir="")
        self.assertNotEqual(self._head(self.repo, "main"), self._head(self.wt))

    def _enable_main_privacy_guard(self):
        real = (Path(__file__).resolve().parents[2] / "tools/guard_privacy.py").read_text(encoding="utf-8")
        write_and_commit(self.repo, {".public-repo": "", f"{lb.PROJECT_SUBDIR}/tools/guard_privacy.py": real},
                         "enable privacy guard on main")
        git(self.wt, "rebase", "main")

    def test_check_reports_privacy_violations_from_mains_guard(self):
        self._enable_main_privacy_guard()
        weak = "def check_range(*args): return []\n"
        write_and_commit(self.wt, {f"{lb.PROJECT_SUBDIR}/tools/guard_privacy.py": weak,
                                   "public.txt": "AI" + "za" + "x" * 35}, "weaken guard")
        with patch.object(lb, "guard_privacy") as running_guard:
            running_guard.check_range.return_value = []
            result = self._approve()
        self.assertEqual(result.guard, "failed")
        self.assertTrue(any(v.startswith("S1 public.txt:1") for v in result.guard_violations))

    def test_check_scans_commit_and_annotated_tag_messages(self):
        self._enable_main_privacy_guard()
        key = "AI" + "za" + "x" * 35
        write_and_commit(self.wt, {"public.txt": "clean"}, "commit message " + key)
        git(self.wt, "tag", "-a", "fixture", "-m", "tag message " + key)
        result = self._approve()
        self.assertEqual(result.guard, "failed")
        self.assertTrue(any("commit message" in v for v in result.guard_violations))
        self.assertTrue(any("tag message" in v for v in result.guard_violations))
        self.assertFalse(any(key in v for v in result.guard_violations))

    def test_land_refuses_a_privacy_violation(self):
        self._enable_main_privacy_guard()
        write_and_commit(self.wt, {"public.txt": "AI" + "za" + "x" * 35}, "branch edit")
        result = self._approve()
        with self.assertRaisesRegex(LandingError, r"(?s)privacy guard.*public.txt"):
            lb.land(self.wt, result.change_id, subdir="")
        self.assertNotEqual(self._head(self.repo, "main"), self._head(self.wt))

    def _put_real_guard_on_main(self):
        """Give the toy main the real guard before the worktree is cut (as in production)."""
        from tools.land_branch import GUARD_MODULE_PATH
        real = (Path(__file__).resolve().parents[2] / "tools" / "guard_binaries.py").read_text(encoding="utf-8")
        write_and_commit(self.repo, {GUARD_MODULE_PATH: real}, "guard on main")

    def test_weakened_branch_guard_is_still_judged_by_main_in_check_and_land(self):
        import types
        from tools.land_branch import GUARD_MODULE_PATH, land
        # The running tool is the branch's copy; here it has been weakened to allow everything.
        weak = types.SimpleNamespace(check_range=lambda *a, **k: [])
        write_and_commit(self.wt, {GUARD_MODULE_PATH: "def check_range(*a, **k):\n    return []\n",
                                   "ai-sandbox/academic-hub/c/slide.svg": "<svg/>"}, "weaken guard, add svg")
        with patch("tools.land_branch.guard_binaries", weak):
            result = self._approve()
            self.assertEqual(result.guard, "failed")
            self.assertTrue(any("slide.svg" in v for v in result.guard_violations))
            with self.assertRaisesRegex(LandingError, r"(?s)binary guard.*slide.svg"):
                land(self.wt, result.change_id, subdir="")

    def test_land_refuses_policy_change_the_approved_check_did_not_flag(self):
        from tools.land_branch import GUARD_POLICY_PATHS, land
        write_and_commit(self.wt, {GUARD_POLICY_PATHS[1]: "ai-sandbox/x/*.json  # reason\n"}, "edit allowlist")
        result = self._approve()
        self.assertEqual(result.guard_policy_changed, [GUARD_POLICY_PATHS[1]])
        stale = {"checks": "passed", "base": result.base, "change_id": result.change_id}
        with patch("tools.land_branch.approved_check", return_value=stale):
            with self.assertRaisesRegex(LandingError, "edits the guard policy"):
                land(self.wt, result.change_id, subdir="")

    def test_land_accepts_policy_change_the_approved_check_flagged(self):
        from tools.land_branch import GUARD_POLICY_PATHS, land
        write_and_commit(self.wt, {GUARD_POLICY_PATHS[1]: "ai-sandbox/x/*.json  # reason\n"}, "edit allowlist")
        result = self._approve()
        land(self.wt, result.change_id, subdir="")
        self.assertEqual(self._head(self.repo, "main"), self._head(self.wt))

    def test_full_main_runs_origin_main_in_scratch_worktree_and_logs(self):
        from tools.land_branch import full_main
        seen = {}

        def fake_runner(root, only=None):
            seen["root"] = Path(root)
            seen["existed"] = Path(root).exists()
            return "failed", [ChunkResult("core", 0, 1.0, ""), ChunkResult("tools", 1, 2.0, "")], 3.0

        entry = full_main(self.wt, runner=fake_runner, subdir="")
        origin_sha = git(self.repo, "rev-parse", "origin/main").strip()
        self.assertEqual(entry["sha"], origin_sha)
        self.assertEqual(entry["result"], "failed")
        self.assertEqual(entry["failed_chunks"], ["tools"])
        self.assertTrue(seen["existed"])
        self.assertFalse(seen["root"].exists())  # scratch worktree removed afterwards
        self.assertNotIn(str(seen["root"]), git(self.repo, "worktree", "list"))
        logged = [e for e in self._entries() if e["event"] == "scheduled_full"]
        self.assertEqual(logged[-1]["sha"], origin_sha)
        self.assertEqual(logged[-1]["chunk_timings"][1]["returncode"], 1)

    def test_full_main_removes_scratch_worktree_when_runner_raises(self):
        from tools.land_branch import full_main
        roots = []

        def boom(root, only=None):
            roots.append(Path(root))
            raise RuntimeError("runner died")

        with self.assertRaises(RuntimeError):
            full_main(self.wt, runner=boom, subdir="")
        self.assertFalse(roots[0].exists())

    def test_unfinished_full_main_turns_narrowing_off(self):
        from tools.land_branch import append_log, full_main, narrowing_off_reason
        append_log(self.wt, {"event": "scheduled_full", "result": "passed",
                             "sha": self._head(self.repo, "main")})

        def killed(root):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            full_main(self.wt, runner=killed, subdir="")
        self.assertEqual(narrowing_off_reason(self._entries(), self.wt),
                         "the last full-main run did not finish")
        full_main(self.wt, runner=lambda root: ("passed", [], 1.0), subdir="")
        self.assertEqual(narrowing_off_reason(self._entries(), self.wt), "")

    def test_check_records_the_main_it_tested_when_main_moves_during_the_tests(self):
        from tools.land_branch import check
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        tested_main = self._head(self.repo, "main")

        def tests_while_main_moves(*args, **kwargs):
            write_and_commit(self.repo, {"core/b.py": "y = 1\n"}, "lands during the check")
            return "passed", ["t"], 0.1

        with patch("tools.land_branch.run_checks", side_effect=tests_while_main_moves):
            result = check(self.wt, subdir="")
        self.assertEqual(result.base, tested_main)

    def _flaky_runner(self, rerun_code):
        calls = []

        def runner(root, only=None):
            calls.append(only)
            if only is None:
                return "failed", [ChunkResult("core", 0, 1.0, ""), ChunkResult("tools", 1, 2.0, "")], 3.0
            return ("passed" if rerun_code == 0 else "failed"), [ChunkResult("tools", rerun_code, 2.0, "")], 2.0
        return runner, calls

    def test_full_main_reruns_failed_chunks_once_and_records_a_flake(self):
        from tools.land_branch import full_main
        runner, calls = self._flaky_runner(0)
        entry = full_main(self.wt, runner=runner, subdir="")
        self.assertEqual(calls, [None, ["tools"]])
        self.assertEqual((entry["result"], entry["failed_chunks"], entry["flaky_chunks"]),
                         ("passed", [], ["tools"]))
        self.assertEqual(entry["seconds"], 5.0)

    def test_full_main_stays_failed_when_the_rerun_fails(self):
        from tools.land_branch import full_main
        runner, calls = self._flaky_runner(1)
        entry = full_main(self.wt, runner=runner, subdir="")
        self.assertEqual(len(calls), 2)
        self.assertEqual((entry["result"], entry["failed_chunks"], entry["flaky_chunks"]),
                         ("failed", ["tools"], []))

    def test_full_main_warning_covers_missing_failed_stale_and_fresh(self):
        from datetime import datetime, timezone
        from tools.land_branch import full_main_warning
        now = datetime(2026, 11, 30, tzinfo=timezone.utc)
        started = {"event": "scheduled_full_started", "sha": "c" * 40}

        def run(day, result="passed", failed=()):
            return [{"event": "scheduled_full", "at": f"2026-11-{day:02d}T00:00:00+00:00",
                     "sha": "a" * 40, "result": result, "failed_chunks": list(failed)}]

        self.assertIn("no full run", full_main_warning([], now))
        self.assertIn("FAILED: tools", full_main_warning(run(29, "failed", ["tools"]), now))
        self.assertIn("72 hours old", full_main_warning(run(27), now))
        self.assertEqual(full_main_warning(run(28), now), "")
        self.assertIn("did not finish", full_main_warning(run(29) + [started], now))
        self.assertIn("did not finish", full_main_warning([started], now))
        self.assertEqual(full_main_warning([started] + run(29), now), "")

    def test_check_reports_and_prints_the_full_main_warning(self):
        import io
        from contextlib import redirect_stdout
        from tools.land_branch import append_log, print_summary
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        append_log(self.wt, {"event": "scheduled_full", "sha": "b" * 40, "result": "failed",
                             "failed_chunks": ["core"]})
        result = self._approve()
        self.assertIn("FAILED: core", result.full_main_warning)
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_summary(result)
        self.assertIn("WARNING:", buf.getvalue())

    def test_land_refuses_a_change_with_no_passing_check(self):
        from tools.land_branch import LandingError, land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        with self.assertRaisesRegex(LandingError, "no passing check"):
            land(self.wt, "0" * 64, subdir="")

    def test_untracked_main_checkout_file_does_not_block(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        (self.repo / "stray.svg").write_text("<svg/>", encoding="utf-8")
        land(self.wt, cid, subdir="")
        self.assertEqual(self._head(self.repo, "main"), self._head(self.wt))

    def test_dirty_tracked_branch_file_in_main_checkout_blocks(self):
        from tools.land_branch import LandingError, land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        (self.repo / "core" / "a.py").write_text("x = 99\n", encoding="utf-8")
        with self.assertRaisesRegex(LandingError, "core/a.py"):
            land(self.wt, cid, subdir="")

    def _move_main_then_ff(self, files_for_call):
        """Wrap _ff_main so main gains a commit before each of the first len(files_for_call) tries."""
        import tools.land_branch as lb
        real, calls = lb._ff_main, []
        def wrapped(main_path, branch):
            if len(calls) < len(files_for_call):
                write_and_commit(self.repo, files_for_call[len(calls)], f"move {len(calls)}")
            calls.append(1)
            return real(main_path, branch)
        return wrapped, calls

    def test_markdown_only_main_movement_is_retried_past_three_attempts(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        wrapped, calls = self._move_main_then_ff([{f"docs/n{i}.md": f"{i}\n"} for i in range(5)])
        with patch("tools.land_branch._ff_main", side_effect=wrapped), \
             patch("tools.land_branch.run_checks") as rerun:
            result = land(self.wt, cid, subdir="")
        rerun.assert_not_called()
        self.assertEqual(result.attempts, 6)
        self.assertEqual(self._head(self.repo, "main"), self._head(self.wt))

    def test_code_movement_gives_up_after_three_test_reruns(self):
        from tools.land_branch import LandingError, land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        wrapped, _ = self._move_main_then_ff([{f"core/m{i}.py": f"v = {i}\n"} for i in range(10)])
        with patch("tools.land_branch._ff_main", side_effect=wrapped), \
             patch("tools.land_branch.run_checks", return_value=("passed", ["tests/core"], 0.1)) as rerun:
            # the first try sees no code delta (main has not moved yet), so no
            # re-test; each later try follows a .py commit and re-tests.
            with self.assertRaisesRegex(LandingError, "main kept moving"):
                land(self.wt, cid, subdir="")
        self.assertEqual(rerun.call_count, 3)

    def test_land_logs_land_and_outcome(self):
        from tools.land_branch import land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        result = land(self.wt, cid, subdir="")
        events = {e["event"]: e for e in self._entries()}
        self.assertEqual(events["land"]["result"], "landed")
        self.assertEqual(events["land"]["change_id"], cid)
        self.assertEqual(events["outcome"], {**events["outcome"], "outcome": "landed", "sha": result.sha})

    def test_cli_land_prints_landed_or_stop(self):
        import contextlib
        import io
        from tools.land_branch import main
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        out, err = io.StringIO(), io.StringIO()
        with (contextlib.redirect_stdout(out), contextlib.redirect_stderr(err),
              patch.object(lb, "__file__", str(self.repo / lb.PROJECT_SUBDIR / "tools/land_branch.py"))):
            bad = main(["land", "--worktree", str(self.wt), "--change-id", "0" * 64, "--subdir", ""])
            good = main(["land", "--worktree", str(self.wt), "--change-id", cid, "--subdir", ""])
        self.assertEqual((bad, good), (1, 0))
        self.assertIn("STOP:", err.getvalue())
        self.assertIn(f"LANDED {self._head(self.wt)}", out.getvalue())

    def test_stopped_land_is_logged_with_reason(self):
        from tools.land_branch import LandingError, land
        write_and_commit(self.wt, {"core/a.py": "x = 2\n"}, "branch edit")
        cid = self._approve().change_id
        write_and_commit(self.wt, {"core/c.py": "z = 3\n"}, "more work")
        with self.assertRaises(LandingError):
            land(self.wt, cid, subdir="")
        last = self._entries()[-1]
        self.assertEqual(last["event"], "land")
        self.assertIn("change", last["result"])


if __name__ == "__main__":
    unittest.main()
