"""Exercise the Git hooks against local repositories."""
import shutil
import subprocess
from pathlib import Path

import pytest

from git_fixture import git, make_repo, write_and_commit

HOOKS = Path(__file__).resolve().parents[4] / ".githooks"


def _commit(tmp_path, guard_source, privacy_code=0):
    repo = make_repo(tmp_path / "repo")
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    shutil.copy(HOOKS / "pre-commit", hooks / "pre-commit")
    (hooks / "pre-commit").chmod(0o755)
    git(repo, "config", "core.hooksPath", hooks.as_posix())
    if guard_source is not None:
        tools = repo / "ai-sandbox" / "academic-rag-model" / "tools"
        tools.mkdir(parents=True)
        (tools / "__init__.py").write_text("", encoding="utf-8")
        (tools / "guard_binaries.py").write_text(guard_source, encoding="utf-8")
        (tools / "guard_privacy.py").write_text(f"raise SystemExit({privacy_code})", encoding="utf-8")
    (repo / "new.txt").write_text("x\n", encoding="utf-8")
    git(repo, "add", "new.txt")
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com",
                           "commit", "-m", "x"], capture_output=True, text=True)


def test_commit_is_refused_when_the_guard_folder_is_missing(tmp_path):
    done = _commit(tmp_path, None)
    assert done.returncode != 0
    assert "guard folder missing" in done.stderr and "Commit refused" in done.stderr
    assert "--no-verify only if this checkout intentionally lacks the project folder" in done.stderr


def test_commit_follows_the_guard_result(tmp_path):
    (tmp_path / "ok").mkdir()
    (tmp_path / "no").mkdir()
    assert _commit(tmp_path / "ok", "raise SystemExit(0)\n").returncode == 0
    assert _commit(tmp_path / "no", "raise SystemExit(1)\n").returncode != 0


@pytest.mark.parametrize(("binary_code", "privacy_code"), [(1, 0), (0, 1)])
def test_commit_is_refused_by_either_guard(tmp_path, binary_code, privacy_code):
    assert _commit(tmp_path, f"raise SystemExit({binary_code})", privacy_code).returncode != 0


@pytest.mark.parametrize("guard_code", [None, 0, 1])
def test_push_follows_the_guard_result(tmp_path, guard_code):
    repo = make_repo(tmp_path / "repo")
    origin = tmp_path / "origin"
    git(tmp_path, "init", "-q", "--bare", str(origin))
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    shutil.copy(HOOKS / "pre-push", hooks / "pre-push")
    (hooks / "pre-push").chmod(0o755)
    git(repo, "config", "core.hooksPath", hooks.as_posix())
    if guard_code is not None:
        tools = repo / "ai-sandbox" / "academic-rag-model" / "tools"
        tools.mkdir(parents=True)
        (tools / "guard_privacy.py").write_text(
            'import sys\n'
            'assert sys.argv[1:] == ["--pre-push"]\n'
            'assert sys.stdin.readline().startswith("refs/heads/main ")\n'
            f'raise SystemExit({guard_code})\n',
            encoding="utf-8",
        )
    done = subprocess.run(["git", "push", str(origin), "main"], cwd=repo, capture_output=True, text=True)
    assert (done.returncode == 0) == (guard_code == 0)
    if guard_code is None:
        assert "guard folder missing" in done.stderr and "Push refused" in done.stderr


@pytest.mark.parametrize(("path", "value", "rule"), [
    ("ai-sandbox/research/private.txt", "sample text", "M1"),
    ("public.txt", "AI" + "za" + "x" * 35, "S1"),
])
def test_real_hooks_refuse_violations_from_linked_worktree(tmp_path, path, value, rule):
    repo = make_repo(tmp_path / "repo")
    project_tools = Path(__file__).resolve().parents[2] / "tools"
    write_and_commit(repo, {
        ".public-repo": "",
        ".gitignore": "/ai-sandbox/research/\n",
        **{f"ai-sandbox/academic-rag-model/tools/{name}": (project_tools / name).read_text(encoding="utf-8")
           for name in ("guard_binaries.py", "guard_binaries_allow.txt", "guard_privacy.py")},
    }, "install guards")
    wt = tmp_path / "linked"
    git(repo, "worktree", "add", "-qb", "feature", str(wt))
    hooks = wt / ".githooks"
    hooks.mkdir()
    for name in ("pre-commit", "pre-push"):
        shutil.copy(HOOKS / name, hooks / name)
        (hooks / name).chmod(0o755)
    git(repo, "config", "core.hooksPath", ".githooks")
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", str(origin))

    write_and_commit(wt, {"safe.txt": "safe"}, "clean fixture")
    git(wt, "push", "-q", str(origin), "feature")

    target = wt / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(value, encoding="utf-8")
    git(wt, "add", "-f", path)
    with pytest.raises(subprocess.CalledProcessError) as commit:
        git(wt, "commit", "-qm", "commit refused")
    assert f"{rule} {path}" in commit.value.stderr

    git(wt, "commit", "--no-verify", "-qm", "fixture for push refusal")
    with pytest.raises(subprocess.CalledProcessError) as push:
        git(wt, "push", "-q", str(origin), "feature")
    assert f"{rule} {path}" in push.value.stderr
    if rule == "S1":
        assert value not in commit.value.stderr
        assert value not in push.value.stderr
