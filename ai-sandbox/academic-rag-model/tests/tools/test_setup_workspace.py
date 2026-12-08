"""Exercise workspace setup in temporary Git repositories."""

from pathlib import Path

import pytest

from git_fixture import git, make_repo
from tools import setup_workspace


@pytest.fixture
def example_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    repo = make_repo(tmp_path / "repo")
    for name in ("academic-hub", "research"):
        source = repo / "examples" / name
        source.mkdir(parents=True)
        (source / "sample.txt").write_text(f"Example {name}\n", encoding="utf-8")
    sandbox = repo / "ai-sandbox"
    sandbox.mkdir()
    (sandbox / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    return repo


def test_fresh_tree_gets_examples_env_and_config(example_repo):
    setup_workspace.setup(example_repo)

    sandbox = example_repo / "ai-sandbox"
    for name in ("academic-hub", "research"):
        assert (sandbox / name / "sample.txt").read_bytes() == (
            example_repo / "examples" / name / "sample.txt"
        ).read_bytes()
    assert (sandbox / ".env").read_bytes() == (sandbox / ".env.example").read_bytes()
    assert git(example_repo, "config", "--local", "--get", "core.hooksPath").strip() == ".githooks"
    assert git(example_repo, "config", "--local", "--get", "core.longpaths").strip() == "true"


def test_existing_folder_is_untouched_even_if_empty(example_repo):
    sandbox = example_repo / "ai-sandbox"
    hub = sandbox / "academic-hub"
    hub.mkdir()
    research = sandbox / "research"
    research.mkdir()
    (research / "saved.txt").write_bytes(b"Existing research")
    (sandbox / ".env").write_bytes(b"Existing configuration")

    setup_workspace.setup(example_repo)

    assert list(hub.iterdir()) == []
    assert [path.name for path in research.iterdir()] == ["saved.txt"]
    assert (research / "saved.txt").read_bytes() == b"Existing research"
    assert (sandbox / ".env").read_bytes() == b"Existing configuration"


def test_second_run_changes_nothing(example_repo, monkeypatch):
    setup_workspace.setup(example_repo)
    config = example_repo / ".git" / "config"
    before = (config.read_bytes(), config.stat().st_mtime_ns)

    def unexpected_copy(*args, **kwargs):
        pytest.fail("An existing destination was copied")

    with monkeypatch.context() as patch:
        patch.setattr(setup_workspace.shutil, "copytree", unexpected_copy)
        patch.setattr(setup_workspace.shutil, "copy2", unexpected_copy)
        setup_workspace.setup(example_repo)

    assert (config.read_bytes(), config.stat().st_mtime_ns) == before


def test_interrupted_copy_leaves_no_destination_and_rerun_completes(example_repo, monkeypatch):
    def interrupted_copy(source, destination):
        destination.mkdir()
        (destination / "partial.txt").write_bytes(b"partial")
        raise OSError("copy interrupted")

    sandbox = example_repo / "ai-sandbox"
    before = set(sandbox.iterdir())
    with monkeypatch.context() as patch:
        patch.setattr(setup_workspace.shutil, "copytree", interrupted_copy)
        with pytest.raises(OSError, match="copy interrupted"):
            setup_workspace.setup(example_repo)
    assert set(sandbox.iterdir()) == before

    setup_workspace.setup(example_repo)

    hub = sandbox / "academic-hub"
    assert (hub / "sample.txt").is_file()
    assert list(hub.iterdir()) == [hub / "sample.txt"]


@pytest.mark.parametrize("scope", ["--local", "--global"])
def test_other_hooks_path_is_kept_and_reported(example_repo, scope):
    git(example_repo, "config", scope, "core.hooksPath", "my-hooks")

    report = setup_workspace.setup(example_repo)

    assert git(example_repo, "config", "--get", "core.hooksPath").strip() == "my-hooks"
    assert any("core.hooksPath" in line and "my-hooks" in line for line in report)


def test_never_invokes_git_clone(example_repo, monkeypatch):
    run = setup_workspace.subprocess.run

    def local_git_only(args, **kwargs):
        assert Path(args[0]).name == "git"
        assert args[1] in {"config", "rev-parse"}
        return run(args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(setup_workspace.subprocess, "run", local_git_only)
        setup_workspace.setup(example_repo)

    assert not (example_repo / "ai-sandbox" / "public-repo").exists()


def test_avoids_options_older_git_lacks(example_repo, monkeypatch):
    # Git before 2.31 has no --path-format and echoes it back as output (found on a
    # clean machine with Git 2.26).
    run = setup_workspace.subprocess.run
    seen = []

    def record(args, **kwargs):
        seen.append(args)
        return run(args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(setup_workspace.subprocess, "run", record)
        setup_workspace.setup(example_repo)

    assert seen and not any(
        str(arg).startswith("--path-format") for args in seen for arg in args
    )


def test_linked_worktree_is_refused_before_writes(example_repo, tmp_path):
    worktree = tmp_path / "linked"
    git(example_repo, "worktree", "add", "--detach", str(worktree))
    sandbox = worktree / "ai-sandbox"
    sandbox.mkdir(exist_ok=True)
    (sandbox / ".env.example").write_text("GEMINI_API_KEY=\n", encoding="utf-8")
    for name in ("academic-hub", "research"):
        (worktree / "examples" / name).mkdir(parents=True)
    before = set(sandbox.iterdir())
    config = example_repo / ".git" / "config"
    original_config = config.read_bytes()

    with pytest.raises(OSError, match="linked worktree.*share.*Git config"):
        setup_workspace.setup(worktree)

    assert set(sandbox.iterdir()) == before
    assert config.read_bytes() == original_config
