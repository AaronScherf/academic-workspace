import subprocess
from pathlib import Path

import pytest

from reference_checker import pre_push, review

ZERO = pre_push.ZERO_SHA


def git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo,
                          check=True, capture_output=True, text=True).stdout.strip()


def commit(repo: Path, files: dict[str, str | None], message: str = "c") -> str:
    for name, text in files.items():
        path = repo / name
        if text is None:
            git(repo, "rm", "-q", name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        git(repo, "add", name)
    git(repo, "commit", "-q", "-m", message)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "research"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    return root


def test_parse_updates_skips_deletions_and_noise():
    lines = ["refs/heads/main abc refs/heads/main def\n", f"(delete) {ZERO} refs/heads/x 123\n", "\n"]
    assert pre_push.parse_updates(lines) == [("abc", "def")]


def test_pushed_notes_new_branch_lists_markdown_from_all_unpublished_commits(repo):
    commit(repo, {"a.md": "a", "data.csv": "x"})
    head = commit(repo, {"sub/b.md": "b"})
    assert pre_push.pushed_notes(repo, [(head, ZERO)]) == ["a.md", "sub/b.md"]


def test_pushed_notes_only_commits_after_remote_sha(repo):
    base = commit(repo, {"old.md": "old"})
    head = commit(repo, {"new.md": "new", "old.md": "edited"})
    assert pre_push.pushed_notes(repo, [(head, base)]) == ["new.md", "old.md"]


def test_pushed_notes_skips_pure_renames_and_later_deletions(repo):
    base = commit(repo, {"keep.md": "same text\n" * 20})
    git(repo, "mv", "keep.md", "moved.md")
    commit(repo, {})
    commit(repo, {"gone.md": "x"})
    head = commit(repo, {"gone.md": None})
    assert pre_push.pushed_notes(repo, [(head, base)]) == []


def test_main_blocks_when_working_tree_differs_from_pushed_commit(repo, monkeypatch, capsys):
    head = commit(repo, {"a.md": "a"})
    (repo / "a.md").write_text("edited", encoding="utf-8")
    monkeypatch.setattr(review, "gate", lambda *a, **k: pytest.fail("gate must not run"))
    assert pre_push.main(["--repo", str(repo)], [f"refs/heads/main {head} refs/heads/main {ZERO}"]) == 1
    assert "a.md" in capsys.readouterr().err


def test_main_passes_without_notes(repo, monkeypatch):
    head = commit(repo, {"data.csv": "x"})
    monkeypatch.setattr(review, "gate", lambda *a, **k: pytest.fail("gate must not run"))
    assert pre_push.main(["--repo", str(repo)], [f"refs/heads/main {head} refs/heads/main {ZERO}"]) == 0


@pytest.mark.parametrize("blocked, code", [(False, 0), (True, 1)])
def test_main_exit_code_follows_gate(repo, monkeypatch, capsys, blocked, code):
    head = commit(repo, {"a.md": "a"})
    seen = []

    def fake_gate(paths, client):
        seen.extend(paths)
        return review.GateResult([review.NoteGateResult("ai-sandbox/research/a.md", int(blocked), 0, 0, 0)])

    monkeypatch.setattr(review, "gate", fake_gate)
    monkeypatch.setattr(pre_push, "RegistryClient", lambda *a, **k: object())
    assert pre_push.main(["--repo", str(repo)], [f"refs/heads/main {head} refs/heads/main {ZERO}"]) == code
    assert seen == [repo.resolve() / "a.md"]
    assert ("defects=1" in capsys.readouterr().err) is blocked


def test_main_reports_notes_outside_repository_root(repo, monkeypatch):
    head = commit(repo, {"a.md": "a"})

    def outside(paths, client):
        raise ValueError("note is outside repository root")

    monkeypatch.setattr(review, "gate", outside)
    monkeypatch.setattr(pre_push, "RegistryClient", lambda *a, **k: object())
    assert pre_push.main(["--repo", str(repo)], [f"refs/heads/main {head} refs/heads/main {ZERO}"]) == 2


def test_pushed_notes_skips_generated_journal_worklists_but_not_other_markdown(repo):
    head = commit(repo, {"journal-articles/needs_manual_downloads.md": "x", "journal-articles/sub/note.md": "y",
                         "notes/n.md": "z"})
    assert pre_push.pushed_notes(repo, [(head, ZERO)]) == ["journal-articles/sub/note.md", "notes/n.md"]
