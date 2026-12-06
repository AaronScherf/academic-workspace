from pathlib import Path

import pytest

from git_fixture import git, make_repo, write_and_commit
from tools import guard_privacy as guard


KEY = "AI" + "za" + "x" * 35
EMAIL = "robot" + "@" + "sample.tld"
USER_PATH = "C:" + chr(92) + "Users" + chr(92) + "invented"
LINK = "https://" + "claude.ai/" + "artifact/fake"
TERM = "Fictional" + " Server"


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path / "repo")


def activate(repo):
    write_and_commit(repo, {".public-repo": ""}, "enable guard")


def push(repo, old=None, new="HEAD"):
    new_oid = git(repo, "rev-parse", new).strip() if new else "0" * 40
    old_oid = git(repo, "rev-parse", old).strip() if old else "0" * 40
    return guard.check_push(repo, [f"refs/heads/test {new_oid} refs/heads/test {old_oid}"])


def test_inactive_without_marker(repo):
    (repo / "file").write_text(KEY)
    git(repo, "add", "file")
    assert not guard.is_active(repo)
    assert not guard.check_staged(repo)


def test_branch_that_deletes_the_marker_is_still_judged(repo):
    activate(repo)
    git(repo, "rm", ".public-repo")
    (repo / "file").write_text(KEY)
    git(repo, "add", "file")
    assert [v.rule for v in guard.check_staged(repo)] == ["S1"]
    git(repo, "commit", "-qm", "remove marker")
    assert [v.rule for v in guard.check_range(repo, "HEAD^")] == ["S1"]


@pytest.mark.parametrize("mount", [
    "ai-sandbox/academic-rag-model/docs", "ai-sandbox/academic-hub",
    "ai-sandbox/research", "ai-sandbox/academic-network", "ai-sandbox/personal-website", "ai-sandbox/trading",
])
def test_forced_add_under_each_private_mount_is_refused(repo, mount):
    (repo / ".public-repo").touch()
    (repo / ".gitignore").write_text(f"/{mount}/\n")
    path = repo / mount / "test"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\x00")
    git(repo, "add", ".public-repo")
    git(repo, "add", "-f", mount)
    assert [v.rule for v in guard.check_staged(repo)] == ["M1"]


def test_files_mode_checks_normalized_mount_path(repo):
    mount = "ai-sandbox/research"
    (repo / mount).mkdir(parents=True)
    assert [v.rule for v in guard.check_files(repo, ["core/../" + mount + "/x"])] == ["M1"]


def test_rename_into_a_mount_is_refused(repo):
    activate(repo)
    mount = "ai-sandbox/research"
    (repo / mount).mkdir(parents=True)
    git(repo, "mv", "core/a.py", f"{mount}/a.py")
    assert [v.rule for v in guard.check_staged(repo)] == ["M1"]


@pytest.mark.parametrize(("rule", "refused", "allowed"), [
    ("S1", KEY, "AI" + "za" + "x" * 34),
    ("S1", KEY[:-1] + "-", KEY + "x"),
    ("S1", "gh" + "p_" + "x" * 36, "gh" + "p_"),
    ("S1", "github_" + "pat_" + "x" * 50, "github_" + "pat_"),
    ("S1", "AK" + "IA" + "X" * 16, "AK" + "IA" + "X" * 15),
    ("S1", "-----BEGIN " + "PRIVATE KEY-----", "public key"),
    ("S1", "GEMINI_API_KEY" + "=inventedToken", "GEMINI_API_KEY" + "=your_key"),
    ("S1", "PAID_GEMINI_KEY" + '="inventedToken value"', "PAID_GEMINI_KEY" + '=""'),
    ("S1", "CORE_API_KEY" + "=inventedToken", "CORE_API_KEY" + "=<key>"),
    ("S1", '"ZOTERO_API_KEY"' + ': "inventedToken"', "ZOTERO_API_KEY" + "="),
    ("S1", "EZPROXY_SESSION_COOKIE" + "=inventedToken", "EZPROXY_SESSION_COOKIE" + "=your_cookie"),
    ("S2", EMAIL, "robot" + "@" + "example.test"),
    ("S2", EMAIL, "123+robot" + "@" + "users.noreply.github.com"),
    ("S2", EMAIL, "noreply" + "@" + "anthropic.com"),
    ("S2", EMAIL, "git" + "@" + "github.com"),
    ("S2", EMAIL, "123-compute" + "@" + "developer.gserviceaccount.com"),
    ("S3", USER_PATH, "C:" + chr(92) + "Users" + chr(92) + "Public"),
    ("S3", "/c/" + "Users/" + "invented", "/c/" + "Users/" + "$VAR"),
    ("S3", "/home/" + "invented/", "/home/" + "<name>/"),
    ("S4", TERM.upper(), "other host"),
    ("S5", LINK, "https://" + "claude.ai/" + "chat/fake"),
    ("S5", "https://" + "claude.ai/" + "code/fake", "https://example.org/code/fake"),
])
def test_text_rules(rule, refused, allowed):
    assert [v.rule for v in guard.check_text("a", "\n" + refused, [TERM])] == [rule]
    assert guard.check_text("a", "\n" + refused, [TERM])[0].line == 2
    assert not guard.check_text("a", allowed, [TERM])


def test_guard_source_passes_its_own_patterns():
    source = Path(guard.__file__)
    assert not guard.check_text(source.name, source.read_text(encoding="utf-8"), [])


def test_violation_text_never_includes_the_match():
    violation, = guard.check_text(KEY + ".txt", KEY, [])
    assert KEY not in str(violation)
    assert KEY not in repr(violation)


def test_root_commit_is_scanned(repo):
    git(repo, "checkout", "--orphan", "public")
    write_and_commit(repo, {".public-repo": "", "file": KEY}, "root")
    assert [v.rule for v in push(repo)] == ["S1"]


def test_new_branch_push_scans_all_unpublished_commits(repo):
    activate(repo)
    write_and_commit(repo, {"file": KEY}, "add secret")
    write_and_commit(repo, {"other": "clean"}, "later commit")
    assert [v.rule for v in push(repo)] == ["S1"]


def test_branch_deletion_is_ignored(repo):
    activate(repo)
    write_and_commit(repo, {"file": KEY}, "add secret")
    assert not push(repo, "HEAD", new=None)


def test_secret_added_then_removed_in_later_commit_is_refused(repo):
    activate(repo)
    write_and_commit(repo, {"file": KEY}, "add secret")
    git(repo, "rm", "file")
    git(repo, "commit", "-qm", "remove secret")
    assert [v.rule for v in guard.check_range(repo, "HEAD~2")] == ["S1"]


def test_configured_terms_file_missing_refuses(repo, monkeypatch, capsys):
    activate(repo)
    git(repo, "config", "privacy.termsFile", "missing-private-name")
    monkeypatch.chdir(repo)
    assert guard.main(["--staged"]) == 1
    error = capsys.readouterr().err
    assert "privacy.termsFile" in error
    assert "missing-private-name" not in error


def test_configured_terms_file_and_files_mode_without_marker(repo, monkeypatch, capsys):
    (repo / "terms").write_text(TERM)
    (repo / "file").write_text(TERM.lower())
    (repo / "paths").write_text("file\n")
    git(repo, "config", "privacy.termsFile", "terms")
    monkeypatch.chdir(repo)
    assert guard.main(["--files-from", "paths"]) == 1
    error = capsys.readouterr().err
    assert "S4 file:1" in error
    assert TERM.lower() not in error.lower()


def test_noreply_rule_only_when_configured(repo):
    activate(repo)
    write_and_commit(repo, {"file": "clean"}, "public edit")
    assert not guard.check_range(repo, "HEAD^")
    git(repo, "config", "privacy.requireNoreply", "true")
    assert [v.rule for v in guard.check_range(repo, "HEAD^")] == ["S6"]
    email = "robot" + "@" + "users.noreply.github.com"
    git(repo, "-c", f"user.email={email}", "commit", "--amend", "--reset-author", "--no-edit")
    assert not guard.check_range(repo, "HEAD^")


@pytest.mark.parametrize("prefix", [
    "C:" + "/Users/", "Z:" + "/Users/", "D:" + chr(92) + "Users" + chr(92),
    "E:" + chr(92) * 2 + "Users" + chr(92) * 2,
    "/mnt/c" + "/Users/", "/mnt/z" + "/Users/", "/" + "Users/",
])
def test_user_path_variants(prefix):
    assert [v.rule for v in guard.check_text("file", prefix + "invented", [])] == ["S3"]
    for user in ("you", "user", "username", "example", "test", "Public", "<name>", "$VAR"):
        assert not guard.check_text("file", prefix + user, [])


def test_user_path_with_punctuation_is_refused():
    assert [v.rule for v in guard.check_text("file", "/home/" + "sample+name/", [])] == ["S3"]
    assert [v.rule for v in guard.check_text("file", "/" + "Users/" + "!sample/", [])] == ["S3"]
    assert not guard.check_text("file", '"' + "/" + "Users/Public" + '"', [])


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be"])
def test_staged_and_committed_utf16_text_is_scanned(repo, encoding):
    activate(repo)
    (repo / "utf16.txt").write_bytes(("\ufeff" + KEY).encode(encoding))
    git(repo, "add", "utf16.txt")
    assert [v.rule for v in guard.check_staged(repo)] == ["S1"]
    git(repo, "commit", "-qm", "UTF-16 text")
    assert [v.rule for v in guard.check_range(repo, "HEAD^")] == ["S1"]


@pytest.mark.parametrize("value", ["name" + "@v0.4.0", "pkg" + "@1.2.3", "pkg" + "@example.com.42"])
def test_numeric_versions_are_not_emails(value):
    assert not guard.check_text("file", value, [])


@pytest.mark.parametrize("value", [
    "abcdefg", "$VARIABLE", '"$VARIABLE"', "${VARIABLE}", '"${VARIABLE}"',
    "os.environ.get('GEMINI_API_KEY')", 'os.environ["GEMINI_API_KEY"]',
    'get_secret("GEMINI_API_KEY")', 'os.getenv ("GEMINI_API_KEY")',
    "read_secret()",
])
def test_assignments_allow_short_values_and_expressions(value):
    assert not guard.check_text("file", "GEMINI_API_KEY = " + value, [])


def test_assignments_allow_documented_grep_pattern():
    source = Path(guard.__file__).parents[1] / "CLAUDE.md"
    sample = next(line for line in source.read_text(encoding="utf-8").splitlines() if "grep -c " in line)
    assert not guard.check_text("CLAUDE.md", sample, [])


@pytest.mark.parametrize("assignment", [
    'env["GEMINI_API_KEY"] = ' + '"Xy93abcde"',
    "GEMINI_API_KEY=" + "Xy93abcde",
    "GEMINI_API_KEY=" + "Xy93abcde" + " python -m example",
    "CORE_API_KEY=" + "'Xy93abcde'",
    'dict(GEMINI_API_KEY=' + '"SyntheticToken42")',
    'dict(GEMINI_API_KEY=' + '"SyntheticToken42", other=True)',
    "GEMINI_API_KEY=" + "SyntheticToken42" + " && python x.py",
    "GEMINI_API_KEY=" + "SyntheticToken42" + " | python x.py",
    "GEMINI_API_KEY=" + "SyntheticToken42" + ", other=True",
])
def test_literal_credentials_are_refused(assignment):
    assert [v.rule for v in guard.check_text("file", assignment, [])] == ["S1"]


def test_commit_and_tag_messages_are_scanned(repo):
    activate(repo)
    write_and_commit(repo, {"file": "clean"}, "subject\n\n" + KEY + "\n" + USER_PATH)
    git(repo, "tag", "-a", "fixture", "-m", EMAIL + "\n" + LINK)
    assert {v.rule for v in guard.check_range(repo, "HEAD^")} == {"S1", "S2", "S3", "S5"}
    assert {v.rule for v in push(repo, "HEAD^")} == {"S1", "S3"}
    assert {v.rule for v in push(repo, "HEAD", new="fixture")} == {"S2", "S5"}
    assert {v.rule for v in guard.check_range(repo, "HEAD", "fixture")} == {"S2", "S5"}


def test_allowed_coauthor_email_in_commit_and_tag_messages(repo):
    activate(repo)
    trailer = "Co-Authored-By: Assistant <noreply" + "@anthropic.com>"
    write_and_commit(repo, {"file": "clean"}, "subject\n\n" + trailer)
    git(repo, "tag", "-a", "fixture", "-m", trailer)
    assert not guard.check_range(repo, "HEAD^")
    assert not push(repo, new="fixture")
