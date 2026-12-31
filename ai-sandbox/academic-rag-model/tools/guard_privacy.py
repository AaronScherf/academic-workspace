"""Scan public Git changes and release file lists for private data."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path


MARKER = ".public-repo"
PRIVATE_MOUNTS = (
    "ai-sandbox/academic-rag-model/docs",
    "ai-sandbox/academic-hub",
    "ai-sandbox/research",
    "ai-sandbox/academic-network",
    "ai-sandbox/personal-website",
    "ai-sandbox/trading",
    "ai-sandbox/virtual-reality",
)
FIXES = {
    "M1": "Remove the private mount path.",
    "S1": "Remove the credential and use a placeholder.",
    "S2": "Replace the address with an example address.",
    "S3": "Replace the local user path with a placeholder.",
    "S4": "Remove the configured private term.",
    "S5": "Remove the private sharing link.",
    "S6": "Use a GitHub no-reply address for the author and committer.",
}
SECRET = re.compile(
    r"(?<![A-Za-z0-9_-])AIza[A-Za-z0-9_-]{35}(?![A-Za-z0-9_-])|\bAKIA[A-Z0-9]{16}\b"
    r"|\b(?:ghp_|github_pat_)[A-Za-z0-9_]+"
    r"|-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
)
ASSIGNMENT = re.compile(
    r"""\b(?:GEMINI_API_KEY|PAID_GEMINI_KEY|CORE_API_KEY|ZOTERO_API_KEY)"""
    r"""(?:['"][ \t]*\]|['"])?[ \t]*(?::|=(?!=))[ \t]*"""
    # Consume the whole unquoted token before checking for a call or subscript.
    r"""(?:"([^"]*)"|'([^']*)'|(<[^>]*>|[A-Za-z0-9_+./=~%!@-]++(?![ \t]*[\[(])))"""
)
EMAIL = re.compile(r"[\w.!#$%&'*+/=?^_~+-]+@(?:[a-z0-9-]+\.)+[a-z0-9-]+", re.I)
EXAMPLE_DOMAINS = {
    "example.com", "example.org", "example.net", "example.test", "example.invalid",
    "users.noreply.github.com",
}
ALLOWED_EMAILS = {"noreply" + "@anthropic.com", "git" + "@github.com"}
USER_SEGMENT = r"""([^\s\\/<>$'"\x60]+)"""
USER_PATH = re.compile(
    r"(?:\b[A-Z]:[\\/]+Users[\\/]+|(?<![\w/])/(?:mnt/[A-Z]/|[A-Z]/)?Users" r"/)"
    + USER_SEGMENT
    + r"|/home" r"/" + USER_SEGMENT + r"/",
    re.I,
)
EXAMPLE_NAMES = {"you", "user", "username", "example", "test", "public"}
PRIVATE_LINK = re.compile(r"(?<![\w.-])claude\.ai/(?:artifact|code)/", re.I)
OID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


class PrivacyError(RuntimeError):
    """The scan could not complete safely."""


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    fix: str

    def __str__(self) -> str:
        location = f"{self.path}:{self.line}" if self.line else self.path
        return f"{self.rule} {location}: {self.fix}"


def _git_result(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True)


def _git(cwd: Path, *args: str) -> bytes:
    result = _git_result(cwd, *args)
    if result.returncode:
        # Git diagnostics can contain the path or config value being checked.
        raise PrivacyError(f"Git {args[0]} failed during the privacy scan.")
    return result.stdout


def _has_marker(cwd: Path, ref: str) -> bool:
    return _git_result(cwd, "cat-file", "-e", ref + ":" + MARKER).returncode == 0


def is_active(cwd: Path, base: str | None = None) -> bool:
    return (
        _has_marker(cwd, "") or _has_marker(cwd, "HEAD")
        or (base is not None and _has_marker(cwd, base))
    )


def _config(cwd: Path, key: str, *options: str) -> str | None:
    result = _git_result(cwd, "config", *options, "--get", key)
    if result.returncode == 1:
        return None
    if result.returncode:
        raise PrivacyError(f"Cannot read {key}.")
    return result.stdout.decode("utf-8", errors="replace").rstrip("\r\n")


def _terms(cwd: Path) -> list[str]:
    configured = _config(cwd, "privacy.termsFile", "--path")
    if configured is None:
        return []
    try:
        if not configured:
            raise ValueError
        lines = (cwd / configured).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, ValueError):
        raise PrivacyError("Cannot read the file configured by privacy.termsFile.") from None
    return [line.strip().casefold() for line in lines if line.strip()]


def _disallowed_email(address: str) -> bool:
    local, domain = address.casefold().rsplit("@", 1)
    return (
        domain.rsplit(".", 1)[-1].isalpha()
        and domain not in EXAMPLE_DOMAINS and address.casefold() not in ALLOWED_EMAILS
        and not (domain == "developer.gserviceaccount.com" and local.endswith("-compute"))
    )


def _rules(line: str, terms: Sequence[str]) -> list[str]:
    rules = []
    assignments = (
        next((part.strip().casefold() for part in m.groups() if part is not None), "")
        for m in ASSIGNMENT.finditer(line)
    )
    if SECRET.search(line) or any(
        len(value) >= 8
        and not value.startswith(("your", "$"))
        and not (value.startswith("<") and value.endswith(">"))
        for value in assignments
    ):
        rules.append("S1")
    if any(_disallowed_email(m[0]) for m in EMAIL.finditer(line)):
        rules.append("S2")
    if any(next(part for part in m.groups() if part is not None).casefold() not in EXAMPLE_NAMES
           for m in USER_PATH.finditer(line)):
        rules.append("S3")
    if any(term and term.casefold() in line.casefold() for term in terms):
        rules.append("S4")
    if PRIVATE_LINK.search(line):
        rules.append("S5")
    return rules


def _safe_path(path: str, terms: Sequence[str]) -> str:
    return "<redacted path>" if _rules(path, terms) else path


def check_text(path: str, text: str, terms: Sequence[str]) -> list[Violation]:
    safe_path = _safe_path(path, terms)
    return [
        Violation(rule, safe_path, line_number, FIXES[rule])
        for line_number, line in enumerate(text.splitlines(), 1)
        for rule in _rules(line, terms)
    ]


def _mount_violation(path: str, terms: Sequence[str]) -> Violation | None:
    folded = path.casefold()
    if any(folded == mount or folded.startswith(mount + "/") for mount in PRIVATE_MOUNTS):
        return Violation("M1", _safe_path(path, terms), 0, FIXES["M1"])
    return None


def _scan_blob(path: str, blob: bytes, terms: Sequence[str]) -> list[Violation]:
    if blob.startswith((b"\xff\xfe", b"\xfe\xff")):
        return check_text(path, blob.decode("utf-16", errors="replace"), terms)
    if b"\0" in blob:
        return []
    return check_text(path, blob.decode("utf-8", errors="replace"), terms)


def _changed_paths(data: bytes) -> Iterable[str]:
    tokens = iter(data.decode("utf-8", errors="surrogateescape").split("\0"))
    for status in tokens:
        if not status:
            break
        path = next(tokens)
        if status.startswith(("C", "R")):
            path = next(tokens)
        if not status.startswith("D"):
            yield path


def _scan_changes(cwd: Path, diff: bytes, ref: str, terms: Sequence[str]) -> list[Violation]:
    findings = []
    for path in _changed_paths(diff):
        mount = _mount_violation(path, terms)
        if mount:
            findings.append(mount)
            continue
        blob = _git_result(cwd, "cat-file", "blob", f"{ref}:{path}")
        if blob.returncode:
            # Gitlinks are trees in another repository and have no local blob.
            entry = (_git(cwd, "ls-tree", ref, "--", path) if ref
                     else _git(cwd, "ls-files", "--stage", "--", path))
            if entry.startswith(b"160000 "):
                continue
            raise PrivacyError("Cannot read a changed Git blob.")
        findings.extend(_scan_blob(path, blob.stdout, terms))
    return findings


def _root(cwd: Path) -> Path:
    return Path(_git(cwd, "rev-parse", "--show-toplevel").decode("utf-8").rstrip("\r\n"))


def check_staged(cwd: Path) -> list[Violation]:
    cwd = _root(cwd)
    if not is_active(cwd):
        return []
    terms = _terms(cwd)
    diff = _git(cwd, "diff", "--cached", "--no-ext-diff", "--name-status", "-z", "-M")
    return _scan_changes(cwd, diff, "", terms)


def _scan_tag_messages(cwd: Path, oid: str, commit: str, terms: Sequence[str]) -> list[Violation]:
    findings = []
    while oid != commit:
        tag = _git(cwd, "cat-file", "tag", oid)
        header, _, message = tag.partition(b"\n\n")
        findings.extend(_scan_blob(f"tag message {oid}", message, terms))
        oid = header.splitlines()[0].removeprefix(b"object ").decode("ascii")
    return findings


def _scan_range(
    cwd: Path, base: str | None, head: str, *, head_object: str, include_local_tags: bool = False,
) -> list[Violation]:
    selection = [head, "--not", base] if base is not None else [head]
    if not (is_active(cwd, base) or _has_marker(cwd, head)
            or _git(cwd, "rev-list", "-1", "--full-history", *selection, "--", MARKER)):
        return []
    terms = _terms(cwd)
    require_noreply = _config(cwd, "privacy.requireNoreply", "--bool") == "true"
    findings = []
    commits = _git(cwd, "rev-list", *selection, "--").decode("ascii").splitlines()
    for oid in commits:
        message = _git(cwd, "show", "-s", "--no-show-signature", "--no-notes",
                       "--encoding=UTF-8", "--format=%B", oid, "--")
        findings.extend(_scan_blob(f"commit message {oid}", message, terms))
        diff = _git(cwd, "diff-tree", "-r", "--root", "--no-commit-id", "--name-status",
                    "-z", "-m", "--first-parent", "-M", oid, "--")
        findings.extend(_scan_changes(cwd, diff, oid, terms))
        if require_noreply:
            emails = _git(cwd, "show", "-s", "--no-show-signature", "--no-notes",
                          "--format=%ae%n%ce", oid, "--").decode(
                "utf-8", errors="replace"
            ).splitlines()
            if len(emails) != 2 or any(
                email.casefold().rpartition("@")[2] != "users.noreply.github.com"
                or not email.rpartition("@")[0] for email in emails
            ):
                findings.append(Violation("S6", oid, 0, FIXES["S6"]))
    tags = {head_object: head} if head_object != head else {}
    if include_local_tags and commits:
        selected = set(commits)
        refs = _git(cwd, "for-each-ref", "--format=%(objecttype) %(objectname)", "refs/tags")
        for entry in refs.decode("ascii").splitlines():
            kind, oid = entry.split()
            if kind == "tag":
                peeled = _git_result(cwd, "rev-parse", "--verify", f"{oid}^{{commit}}")
                if peeled.returncode == 0 and (commit := peeled.stdout.decode("ascii").strip()) in selected:
                    tags[oid] = commit
    for oid, commit in tags.items():
        findings.extend(_scan_tag_messages(cwd, oid, commit, terms))
    return list(dict.fromkeys(findings))


def check_range(cwd: Path, base: str, head: str = "HEAD") -> list[Violation]:
    cwd = _root(cwd)
    # Resolve revisions before assembling the list to keep options out of Git's arguments.
    base_oid, head_oid = (
        _git(cwd, "rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}")
        .decode("ascii").strip()
        for ref in (base, head)
    )
    head_object = _git(cwd, "rev-parse", "--verify", "--end-of-options", head).decode("ascii").strip()
    return _scan_range(cwd, base_oid, head_oid, head_object=head_object, include_local_tags=True)


def check_push(cwd: Path, refs: Iterable[str]) -> list[Violation]:
    cwd = _root(cwd)
    findings = []
    for line in refs:
        fields = line.split()
        if len(fields) != 4 or not all(OID.fullmatch(fields[i]) for i in (1, 3)):
            raise PrivacyError("Invalid Git pre-push input.")
        _, local, _, remote = fields
        if not local.strip("0"):
            continue
        # A new ref, or a remote tip unavailable locally, has no trustworthy base.
        # Scan every ancestor in that case, including the root commit.
        result = _git_result(cwd, "rev-parse", "--verify", f"{remote}^{{commit}}")
        base = result.stdout.decode("ascii").strip() if result.returncode == 0 else None
        head = _git(cwd, "rev-parse", "--verify", f"{local}^{{commit}}").decode("ascii").strip()
        findings.extend(_scan_range(cwd, base, head, head_object=local))
    return list(dict.fromkeys(findings))


def check_files(cwd: Path, paths: Iterable[str]) -> list[Violation]:
    cwd = _root(cwd)
    terms = _terms(cwd)
    findings = []
    for path in paths:
        target = cwd / path
        root = cwd.resolve()
        resolved = target.resolve()
        if not resolved.is_relative_to(root):
            raise PrivacyError("A listed path is outside the repository.")
        rel = resolved.relative_to(root).as_posix()
        lexical = target.relative_to(cwd).as_posix() if target.is_relative_to(cwd) else rel
        mount = _mount_violation(lexical, terms) or _mount_violation(rel, terms)
        if mount:
            findings.append(mount)
        else:
            findings.extend(_scan_blob(rel, target.read_bytes(), terms))
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--staged", action="store_true")
    modes.add_argument("--range", metavar="BASE...HEAD")
    modes.add_argument("--pre-push", action="store_true")
    modes.add_argument("--files-from", type=Path)
    args = parser.parse_args(argv)
    cwd = Path.cwd()
    try:
        if args.staged:
            findings = check_staged(cwd)
        elif args.range is not None:
            base, sep, head = args.range.partition("...")
            if not (base and sep and head):
                raise PrivacyError("Expected BASE...HEAD for --range.")
            findings = check_range(cwd, base, head)
        elif args.pre_push:
            findings = check_push(cwd, sys.stdin)
        else:
            findings = check_files(cwd, args.files_from.read_text(encoding="utf-8-sig").splitlines())
    except PrivacyError as exc:
        print(f"Privacy guard: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError):
        print("Privacy guard: could not read scan inputs.", file=sys.stderr)
        return 1
    for finding in findings:
        print(finding, file=sys.stderr)
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
