"""Pre-push citation gate for a notes repository that ``tools.land_branch`` never sees.

The research notes live in their own private repository (``ai-sandbox/research``)
inside the main checkout. Its ``pre-push`` hook runs this module with the
standard hook input on stdin. Markdown notes added or edited by the commits
being pushed go through the same ``review.gate`` that the landing tools use:
checker defects, open review items and failed registry lookups block the push.

Exit codes: 0 pass, 1 blocked, 2 could not check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

from reference_checker import review
from reference_checker.checker import DEFAULT_CACHE, RegistryClient
from tools.git_workflow import GitError, run_git

ZERO_SHA = "0" * 40


def parse_updates(lines: Iterable[str]) -> list[tuple[str, str]]:
    """(local_sha, remote_sha) for each pushed ref that is not a deletion."""
    updates = []
    for line in lines:
        fields = line.split()
        if len(fields) != 4:
            continue
        _local_ref, local_sha, _remote_ref, remote_sha = fields
        if local_sha.strip("0"):
            updates.append((local_sha, remote_sha))
    return updates


def _known(repo: Path, sha: str) -> bool:
    if not sha.strip("0"):
        return False
    try:
        run_git(["cat-file", "-e", f"{sha}^{{commit}}"], repo)
    except GitError:
        return False
    return True


GENERATED_WORKLIST_DIR = "journal-articles"


def is_generated_worklist(path: str) -> bool:
    """A Markdown file directly in journal-articles/ (needs_manual_downloads.md, the queues and candidate lists)
    is written by the discovery pipeline from registry data: a worklist of papers to fetch, not a note that
    cites literature in support of a claim, so the gate does not check it."""
    parts = path.replace("\\", "/").split("/")
    return len(parts) == 2 and parts[0] == GENERATED_WORKLIST_DIR


def pushed_notes(repo: Path, updates: list[tuple[str, str]]) -> list[str]:
    """Markdown added or edited by commits not yet on any remote, excluding pure renames."""
    found: set[str] = set()
    for local_sha, remote_sha in updates:
        notes: set[str] = set()
        excluded = [remote_sha] if _known(repo, remote_sha) else []
        commits = run_git(["rev-list", local_sha, "--not", "--remotes", *excluded], repo).split()
        for commit in commits:
            fields = run_git(["diff-tree", "--no-commit-id", "-r", "-M", "--root", "--name-status", "-z", commit],
                             repo).split("\0")
            i = 0
            while i < len(fields) and fields[i]:
                status = fields[i]
                i += 1
                if status.startswith(("R", "C")):
                    i += 1  # source path
                path = fields[i]
                i += 1
                if (status in {"A", "M"} or status.startswith("R") and status != "R100") and (
                        path.lower().endswith(".md")) and not is_generated_worklist(path):
                    notes.add(path)
        found |= {path for path in notes if _in_tree(repo, local_sha, path)}
    return sorted(found)


def _in_tree(repo: Path, sha: str, path: str) -> bool:
    try:
        run_git(["cat-file", "-e", f"{sha}:{path}"], repo)
    except GitError:
        return False
    return True


def differs_from_pushed(repo: Path, updates: list[tuple[str, str]], notes: list[str]) -> list[str]:
    """Notes whose working-tree text is not what is being pushed (the gate reads files on disk)."""
    stale = set()
    for local_sha, _remote_sha in updates:
        for path in notes:
            if not _in_tree(repo, local_sha, path):
                continue
            try:
                run_git(["diff", "--quiet", local_sha, "--", path], repo)
            except GitError:
                stale.add(path)
    return sorted(stale)


def describe(result: review.GateResult) -> list[str]:
    lines = []
    for note in result.notes:
        if not note.blocked:
            continue
        action = []
        if note.defects:
            action.append("fix the note")
        if note.open_items:
            action.append("ask Claude to sync the review page")
        if note.unresolved:
            action.append("retry failed registry lookups")
        lines.append(f"{note.note}: defects={note.defects}, open_items={note.open_items}, "
                     f"unresolved={note.unresolved}, URL-only={note.url_only}; " + ", ".join(action))
    return lines


def main(argv: list[str] | None = None, stdin: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m reference_checker.pre_push")
    parser.add_argument("--repo", type=Path, required=True, help="root of the notes repository being pushed")
    args = parser.parse_args(argv)
    repo = args.repo.resolve()
    try:
        updates = parse_updates(sys.stdin if stdin is None else stdin)
        notes = pushed_notes(repo, updates)
        if not notes:
            print("citation gate: no changed notes", file=sys.stderr)
            return 0
        stale = differs_from_pushed(repo, updates, notes)
        if stale:
            print("citation gate: commit or stash the working-tree edits first (the checker reads files on disk): "
                  + ", ".join(stale), file=sys.stderr)
            return 1
        client = RegistryClient(DEFAULT_CACHE, online=True)
        result = review.gate([repo / path for path in notes], client)
    except (GitError, OSError, ValueError) as exc:
        print(f"citation gate: could not check ({exc}); push blocked", file=sys.stderr)
        return 2
    problems = describe(result)
    if problems:
        print("citation gate: push blocked\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print(f"citation gate: {len(notes)} note(s) passed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
