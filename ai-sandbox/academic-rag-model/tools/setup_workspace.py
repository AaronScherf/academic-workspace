"""Install workspace examples and local Git settings for a fresh checkout."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def _git_config(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "config", *args],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )


def _read_config(repo_root: Path, *args: str) -> str | None:
    result = _git_config(repo_root, *args)
    if result.returncode == 1:
        return None
    result.check_returncode()
    return result.stdout.removesuffix("\n")


def _install_example(source: Path, destination: Path) -> bool:
    if os.path.lexists(destination):
        return False
    with TemporaryDirectory(dir=destination.parent, prefix=".setup-") as temporary:
        staged = Path(temporary) / destination.name
        if source.is_dir():
            shutil.copytree(source, staged)
        else:
            shutil.copy2(source, staged)
        if os.path.lexists(destination):
            return False
        try:
            staged.rename(destination)
        except OSError:
            if os.path.lexists(destination):
                return False
            raise
    return True


def setup(repo_root: Path) -> list[str]:
    """Populate missing local workspace files and return a line for each action."""
    # No --path-format=absolute: it needs Git 2.31, and older Git echoes the unknown
    # option back as an extra output line. Relative output is relative to repo_root.
    git_dirs = subprocess.run(
        ["git", "rev-parse", "--git-dir", "--git-common-dir"],
        cwd=repo_root,
        text=True,
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    git_dir, common_dir = ((repo_root / path).resolve() for path in git_dirs)
    if git_dir != common_dir:
        raise OSError(
            "Setup cannot run in a linked worktree because linked worktrees share Git config. "
            "Run setup from the primary checkout."
        )

    longpaths = _read_config(repo_root, "--local", "--type=bool", "--get", "core.longpaths")
    hooks_path = _read_config(repo_root, "--get", "core.hooksPath")

    report = []
    sandbox = repo_root / "ai-sandbox"
    examples = repo_root / "examples"
    for source, destination in (
        (examples / "academic-hub", sandbox / "academic-hub"),
        (examples / "research", sandbox / "research"),
        (sandbox / ".env.example", sandbox / ".env"),
    ):
        relative = destination.relative_to(repo_root).as_posix()
        if _install_example(source, destination):
            report.append(f"Created {relative}")
        else:
            report.append(f"Kept existing {relative}")

    if hooks_path is None:
        _git_config(repo_root, "--local", "core.hooksPath", ".githooks").check_returncode()
        report.append("Set core.hooksPath=.githooks")
    else:
        report.append(f"Kept existing core.hooksPath={hooks_path!r}")

    if longpaths != "true":
        _git_config(repo_root, "--local", "core.longpaths", "true").check_returncode()
        report.append("Set core.longpaths=true")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        for line in setup(Path(__file__).resolve().parents[3]):
            print(line)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"Setup failed: {error.stderr.strip() or error}\n")
    except OSError as error:
        parser.exit(1, f"Setup failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
