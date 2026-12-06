"""List tracked paths selected for the public repository."""

import argparse
from fnmatch import fnmatchcase
from pathlib import Path
import subprocess

ALLOWLIST = Path(__file__).with_name("allowlist.txt")


def published(tracked: list[str], rules: str) -> list[str]:
    """Select paths matching an inclusion and no exclusion."""
    patterns = [
        line for raw in rules.splitlines()
        if (line := raw.strip()) and not line.startswith("#")
    ]
    included = [pattern for pattern in patterns if not pattern.startswith("!")]
    excluded = [pattern[1:] for pattern in patterns if pattern.startswith("!")]
    return sorted({
        path for path in tracked
        if any(fnmatchcase(path, pattern) for pattern in included)
        and not any(fnmatchcase(path, pattern) for pattern in excluded)
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Repository root")
    parser.add_argument("--left-out", action="store_true", help="List omitted paths")
    args = parser.parse_args(argv)
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--full-name"], cwd=args.repo,
        check=True, stdout=subprocess.PIPE,
    )
    tracked = result.stdout.decode("utf-8").split("\0")[:-1]
    paths = published(tracked, ALLOWLIST.read_text(encoding="utf-8"))
    if args.left_out:
        paths = sorted(set(tracked) - set(paths))
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
