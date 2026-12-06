"""One-off rename of existing files to the short names in core/env/short_names.py.

    python -m tools.migrate_short_names <folder> [--apply]

Covers textbook sidecars and long driver records, tracked (`git mv`) or not.
Lists the renames without `--apply`. Readers accept both names, so a checkout
that has not run this still works.
"""
from __future__ import annotations

import argparse
import os
import subprocess

from core.env.short_names import short_driver_path

SKIP_DIRS = {".git", ".worktrees", ".venv", "node_modules", "__pycache__"}


def planned(root: str) -> list[tuple[str, str]]:
    pairs = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        name = os.path.basename(folder)
        in_book = os.path.basename(os.path.dirname(folder)) == "processed_outputs"
        for file in files:
            src = os.path.join(folder, file)
            dst = src
            if file.endswith("_pages_driver.json"):
                dst = short_driver_path(src.replace("_pages_driver.json", "_pages_cache.json"))
            elif in_book and file in (f"{name}_metadata.json", f"{name}_image_descriptions.json"):
                dst = os.path.join(folder, file[len(name) + 1:])
            if dst != src:
                pairs.append((src, dst))
    return sorted(pairs)


def _rename(src: str, dst: str) -> None:
    folder = os.path.dirname(src)
    names = [os.path.basename(src), os.path.basename(dst)]
    tracked = subprocess.run(["git", "-C", folder, "ls-files", "--error-unmatch", "--", names[0]],
                             capture_output=True).returncode == 0
    if tracked:
        subprocess.run(["git", "-C", folder, "-c", "core.longpaths=true", "mv", "--", *names], check=True)
    else:
        os.rename(src, dst)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    pairs = planned(os.path.abspath(args.root))
    blocked = 0
    for src, dst in pairs:
        shown = f"{os.path.relpath(src, args.root)} -> {os.path.basename(dst)}"
        if os.path.exists(dst):
            blocked += 1
            print(f"SKIPPED, target exists: {shown}")
            continue
        print(shown)
        if args.apply:
            _rename(src, dst)
    print(f"{len(pairs) - blocked} {'renamed' if args.apply else 'to rename'}, {blocked} skipped")
    return 1 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
