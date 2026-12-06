# pipelines/transcribe_notes/framed_explainer/score_transcription.py
"""Score a candidate transcription against the owner's own, for the frame image
resolution test: python -m pipelines.transcribe_notes.framed_explainer.score_transcription
TRUTH.md CAND.md [CAND.md ...]"""
from __future__ import annotations

import re
import sys

_MARKUP = re.compile(r"[$*_`]")


def normalize(text: str) -> str:
    """Lowercase, drop Markdown/LaTeX punctuation ($ * _ `), collapse whitespace."""
    return " ".join(_MARKUP.sub("", text).lower().split())


def _distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def char_accuracy(truth: str, candidate: str) -> float:
    """1 - edit distance / longer length, after normalizing both; in [0, 1]."""
    a, b = normalize(truth), normalize(candidate)
    longest = max(len(a), len(b))
    return 1.0 if longest == 0 else 1.0 - _distance(a, b) / longest


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        print("usage: score_transcription TRUTH.md CAND.md [CAND.md ...]", file=sys.stderr)
        return 2
    with open(args[0], "r", encoding="utf-8") as f:
        truth = f.read()
    for path in args[1:]:
        with open(path, "r", encoding="utf-8") as f:
            print(f"{char_accuracy(truth, f.read()):.3f}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
