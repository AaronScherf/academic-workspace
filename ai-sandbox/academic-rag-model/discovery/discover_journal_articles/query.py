"""
query.py
Query: what one discovery run is looking for, independent of which source
answers it. Saved as JSON so a run can be repeated.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Query:
    topics: list[str] = field(default_factory=list)
    authors: list[str] = field(default_factory=list)
    seeds: list[str] = field(default_factory=list)  # DOIs or OpenAlex IDs
    relevance_prompt: str = ""
    year_from: int | None = None
    year_to: int | None = None
    kinds: list[str] = field(default_factory=list)
    project: str | None = None
    label: str = ""

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Query:
        topics = list(args.topic or [])
        return cls(
            topics=topics,
            authors=list(args.faculty or []),
            relevance_prompt=args.relevance_prompt or "",
            label=", ".join(topics),
        )

    @classmethod
    def load(cls, path) -> Query:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path) -> None:
        text = json.dumps(asdict(self), indent=2, ensure_ascii=False) + "\n"
        Path(path).write_text(text, encoding="utf-8", newline="\n")
