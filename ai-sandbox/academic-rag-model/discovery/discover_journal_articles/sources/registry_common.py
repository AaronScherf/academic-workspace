"""
registry_common.py
What the DOI registry adapters (crossref.py, datacite.py) share: cleaning
registry text and checking that a fuzzy name search found the right person.
"""
from __future__ import annotations

import html
import re

_TAG_RE = re.compile(r"<[^>]+>")


def plain_text(value: str | None) -> str:
    """`value` without markup or HTML entities, on one line."""
    return " ".join(html.unescape(_TAG_RE.sub(" ", value or "")).split())


def names_match(wanted: str, authors: list[str]) -> bool:
    """True if one of `authors` ('First Last') has the family name of `wanted` and, where both give one, the
    same first initial. A registry's name search also returns other people who share part of the name."""
    want = [w for w in re.split(r"[\s.]+", wanted.casefold()) if w]
    for author in authors:
        have = [w for w in re.split(r"[\s.]+", author.casefold()) if w]
        if not want or not have or have[-1] != want[-1]:
            continue
        if len(want) == 1 or len(have) == 1 or have[0][0] == want[0][0]:
            return True
    return False
