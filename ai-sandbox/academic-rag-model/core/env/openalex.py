"""The owner's free OpenAlex API key, which raises the daily request budget from $0.10 (shared by everyone on the
network) to $1. Every caller of api.openalex.org adds openalex_auth(url) to its headers."""
from __future__ import annotations

import os

from core.env.gemini_utils import _resolve_env_path, dotenv_disabled

_HOST_PREFIX = "https://api.openalex.org/"


def openalex_key() -> str | None:
    """OPENALEX_API_KEY from the environment, else from ai-sandbox/.env, so a command that never loads .env still
    uses it. The environment is not changed."""
    key = os.environ.get("OPENALEX_API_KEY")
    if key or dotenv_disabled():
        return key or None
    try:
        from dotenv import dotenv_values
    except ImportError:
        return None
    return dotenv_values(_resolve_env_path()).get("OPENALEX_API_KEY") or None


def openalex_auth(url: str) -> dict[str, str]:
    """The Authorization header for an OpenAlex API URL; empty for any other URL or with no key. A header, so the
    key is never part of a URL in a cache key, an error message or a log."""
    key = openalex_key() if url.startswith(_HOST_PREFIX) else None
    return {"Authorization": f"Bearer {key}"} if key else {}
