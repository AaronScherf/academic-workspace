"""The owner's free OpenAlex API key, which raises the daily request budget from $0.10 (shared by everyone on the
network) to $1. Every caller of api.openalex.org adds openalex_auth(url) to its headers."""
from __future__ import annotations

import json
import os
import urllib.request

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


_DEFAULT_WARN_BELOW_USD = 0.20


def openalex_quota(timeout: float = 10) -> dict | None:
    """Today's budget figures from OpenAlex's /rate-limit, which costs nothing to ask. None when it cannot be read.
    The answer also repeats the key, so only the figures are returned."""
    url = _HOST_PREFIX + "rate-limit"
    request = urllib.request.Request(url)
    for name, value in openalex_auth(url).items():
        request.add_unredirected_header(name, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            figures = json.load(response)["rate_limit"]
        float(figures["daily_remaining_usd"]), float(figures["daily_budget_usd"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return figures


def describe_quota(quota: dict) -> str:
    resets = str(quota.get("resets_at") or "")[11:16]
    text = f"OpenAlex budget: ${quota['daily_remaining_usd']:.3f} of ${quota['daily_budget_usd']:.2f} left today"
    if quota.get("prepaid_remaining_usd"):
        text += f", plus ${quota['prepaid_remaining_usd']:.2f} prepaid"
    return text + (f" (resets {resets} UTC)" if resets else "")


def low_budget_warning(quota: dict) -> str | None:
    """The warning when less than OPENALEX_WARN_BELOW_USD (default $0.20) is left, else None."""
    try:
        floor = float(os.environ.get("OPENALEX_WARN_BELOW_USD") or _DEFAULT_WARN_BELOW_USD)
    except ValueError:
        floor = _DEFAULT_WARN_BELOW_USD
    if quota["daily_remaining_usd"] + (quota.get("prepaid_remaining_usd") or 0) >= floor:
        return None
    return (f"WARNING: OpenAlex budget is below ${floor:.2f}; a large run may stop part way, when OpenAlex "
            "refuses further requests until the reset.")
