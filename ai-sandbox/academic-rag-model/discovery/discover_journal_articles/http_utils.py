"""
http_utils.py
Generic HTTP retry loop and download pacing shared by discovery.py and
access.py. Deliberately not common.gemini_utils.call_with_retries -- that
helper's retry-delay parsing is written specifically for Gemini's own
"retryDelay"/"retry in Ns" error text, not a standard HTTP Retry-After
header.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

from core.env.openalex import openalex_auth


QUOTA_STATUSES = frozenset({402, 429})  # what a spent API budget or a rate limit looks like once retries run out
_requests_made = 0


def requests_made() -> int:
    """How many HTTP requests this process has sent through fetch_with_retries, retries included. Callers take the
    difference between two readings to count their own."""
    return _requests_made


class FetchError(RuntimeError):
    """Raised when an HTTP request fails after exhausting all retries. status_code is None when no response came;
    connection_failed then says whether the host could not be reached (a timeout does not count)."""

    def __init__(self, message: str, status_code: int | None = None, connection_failed: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.connection_failed = connection_failed


def _parse_retry_after(value: str | None) -> float | None:
    """Accepts either a numeric seconds value or an HTTP-date (RFC 7231
    allows both). Returns None if the header is absent or unparseable
    either way, so the caller falls back to its own default backoff."""
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        seconds = None
    if seconds is not None:
        if seconds != seconds:  # NaN is unparseable for our purposes
            return None
        return max(seconds, 0.0)
    try:
        retry_at = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=timezone.utc)
    return max((retry_at - datetime.now(timezone.utc)).total_seconds(), 0.0)


def fetch_with_retries(
    method: str,
    url: str,
    *,
    retries: int = 3,
    backoff_seconds: float = 2.0,
    max_wait_seconds: float = 60.0,
    timeout: float = 30.0,
    **request_kwargs,
) -> requests.Response:
    request_kwargs.setdefault("timeout", timeout)
    auth = openalex_auth(url)  # requests drops it on a redirect to another host
    if auth:
        request_kwargs["headers"] = {**(request_kwargs.get("headers") or {}), **auth}
    last_response = None
    last_error = None
    for attempt in range(retries):
        global _requests_made
        _requests_made += 1
        try:
            response = requests.request(method, url, **request_kwargs)
        except requests.RequestException as err:
            last_error = err
            if attempt < retries - 1:
                time.sleep(min(backoff_seconds * (attempt + 1), max_wait_seconds))
            continue

        if response.status_code < 400:
            return response

        last_response = response
        retryable = response.status_code == 429 or response.status_code >= 500
        if retryable and attempt < retries - 1:
            wait = _parse_retry_after(response.headers.get("Retry-After"))
            if wait is None:
                wait = backoff_seconds * (attempt + 1)
            time.sleep(min(wait, max_wait_seconds))
            continue
        break

    if last_response is not None:
        raise FetchError(
            f"{method} {url} failed with status {last_response.status_code} after {retries} attempts",
            status_code=last_response.status_code,
        )
    raise FetchError(
        f"{method} {url} failed after {retries} attempts: {last_error}",
        connection_failed=isinstance(last_error, requests.ConnectionError)
        and not isinstance(last_error, requests.Timeout),
    )


def is_pdf_response(response: requests.Response) -> bool:
    """True only if Content-Type is application/pdf -- catches a login or
    landing page (text/html) before it's ever written to disk, per spec S6."""
    return "application/pdf" in response.headers.get("Content-Type", "").lower()


def is_valid_pdf_bytes(content: bytes) -> bool:
    """Checks the %PDF- magic bytes and that pypdf can actually open the
    content -- is_pdf_response() alone trusts the Content-Type header,
    which a misconfigured host or error page can mislabel."""
    if not content.startswith(b"%PDF-"):
        return False
    import io

    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(content))
        page_count = len(reader.pages)
    except Exception:
        return False
    return page_count > 0
