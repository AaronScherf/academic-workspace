from unittest.mock import MagicMock, patch

import pytest

from discovery.discover_journal_articles.http_utils import fetch_with_retries


def _sent_headers(url, monkeypatch, key="secret-key", **kwargs):
    if key:
        monkeypatch.setenv("OPENALEX_API_KEY", key)
    else:
        monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    with patch("discovery.discover_journal_articles.http_utils.requests.request",
               return_value=MagicMock(status_code=200)) as request:
        fetch_with_retries("GET", url, **kwargs)
    return request.call_args.args[1], request.call_args.kwargs.get("headers") or {}


def test_openalex_requests_carry_the_key_in_a_header_only(monkeypatch):
    url, headers = _sent_headers("https://api.openalex.org/works", monkeypatch, params={"page": 1})
    assert headers["Authorization"] == "Bearer secret-key"
    assert "secret-key" not in url


def test_other_headers_are_kept(monkeypatch):
    _, headers = _sent_headers("https://api.openalex.org/works", monkeypatch, headers={"User-Agent": "x"})
    assert (headers["User-Agent"], headers["Authorization"]) == ("x", "Bearer secret-key")


@pytest.mark.parametrize("url", [
    "https://api.unpaywall.org/v2/10.1/x", "https://api.openalex.org.example.com/works",
    "http://api.openalex.org/works", "https://example.com/?u=https://api.openalex.org/works",
])
def test_no_other_host_is_sent_the_key(url, monkeypatch):
    assert "Authorization" not in _sent_headers(url, monkeypatch)[1]


def test_without_a_key_nothing_is_added(monkeypatch):
    assert "Authorization" not in _sent_headers("https://api.openalex.org/works", monkeypatch, key=None)[1]
