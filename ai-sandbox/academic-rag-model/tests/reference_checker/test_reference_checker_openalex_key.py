import io
from unittest.mock import patch

from reference_checker.checker import RegistryClient


class _Answer(io.BytesIO):
    status = 200


def _request_for(url, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "secret-key")
    with patch("reference_checker.checker.urllib.request.urlopen", return_value=_Answer(b"{}")) as urlopen:
        RegistryClient(tmp_path, pace=0).get(url)
    return urlopen.call_args.args[0]


def test_openalex_lookups_send_the_key_but_never_to_a_redirect_target(tmp_path, monkeypatch):
    request = _request_for("https://api.openalex.org/works?search=x", tmp_path, monkeypatch)
    assert request.unredirected_hdrs["Authorization"] == "Bearer secret-key"
    assert "Authorization" not in request.headers and "secret-key" not in request.full_url


def test_crossref_lookups_do_not_send_it(tmp_path, monkeypatch):
    request = _request_for("https://api.crossref.org/works?query=x", tmp_path, monkeypatch)
    assert "Authorization" not in {**request.headers, **request.unredirected_hdrs}
