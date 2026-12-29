import io
from unittest.mock import patch

from agent.literature.profile import metadata


def test_openalex_lookups_send_the_key_and_crossref_lookups_do_not(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "secret-key")
    with patch("agent.literature.profile.metadata.urllib.request.urlopen",
               side_effect=lambda *a, **k: io.BytesIO(b"{}")) as urlopen:
        metadata.openalex_lookup("10.1/x")
        metadata.crossref_lookup("10.1/x")
    openalex, crossref = (call.args[0] for call in urlopen.call_args_list)
    assert openalex.unredirected_hdrs["Authorization"] == "Bearer secret-key"
    assert "secret-key" not in openalex.full_url
    assert "Authorization" not in {**crossref.headers, **crossref.unredirected_hdrs}
