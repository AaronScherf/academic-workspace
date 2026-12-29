from pathlib import Path
from unittest.mock import patch

from core.env.openalex import openalex_auth, openalex_key

URL = "https://api.openalex.org/works"


def test_the_environment_key_is_used_for_openalex_only(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "k1")
    assert openalex_auth(URL) == {"Authorization": "Bearer k1"}
    assert openalex_auth("https://api.openalex.org.example.com/works") == {}


def test_the_env_file_is_read_when_the_variable_is_not_loaded(tmp_path: Path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("OPENALEX_API_KEY=from-file\n", encoding="utf-8")
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    with patch("core.env.openalex._resolve_env_path", return_value=env):
        assert openalex_key() == "from-file"


def test_disabled_dotenv_means_no_file_read(monkeypatch):
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    with patch("core.env.openalex._resolve_env_path", side_effect=AssertionError("read the file")):
        assert openalex_key() is None
