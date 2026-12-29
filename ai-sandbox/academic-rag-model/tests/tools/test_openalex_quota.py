import io
import json
from unittest.mock import patch

from core.env.openalex import low_budget_warning, openalex_quota
from tools import openalex_quota as command

ANSWER = {"api_key": "secret-key", "rate_limit": {
    "daily_budget_usd": 1, "daily_used_usd": 0.85, "daily_remaining_usd": 0.15, "prepaid_remaining_usd": 0,
    "resets_at": "2026-12-29T07:05:00.000Z", "resets_in_seconds": 7500}}


def _answer(data=ANSWER):
    return patch("core.env.openalex.urllib.request.urlopen",
                 side_effect=lambda *a, **k: io.BytesIO(json.dumps(data).encode()))


def test_only_the_budget_figures_are_returned_never_the_key(monkeypatch):
    monkeypatch.setenv("OPENALEX_API_KEY", "secret-key")
    with _answer() as urlopen:
        quota = openalex_quota()
    assert quota["daily_remaining_usd"] == 0.15 and "secret-key" not in str(quota)
    request = urlopen.call_args.args[0]
    assert request.full_url == "https://api.openalex.org/rate-limit"
    assert request.unredirected_hdrs["Authorization"] == "Bearer secret-key"


def test_an_unreachable_or_odd_answer_is_none():
    with patch("core.env.openalex.urllib.request.urlopen", side_effect=OSError("offline")):
        assert openalex_quota() is None
    with _answer({"error": "nope"}):
        assert openalex_quota() is None


def test_the_warning_is_below_twenty_cents_unless_set_otherwise(monkeypatch):
    quota = ANSWER["rate_limit"]
    monkeypatch.delenv("OPENALEX_WARN_BELOW_USD", raising=False)
    assert "below $0.20" in low_budget_warning(quota)
    monkeypatch.setenv("OPENALEX_WARN_BELOW_USD", "0.10")
    assert low_budget_warning(quota) is None
    monkeypatch.setenv("OPENALEX_WARN_BELOW_USD", "not a number")
    assert "below $0.20" in low_budget_warning(quota)


def test_prepaid_credit_counts_toward_what_is_left(monkeypatch):
    monkeypatch.delenv("OPENALEX_WARN_BELOW_USD", raising=False)
    assert low_budget_warning({**ANSWER["rate_limit"], "prepaid_remaining_usd": 5}) is None


def test_the_command_prints_the_figures_and_no_key(monkeypatch, capsys):
    monkeypatch.setenv("OPENALEX_API_KEY", "secret-key")
    with _answer(), patch.object(command, "load_dotenv_override"):
        assert command.main() == 0
    out = capsys.readouterr().out
    assert "$0.150 of $1.00 left" in out and "07:05 UTC" in out and "WARNING" in out
    assert "secret-key" not in out


def test_the_command_fails_plainly_when_it_cannot_read(capsys):
    with patch.object(command, "openalex_quota", return_value=None), patch.object(command, "load_dotenv_override"):
        assert command.main() == 1
    assert "Could not read" in capsys.readouterr().out
