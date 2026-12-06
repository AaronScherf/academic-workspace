"""Suite-wide pin of the hub vocabulary.

The shipped academic-hub/hub_config.json changes whenever the owner confirms a folder. Every test
reads the frozen seed instead. The owner can validate the shipped file with
python -m tools.check_private_inputs.
A test that needs a different vocabulary sets ACADEMIC_HUB_CONFIG itself.
"""
import os
from pathlib import Path

import pytest

SEED_HUB_CONFIG = Path(__file__).parent / "core" / "env" / "seed_hub_config.json"


def pytest_configure():
    """Prevent tests and their child processes from loading live credentials."""
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    provider_credentials = {
        "PAID_GEMINI_KEY", "OPENALEX_CONTACT_EMAIL", "GOOGLE_APPLICATION_CREDENTIALS",
        "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN",
        "AZURE_CLIENT_SECRET", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN",
        "GITHUB_TOKEN", "GOOGLE_CLOUD_ACCESS_TOKEN",
    }
    for name in tuple(os.environ):
        if name in provider_credentials or name.endswith(("_API_KEY", "_API_TOKEN", "_ACCESS_TOKEN")):
            os.environ.pop(name)


@pytest.fixture(autouse=True)
def _pin_hub_config_to_seed(monkeypatch):
    monkeypatch.setenv("ACADEMIC_HUB_CONFIG", str(SEED_HUB_CONFIG))
