import subprocess
import sys


def test_subprocess_cannot_load_provider_keys_from_dotenv(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GEMINI_API_KEY=your-key\nPAID_GEMINI_KEY=your-key\nCORE_API_KEY=your-key\n"
        "ZOTERO_API_KEY=your-key\nGOOGLE_API_KEY=your-key\nOPENAI_API_KEY=your-key\n",
        encoding="utf-8",
    )
    child = """
import os
import sys
from pathlib import Path
from unittest.mock import patch

from agent.study_guide.cli import _paid_client
from agent.summary_enhance.enhance import _load_env
from core.env import gemini_utils

keys = ("GEMINI_API_KEY", "PAID_GEMINI_KEY", "GOOGLE_API_KEY",
        "OPENAI_API_KEY", "CORE_API_KEY", "ZOTERO_API_KEY")
assert all(key not in os.environ for key in keys), "provider key inherited"
assert os.environ.get("PYTHON_DOTENV_DISABLED") == "1", "dotenv guard not inherited"
with patch.object(gemini_utils, "_resolve_env_path", return_value=Path(sys.argv[1])) as resolve:
    gemini_utils.load_dotenv_override()
    resolve.assert_not_called()
_load_env(sys.argv[1])
with patch.object(gemini_utils, "get_gemini_client", return_value=None):
    _paid_client(sys.argv[1])
assert all(key not in os.environ for key in keys), "provider key loaded from dotenv"
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(env_file)],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
