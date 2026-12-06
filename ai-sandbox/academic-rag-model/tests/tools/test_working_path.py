"""Offline acceptance tests for the public working path."""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from core.indexer import index_card, index_search
from pipelines.transcribe_notes import transcribe_notes


EXAMPLE_HUB = Path(__file__).resolve().parents[4] / "examples" / "academic-hub"
NOTES_SUBDIR = "academic_resources/garden_design/lecture_notes"


class ExampleGemini:
    def __init__(self):
        self.models = self
        self.transcriptions = 0

    def generate_content(self, *, model, contents, config):
        if config.get("response_mime_type") == "application/json":
            text = json.dumps({
                "title": "Raised Beds",
                "doc_type": "lecture_notes",
                "summary": "A guide to planting depth in raised beds.",
                "level": "introductory",
            })
        else:
            assert model == "gemini-3.1-flash-lite"
            assert any(
                getattr(getattr(part, "inline_data", None), "mime_type", None) == "image/png"
                for part in contents
            )
            self.transcriptions += 1
            text = (
                "# Raised Beds\n\n"
                "Allow at least 30 cm of soil for deep roots. "
                "Use loose, well-draining soil so roots can spread and reach water."
            )
            if isinstance(contents[0], str):
                text = f"--- PAGE 1 ---\n{text}"
        return SimpleNamespace(text=text, usage_metadata=None)

    def embed_content(self, *, model, contents, config):
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0])])


def test_working_path_runs_offline(tmp_path, monkeypatch, capsys):
    # Mirror the public clone: the example hub sits under the enclosing Git root.
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    hub = tmp_path / "ai-sandbox" / "academic-hub"
    shutil.copytree(EXAMPLE_HUB, hub)
    monkeypatch.setenv("ACADEMIC_HUB_ROOT_OVERRIDE", str(hub))
    monkeypatch.setenv("ACADEMIC_HUB_CONFIG", str(hub / "hub_config.json"))
    client = ExampleGemini()
    monkeypatch.setattr(transcribe_notes, "get_gemini_client", lambda: client)
    monkeypatch.setattr(index_search, "get_gemini_client", lambda: client)

    monkeypatch.setattr(sys, "argv", [
        "transcribe_notes", "--notes-subdir", NOTES_SUBDIR, "--driver", "api",
        "--force-vision", "--model", "gemini-3.1-flash-lite",
    ])
    transcribe_notes.main()
    assert client.transcriptions >= 1
    cards = index_card.load_shard(str(hub), "garden_design")
    assert len(cards) == 1
    assert cards[0]["course"] == "garden_design"
    assert cards[0]["path"].endswith("/raised_beds.md")

    monkeypatch.setattr(sys, "argv", [
        "index_search", "--root", str(hub), "chunk", "--course", "garden_design",
    ])
    index_search.main()
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", [
        "index_search", "--root", str(hub), "query", "how deep should a raised bed be", "--passages",
    ])
    index_search.main()
    assert "raised_beds" in capsys.readouterr().out


def test_saved_outputs_are_not_under_the_copied_hub():
    assert EXAMPLE_HUB.is_dir()
    assert not list(EXAMPLE_HUB.rglob("*.md"))
    assert not list(EXAMPLE_HUB.rglob(".index"))
