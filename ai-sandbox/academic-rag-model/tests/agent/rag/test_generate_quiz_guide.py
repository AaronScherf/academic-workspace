from pathlib import Path

from agent.rag import generate_quiz_guide as module


def test_default_hub_root_is_the_sibling_folder(monkeypatch):
    monkeypatch.delenv("ACADEMIC_HUB_ROOT_OVERRIDE", raising=False)
    assert module.default_hub_root() == Path(module.__file__).resolve().parents[3] / "academic-hub"


def test_override_wins(monkeypatch, tmp_path):
    override = tmp_path / "other hub"
    monkeypatch.setenv("ACADEMIC_HUB_ROOT_OVERRIDE", str(override))
    assert module.default_hub_root() == override
