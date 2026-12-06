import runpy
import sys

import pytest

from core.env import gemini_utils
from core.env.inputs import require_input


def test_require_input(tmp_path):
    assert require_input(tmp_path, "Input") == tmp_path
    missing = tmp_path / "missing"
    with pytest.raises(SystemExit) as error:
        require_input(missing, "Input")
    assert str(error.value) == f"Input not found: {missing}. See the package README."


@pytest.mark.parametrize(("module", "args"), [
    ("core.indexer.index_search", ["query", "test", "--root", "{missing}"]),
    ("pipelines.convert_essays.convert_essays", ["--essays-dir", "{missing}"]),
    ("pipelines.convert_journal_articles.convert_journal_articles", ["--articles-dir", "{missing}"]),
    ("audio_generator.pipeline", ["--course", "test", "--academic-hub-root", "{missing}"]),
    ("agent.rag.rag_agent", ["--root", "{missing}"]),
    ("agent.study_guide", ["plan", "example.toml", "--root", "{missing}"]),
    ("agent.literature", ["--index-root", "{missing}", "status"]),
    ("resume_manager.tailor_resume", [
        "--resume-manager-dir", "{missing}", "--jd-file", "{missing}/job.txt",
        "--application-name", "test", "--interactive",
    ]),
])
def test_cli_reports_missing_input(module, args, tmp_path, monkeypatch, capsys):
    missing = tmp_path / "missing"

    def unexpected_client(*args, **kwargs):
        pytest.fail("The CLI tried creating a Gemini client before validating its input")

    monkeypatch.setattr(gemini_utils, "get_gemini_client", unexpected_client)
    monkeypatch.setattr(gemini_utils, "load_dotenv_override", unexpected_client)
    monkeypatch.setattr(sys, "argv", [module, *(arg.format(missing=missing) for arg in args)])
    with pytest.raises(SystemExit) as error:
        runpy.run_module(module, run_name="__main__")
    assert error.value.code not in (0, None)
    output = capsys.readouterr()
    assert str(missing) in f"{error.value}{output.out}{output.err}"
    assert not missing.exists()


def test_tailor_resume_reports_missing_job_description(tmp_path, monkeypatch):
    from resume_manager import tailor_resume

    (tmp_path / "resume_master.yaml").touch()
    job = tmp_path / "missing-job.txt"
    monkeypatch.setattr(sys, "argv", [
        "tailor_resume", "--resume-manager-dir", str(tmp_path), "--jd-file", str(job),
        "--application-name", "test", "--interactive",
    ])
    with pytest.raises(SystemExit) as error:
        tailor_resume.main()
    assert str(error.value) == f"Job description not found: {job}. See the package README."
