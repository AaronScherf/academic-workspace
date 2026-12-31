import shutil
import subprocess
from pathlib import Path

import pytest

from tools.public_repo.listing import published

PACKAGE = Path(__file__).resolve().parents[2]
TEMPLATE = PACKAGE / "tools/public_repo"
ROOT = PACKAGE.parents[1]


def test_private_and_loose_files_are_left_out():
    kept = [
        "AGENTS.md", ".claude/settings.json", "docs/WORKTREE_WORKFLOW.md",
        "examples/example.pdf", "ai-sandbox/academic-rag-model/guide_specs/README.md",
        "ai-sandbox/academic-rag-model/core/env/inputs.py",
        "ai-sandbox/academic-rag-model/pipelines/postprocess_notes/README.md",
        "ai-sandbox/academic-rag-model/tests/core/env/test_inputs.py",
        "ai-sandbox/academic-rag-model/tests/tools/test_public_readmes.py",
        "ai-sandbox/academic-rag-model/agent/literature/gold/gold_set.example.yaml",
    ]
    omitted = [
        "docs/x.md", "ai-sandbox/readme.md", "workspace_generator.sh", "docs/2026-11-29-x.md",
        "ai-sandbox/academic-rag-model/guide_specs/microecon/x.toml",
        "ai-sandbox/academic-rag-model/docs/x.md", "ai-sandbox/academic-rag-model/archive/x.py",
        "ai-sandbox/academic-rag-model/agent/literature/gold/gold_set.yaml",
        "ai-sandbox/academic-rag-model/tools/backup/README.md",
        "ai-sandbox/academic-rag-model/tools/backup/backup.example.json",
        "ai-sandbox/academic-rag-model/tools/backup/run_backup.ps1",
        "ai-sandbox/academic-rag-model/tests/tools/test_backup_script.py",
        "ai-sandbox/academic-rag-model/docs/status/tools/2026-11-30-split-link-map.md",
    ]
    rules = (TEMPLATE / "allowlist.txt").read_text(encoding="utf-8")
    selected = published(kept + omitted, rules)
    assert selected == sorted(kept)
    assert len(selected) == 10


@pytest.fixture
def public_checkout(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True)
    shutil.copyfile(TEMPLATE / "gitignore", tmp_path / ".gitignore")
    return tmp_path


def test_public_ignore_blocks_mounts_and_secrets(public_checkout):
    paths = [
        "ai-sandbox/academic-rag-model/docs/private.md",
        "ai-sandbox/academic-hub/private.md",
        "ai-sandbox/research/literature_gap/run/report.json",
        "ai-sandbox/academic-network/private.md",
        "ai-sandbox/personal-website/private.md",
        "ai-sandbox/trading/private.md",
        "ai-sandbox/virtual-reality/private.md",
        "ai-sandbox/.env", ".mcp.json", ".claude/settings.local.json",
        ".worktrees/task/x", "local/.reports/report.json", "local/__pycache__/x.pyc",
    ]
    result = subprocess.run(
        ["git", "check-ignore", "--stdin"], cwd=public_checkout,
        input="".join(f"{path}\n" for path in paths).encode("utf-8"), capture_output=True, check=True,
    )
    assert result.stdout.decode("utf-8").splitlines() == paths


def test_public_ignore_keeps_every_example_trackable(public_checkout):
    examples = ROOT / "examples"
    paths = [path.relative_to(ROOT).as_posix() for path in examples.rglob("*") if path.is_file()]
    assert paths
    result = subprocess.run(
        ["git", "check-ignore", "--stdin"], cwd=public_checkout,
        input="".join(f"{path}\n" for path in paths).encode("utf-8"), capture_output=True,
    )
    assert result.returncode == 1, result.stdout or result.stderr
