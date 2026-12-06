import json
from pathlib import Path

import pytest

from tools.check_private_inputs import check, main


FIXTURE = Path(__file__).parent / "fixtures/website_registry/subproject_registry.json"
SEED = Path(__file__).parents[1] / "core/env/seed_hub_config.json"
REGISTRY = "ai-sandbox/academic-rag-model/docs/trackers/subproject_registry.json"
HUB_CONFIG = "ai-sandbox/academic-hub/hub_config.json"
CODE = "ai-sandbox/academic-rag-model/sample/orchard/module.py"
STATUS = "ai-sandbox/academic-rag-model/docs/status/orchard.md"


@pytest.fixture
def tree(tmp_path):
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["subprojects"] = {"core_env": data["subprojects"]["core_env"]}
    for relative, content in (
        (REGISTRY, json.dumps(data)),
        (HUB_CONFIG, SEED.read_text(encoding="utf-8")),
        (CODE, ""),
        (STATUS, ""),
    ):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return tmp_path


def test_clean_tree_has_no_findings(tree):
    assert check(tree) == ([], [])


def test_registry_target_that_is_missing_is_a_finding(tree):
    (tree / CODE).unlink()
    findings, skipped = check(tree)
    assert any(CODE in finding for finding in findings)
    assert skipped == []


def test_hub_config_that_lost_a_seed_category_is_a_finding(tree):
    path = tree / HUB_CONFIG
    data = json.loads(path.read_text(encoding="utf-8"))
    name = next(name for name, entry in data["names"].items() if entry["kind"] == "category")
    del data["names"][name]
    path.write_text(json.dumps(data), encoding="utf-8")
    findings, skipped = check(tree)
    assert any(name in finding for finding in findings)
    assert skipped == []


def test_absent_input_is_reported_as_skipped(tree):
    (tree / HUB_CONFIG).unlink()
    findings, skipped = check(tree)
    assert findings == []
    assert len(skipped) == 1
    assert HUB_CONFIG in skipped[0]


def test_main_fails_when_nothing_could_be_checked(tmp_path, capsys):
    assert main(["--monorepo-root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert REGISTRY in out
    assert HUB_CONFIG in out


@pytest.mark.parametrize(("relative", "content"), [(HUB_CONFIG, "{"), (REGISTRY, "{}")])
def test_invalid_input_is_a_finding(tree, relative, content):
    (tree / relative).write_text(content, encoding="utf-8")
    findings, skipped = check(tree)
    assert any(relative in finding for finding in findings)
    assert skipped == []
