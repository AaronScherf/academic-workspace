"""M1 Task 1 registry/schema fixtures; CLI behavior arrives in later tasks."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.website_sync_registry import (
    RegistryError,
    load_registry,
    missing_monorepo_targets,
    validate_registry,
)


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures/website_registry/subproject_registry.json"
SCHEMA_PATH = PACKAGE_ROOT / "tools/subproject_registry.schema.json"


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "monorepo"
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for entry in data["subprojects"].values():
        paths = [*entry["code_paths"], *(row["path"] for row in entry["status_docs"])]
        if entry["readme_path"]:
            paths.append(entry["readme_path"])
        if entry["website"]["page"]:
            paths.append(entry["website"]["page"])
        for record in entry["lifecycle_records"].values():
            for field in ("specs", "implementation_plans", "test_paths"):
                paths.extend(record[field])
        for path in paths:
            target = root / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
    (root / FIXTURE.name).write_bytes(FIXTURE.read_bytes())
    return root


@pytest.fixture
def source(tree: Path) -> tuple[dict, dict]:
    return (
        json.loads((tree / FIXTURE.name).read_text(encoding="utf-8")),
        json.loads(SCHEMA_PATH.read_text(encoding="utf-8")),
    )


def check(data: dict, schema: dict, *, root: Path) -> None:
    validate_registry(data, schema, root)


def test_invented_inventory_is_valid_and_complete(source, tree):
    data, schema = source
    check(data, schema, root=tree)
    assert missing_monorepo_targets(data, tree) == []
    assert load_registry(tree / FIXTURE.name, tree) == data


def test_missing_planned_page_does_not_invalidate_registry(source: tuple[dict, dict], tmp_path: Path, tree: Path) -> None:
    data, schema = source
    assert not (tmp_path / data["subprojects"]["concept_graph"]["website"]["page"]).exists()
    validate_registry(data, schema, tree, tmp_path)


@pytest.mark.parametrize("field,suffix", [
    ("specs", "docs/superpowers/specs/nonexistent.md"),
    ("implementation_plans", "docs/superpowers/plans/nonexistent.md"),
    ("test_paths", "tests/nonexistent.py"),
])
def test_missing_configured_document_is_a_finding_not_a_schema_error(source: tuple[dict, dict], field: str, suffix: str, tree: Path) -> None:
    data, schema = copy.deepcopy(source)
    missing = "ai-sandbox/academic-rag-model/" + suffix
    data["subprojects"]["rag"]["lifecycle_records"]["rag-agent"][field].append(missing)
    check(data, schema, root=tree)
    assert missing in missing_monorepo_targets(data, tree)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.update(version="2.0.0"),
        lambda d: d.update(unknown_key=True),
        lambda d: d["subprojects"]["guided_solutions"].update(code_paths=["fake"]),
        lambda d: d["subprojects"]["core_env"].update(readme_absence_reason=None),
        lambda d: d["subprojects"]["source_indexer"]["website"].update(page=None),
        lambda d: d["subprojects"]["source_indexer"]["lifecycle_records"]["source-indexer-core"]["absence_reasons"].update(specs="reason despite nonempty specs"),
        lambda d: d["subprojects"]["rag"]["status_docs"][0].update(role="unknown"),
        lambda d: d["subprojects"]["rag"]["status_docs"][0].update(lifecycle_ids=["rag-agent", "rag-agent"]),
    ],
)
def test_strict_schema_rejects_contract_changes(source: tuple[dict, dict], mutate, tree: Path) -> None:
    data, schema = copy.deepcopy(source)
    mutate(data)
    with pytest.raises(RegistryError, match="schema error"):
        check(data, schema, root=tree)


def test_duplicate_json_keys_rejected(tmp_path: Path) -> None:
    (tmp_path / "subproject_registry.json").write_text('{"version":"1.0.0","version":"2.0.0"}', encoding="utf-8")
    with pytest.raises(RegistryError, match="duplicate JSON key"):
        load_registry(tmp_path / "subproject_registry.json", tmp_path)


def test_duplicate_lifecycle_record_keys_rejected(tmp_path: Path, source: tuple[dict, dict]) -> None:
    data, _ = source
    payload = json.dumps(data).replace('"rag-agent": {', '"rag-agent": {}, "rag-agent": {', 1)
    (tmp_path / "subproject_registry.json").write_text(payload, encoding="utf-8")
    with pytest.raises(RegistryError, match="duplicate JSON key: rag-agent"):
        load_registry(tmp_path / "subproject_registry.json", tmp_path)


@pytest.mark.parametrize("path", ["../outside", "C:/escape", "//server/share", "foo\\bar", "foo/./bar", "foo//bar", ":(glob)foo", "foo/*.md"])
def test_unsafe_paths_rejected(source: tuple[dict, dict], path: str, tree: Path) -> None:
    data, schema = copy.deepcopy(source)
    data["subprojects"]["source_indexer"]["code_paths"][0] = path
    with pytest.raises(RegistryError, match="path"):
        check(data, schema, root=tree)


def test_status_lifecycle_ids_and_supersession_graph_are_checked(source: tuple[dict, dict], tree: Path) -> None:
    original, schema = source
    data = copy.deepcopy(original)
    data["subprojects"]["rag"]["status_docs"][0]["lifecycle_ids"] = ["missing-revision"]
    with pytest.raises(RegistryError, match="dangling"):
        check(data, schema, root=tree)

    data = copy.deepcopy(original)
    records = data["subprojects"]["summary_enhancement"]["lifecycle_records"]
    records["summary-enhancement-v1"]["supersedes"] = ["summary-enhancement-v2"]
    with pytest.raises(RegistryError, match="cycle"):
        check(data, schema, root=tree)

    data = copy.deepcopy(original)
    data["subprojects"]["summary_enhancement"]["lifecycle_records"]["summary-enhancement-v2"]["supersedes"] = ["not-there"]
    with pytest.raises(RegistryError, match="invalid .* supersedes"):
        check(data, schema, root=tree)


def test_page_owner_status_duplication_and_members_are_checked(source: tuple[dict, dict], tree: Path) -> None:
    original, schema = source
    data = copy.deepcopy(original)
    data["subprojects"]["rag"]["website"]["page"] = data["subprojects"]["tutor_diagnosis"]["website"]["page"]
    with pytest.raises(RegistryError, match="page claimed"):
        check(data, schema, root=tree)

    data = copy.deepcopy(original)
    data["subprojects"]["rag"]["status_docs"].append(copy.deepcopy(data["subprojects"]["rag"]["status_docs"][0]))
    data["subprojects"]["rag"]["status_docs"][-1]["role"] = "historical"
    with pytest.raises(RegistryError, match="duplicate/case-colliding"):
        check(data, schema, root=tree)

    data = copy.deepcopy(original)
    data["subprojects"]["tutor_diagnosis"]["status_docs"][0]["path"] = data["subprojects"]["rag"]["status_docs"][0]["path"]
    data["subprojects"]["tutor_diagnosis"]["status_docs"][0]["role"] = "historical"
    with pytest.raises(RegistryError, match="conflicting role"):
        check(data, schema, root=tree)

    data = copy.deepcopy(original)
    data["subprojects"]["academic_hub_overview"]["members"].append("core_env")
    with pytest.raises(RegistryError, match="nonpublic"):
        check(data, schema, root=tree)


def test_windows_case_and_exclusion_conflicts(source: tuple[dict, dict], tree: Path) -> None:
    original, schema = source
    data = copy.deepcopy(original)
    data["subprojects"]["rag"]["readme_path"] = "ai-sandbox/academic-rag-model/Agent/Rag/README.md"
    with pytest.raises(RegistryError, match="Windows case collision"):
        check(data, schema, root=tree)

    data = copy.deepcopy(original)
    data["discovery_exclusions"].append({"path": data["subprojects"]["rag"]["code_paths"][0], "reason": "wrong"})
    with pytest.raises(RegistryError, match="conflicts with registered code"):
        check(data, schema, root=tree)

    data = copy.deepcopy(original)
    data["discovery_exclusions"].append({"path": "ai-sandbox/academic-rag-model/agent", "reason": "wrong parent"})
    with pytest.raises(RegistryError, match="conflicts with registered code"):
        check(data, schema, root=tree)


def test_schema_never_resolves_remote_refs(source: tuple[dict, dict], tree: Path) -> None:
    data, schema = copy.deepcopy(source)
    schema["$defs"]["path"]["$ref"] = "https://example.invalid/schema.json"
    with pytest.raises(RegistryError, match="must be local"):
        check(data, schema, root=tree)


def test_registry_cannot_be_loaded_from_outside_selected_root(tmp_path: Path, source: tuple[dict, dict], tree: Path) -> None:
    data, _ = source
    (tmp_path / "subproject_registry.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RegistryError, match="inside the selected workspace checkout"):
        load_registry(tmp_path / "subproject_registry.json", tree)


def test_symlink_escape_rejected(tmp_path: Path, source: tuple[dict, dict]) -> None:
    data, schema = copy.deepcopy(source)
    root = tmp_path / "repo"
    root.mkdir()
    link = root / "escape"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable")
    data["subprojects"]["rag"]["code_paths"] = ["escape/outside"]
    with pytest.raises(RegistryError, match="escapes repository"):
        check(data, schema, root=root)
