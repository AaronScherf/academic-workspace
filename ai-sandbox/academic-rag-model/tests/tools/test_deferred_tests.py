import ast
from pathlib import Path

import pytest

from tools import deferred_tests


LANDING = {"tests/tools/test_land_branch.py"}
WEBSITE_AUDIT = {
    "tests/tools/test_audit_website_sync.py",
    "tests/tools/test_audit_website_sync_git.py",
    "tests/tools/test_website_sync_scan.py",
}
WEBSITE_LANDING = {"tests/tools/test_land_website.py"}
ALL = LANDING | WEBSITE_AUDIT | WEBSITE_LANDING
PROJECT = Path(__file__).resolve().parents[2]


def deferred(*paths, outside=(), full=False, backstop_off=""):
    return deferred_tests.deferred(set(paths), set(outside), full=full, backstop_off=backstop_off)


def test_unrelated_change_defers_all_five_files():
    assert deferred("core/indexer/index_card.py", "tests/core/conftest.py") == sorted(ALL)


@pytest.mark.parametrize("path", [
    "tools/land_branch.py", "tools/git_workflow.py", "tools/run_tests_chunked.py",
    "tools/guard_binaries.py", "tools/guard_binaries_allow.txt", "tools/impact_selection.py",
    "reference_checker/__init__.py", "reference_checker/checker.py", "reference_checker/review.py",
    "tests/tools/git_fixture.py",
    "core/indexer/review_envelope.py",
])
def test_landing_dependencies_restore_both_landing_groups(path):
    assert deferred(path) == sorted(WEBSITE_AUDIT)


def test_hook_changes_restore_both_landing_groups():
    assert deferred(outside={".githooks/nested/pre-push"}) == sorted(WEBSITE_AUDIT)


@pytest.mark.parametrize("path", [
    "tools/audit_website_sync.py", "tools/website_sync_scan.py", "tools/website_sync_registry.py",
    "tools/subproject_registry.schema.json", "tests/tools/fixtures/website_registry/new.json",
])
def test_website_audit_dependencies_restore_website_audit(path):
    assert deferred(path) == sorted(LANDING | WEBSITE_LANDING)


def test_website_landing_dependency_restores_website_landing():
    assert deferred("tools/land_website.py") == sorted(LANDING | WEBSITE_AUDIT)


@pytest.mark.parametrize("path", [
    "conftest.py", "tests/conftest.py", "tests/tools/conftest.py", "requirements.txt",
    "pytest.ini", "tools/__init__.py", "tools/deferred_tests.py",
])
def test_shared_triggers_restore_all_groups(path):
    assert deferred(path) == []


@pytest.mark.parametrize("group", [LANDING, WEBSITE_AUDIT, WEBSITE_LANDING])
def test_own_test_change_restores_group(group):
    for path in group:
        assert deferred(path) == sorted(ALL - group)


def test_full_and_disabled_backstop_restore_all_groups():
    assert deferred(full=True) == []
    assert deferred(backstop_off="the last full-main run did not finish") == []


def _module_path(module):
    stem = module.replace(".", "/")
    for path in (f"{stem}.py", f"{stem}/__init__.py"):
        if (PROJECT / path).is_file():
            return path
    return None


def _local_imports(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if (PROJECT / alias.name.split(".")[0]).is_dir():
                    yield alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            if not (PROJECT / node.module.split(".")[0]).is_dir():
                continue
            if node.module.startswith(("tools.", "reference_checker.")):
                yield node.module
            for alias in node.names:
                submodule = f"{node.module}.{alias.name}"
                if node.module in {"tools", "reference_checker"} or _module_path(submodule):
                    yield submodule
                elif not node.module.startswith(("tools.", "reference_checker.")):
                    yield node.module


def _walk(group) -> set[str]:
    files, dependencies = deferred_tests.GROUPS[group]
    todo = list(files)
    seen = set(todo)
    traversed = set(todo)
    while todo:
        current = todo.pop()
        for module in _local_imports(PROJECT / current):
            path = _module_path(module)
            assert path is not None, f"{current} imports an untracked module: {module}"
            assert path in dependencies or path in deferred_tests.SHARED, (current, path)
            seen.add(path)
            if module.split(".")[0] in {"tools", "reference_checker"} and path not in traversed:
                traversed.add(path)
                todo.append(path)
    return seen


@pytest.mark.parametrize("group", ["landing", "website_audit", "website_landing"])
def test_group_dependencies_cover_transitive_tool_and_direct_local_imports(group):
    _walk(group)


@pytest.mark.parametrize("group", ["landing", "website_landing"])
def test_landing_walk_reaches_through_the_checker_package(group):
    assert {"reference_checker/review.py", "reference_checker/checker.py",
            "tools/git_workflow.py", "core/indexer/review_envelope.py"} <= _walk(group)
