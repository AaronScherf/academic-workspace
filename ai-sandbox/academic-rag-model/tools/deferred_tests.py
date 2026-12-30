"""Test groups that a healthy nightly full run can cover for unrelated changes."""

SHARED = frozenset({
    "conftest.py",
    "tests/conftest.py",
    "tests/tools/conftest.py",
    "requirements.txt",
    "pytest.ini",
    "tools/__init__.py",
    "tools/deferred_tests.py",
})

_LANDING_INPUTS = frozenset({
    "tools/land_branch.py",
    "tools/git_workflow.py",
    "tools/run_tests_chunked.py",
    "tools/guard_binaries.py",
    "tools/guard_privacy.py",
    "tools/guard_binaries_allow.txt",
    "tools/impact_selection.py",
    "reference_checker/__init__.py",
    "reference_checker/review.py",
    "core/indexer/review_envelope.py",
    "reference_checker/checker.py",
    "core/env/openalex.py",
    "tests/tools/git_fixture.py",
})

GROUPS = {
    "landing": (
        frozenset({"tests/tools/test_land_branch.py"}),
        _LANDING_INPUTS,
    ),
    "website_audit": (
        frozenset({
            "tests/tools/test_audit_website_sync.py",
            "tests/tools/test_audit_website_sync_git.py",
            "tests/tools/test_website_sync_scan.py",
        }),
        frozenset({
            "tools/audit_website_sync.py",
            "tools/website_sync_scan.py",
            "tools/website_sync_registry.py",
            "tools/subproject_registry.schema.json",
        }),
    ),
    "website_landing": (
        frozenset({"tests/tools/test_land_website.py"}),
        _LANDING_INPUTS | {"tools/land_website.py"},
    ),
}


def deferred(relative: set[str], outside: set[str], *, full: bool, backstop_off: str) -> list[str]:
    """Return tests of unchanged tool groups when the nightly run backs the check."""
    if full or backstop_off or relative & SHARED:
        return []

    hooks_changed = any(path.startswith(".githooks/") for path in outside)
    registry_fixture_changed = any(path.startswith("tests/tools/fixtures/website_registry/") for path in relative)
    affected = set()
    if hooks_changed:
        affected.update(("landing", "website_landing"))
    if registry_fixture_changed:
        affected.add("website_audit")

    return sorted(
        test for group, (tests, dependencies) in GROUPS.items()
        if group not in affected and not relative & (tests | dependencies)
        for test in tests
    )
