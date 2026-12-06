"""Check the owner's local website registry and hub configuration."""
from __future__ import annotations

import argparse
from pathlib import Path

from jsonschema.exceptions import SchemaError

from core.env.hub_vocabulary import LEGACY_VOCABULARY, load_vocabulary
from tools.website_sync_registry import RegistryError, load_registry, missing_monorepo_targets


REGISTRY = "ai-sandbox/academic-rag-model/docs/trackers/subproject_registry.json"
HUB_CONFIG = "ai-sandbox/academic-hub/hub_config.json"
SEED = Path(__file__).resolve().parents[1] / "tests/core/env/seed_hub_config.json"


def check(monorepo_root: Path) -> tuple[list[str], list[str]]:
    """Return findings and skipped inputs for the selected checkout."""
    findings: list[str] = []
    skipped: list[str] = []
    registry_path = monorepo_root / REGISTRY
    if not registry_path.exists():
        skipped.append(REGISTRY)
    else:
        try:
            registry = load_registry(registry_path, monorepo_root)
            findings.extend(f"Missing registry target: {path}" for path in
                            missing_monorepo_targets(registry, monorepo_root))
        except (RegistryError, SchemaError) as exc:
            findings.append(f"{REGISTRY}: {exc}")

    hub_path = monorepo_root / HUB_CONFIG
    if not hub_path.exists():
        skipped.append(HUB_CONFIG)
    else:
        live = load_vocabulary(hub_path)
        seed = load_vocabulary(SEED)
        if live is LEGACY_VOCABULARY:
            findings.append(f"{HUB_CONFIG}: could not load a valid vocabulary")
        elif seed is LEGACY_VOCABULARY:
            findings.append(f"{SEED}: could not load the seed vocabulary")
        else:
            for name, kind in seed.names.items():
                live_kind = live.kind_of(name)
                if live_kind != kind:
                    findings.append(f"{HUB_CONFIG}: {name} has kind {live_kind!r}, expected {kind!r}")
            if live.textbook_folders != seed.textbook_folders:
                findings.append(f"{HUB_CONFIG}: textbook_folders must match the seed {seed.textbook_folders!r}")
    return findings, skipped


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monorepo-root", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args(argv)
    findings, skipped = check(args.monorepo_root)
    for path in skipped:
        print(f"SKIPPED: {path} is absent")
    for finding in findings:
        print(f"FINDING: {finding}")
    if len(skipped) == 2:
        print("No private inputs checked.")
        return 1
    if findings:
        return 1
    print("No findings in the available private inputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
