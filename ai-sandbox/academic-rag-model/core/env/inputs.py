from pathlib import Path


def require_input(path: Path, what: str) -> Path:
    """Return an existing input path or exit with a CLI diagnostic."""
    if not path.exists():
        raise SystemExit(f"{what} not found: {path}. See the package README.")
    return path
