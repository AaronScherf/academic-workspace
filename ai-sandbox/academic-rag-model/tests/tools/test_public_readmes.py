from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

from tools.public_repo.listing import ALLOWLIST, published

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parents[1]
LINK = re.compile(r'\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+"[^"]*")?\s*\)')
PRIVATE_PREFIXES = (
    "ai-sandbox/academic-rag-model/docs/",
    "ai-sandbox/academic-hub/",
    "ai-sandbox/academic-network/",
    "ai-sandbox/research/",
    "ai-sandbox/personal-website/",
    "ai-sandbox/trading/",
    "ai-sandbox/virtual-reality/",
    "ai-sandbox/.obsidian/",
)


def test_layout_packages_have_dated_status_and_requirements():
    overview = (PROJECT / "README.md").read_text(encoding="utf-8")
    layout = overview.split("## Repository layout\n", 1)[1].split("\n## ", 1)[0]
    packages = re.findall(r"\(([^)]+/README\.md)\)", layout)
    assert "pipelines/postprocess_notes/README.md" in packages
    for package in packages:
        text = (PROJECT / package).read_text(encoding="utf-8")
        assert re.search(r"^## Status\n\n\d{4}-\d{2}-\d{2}\.", text, re.MULTILINE), package
        assert "## Requirements\n" in text, package


def test_published_readme_links_resolve_to_published_paths():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
    selected = set(published(tracked, ALLOWLIST.read_text(encoding="utf-8")))
    selected_dirs = {
        parent.as_posix()
        for path in selected
        for parent in Path(path).parents
    }
    for path in sorted(selected):
        if Path(path).name.lower() != "readme.md":
            continue
        readme = ROOT / path
        for bracketed, plain in LINK.findall(readme.read_text(encoding="utf-8")):
            link = bracketed or plain
            url = urlsplit(link)
            if url.scheme or url.netloc:
                if url.hostname == "github.com":
                    assert not any(f"/{prefix}" in unquote(url.path) for prefix in PRIVATE_PREFIXES), (path, link)
                continue
            if not url.path:
                continue
            destination = (readme.parent / unquote(url.path)).resolve()
            assert destination.is_relative_to(ROOT), (path, link)
            relative = destination.relative_to(ROOT).as_posix()
            assert relative in selected or relative in selected_dirs, (path, link)
