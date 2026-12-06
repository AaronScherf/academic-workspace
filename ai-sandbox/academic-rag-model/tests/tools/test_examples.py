from pathlib import Path
from shutil import copytree

import yaml
from pypdf import PdfReader

from git_fixture import make_repo

from resume_manager import schema
from tools import guard_privacy


PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parents[1]
EXAMPLES = ROOT / "examples"
HUB = EXAMPLES / "academic-hub"
PROJECTS = EXAMPLES / "research" / "independent-research" / "projects"


def test_hub_config_matches_the_seed():
    seed = PROJECT / "tests" / "core" / "env" / "seed_hub_config.json"
    assert (HUB / "hub_config.json").read_bytes() == seed.read_bytes()


def test_resume_example_validates():
    path = PROJECTS / "resume-manager" / "resume_master.yaml"
    resume = yaml.safe_load(path.read_text(encoding="utf-8"))
    contact = resume["contact"]
    assert all(isinstance(contact[field], str) and contact[field] for field in schema.CONTACT_REQUIRED)
    assert contact["email"].endswith("@" + "example.com")

    for section, required, list_fields in (
        ("work_experience", schema.WORK_EXPERIENCE_REQUIRED, schema.WORK_EXPERIENCE_LIST_FIELDS),
        ("education", schema.EDUCATION_REQUIRED, ()),
        ("awards", schema.AWARDS_REQUIRED, ()),
        ("publications", schema.PUBLICATIONS_REQUIRED, ()),
        ("skills", schema.SKILLS_REQUIRED, schema.SKILLS_LIST_FIELDS),
    ):
        entries = resume[section]
        assert isinstance(entries, list)
        for entry in entries:
            assert all(isinstance(entry[field], str) and entry[field] for field in required)
            for field in list_fields:
                assert isinstance(entry[field], list) and entry[field]
                assert all(isinstance(item, str) and item for item in entry[field])
        if section in {"work_experience", "education"}:
            assert entries
            assert len({entry["id"] for entry in entries}) == len(entries)


def test_sample_pdf_has_one_page_and_text():
    path = HUB / "academic_resources" / "garden_design" / "lecture_notes" / "raised_beds.pdf"
    document = PdfReader(path)
    assert len(document.pages) == 1
    assert "Raised Garden Beds" in document.pages[0].extract_text()


def test_one_template_per_kind():
    assert {
        path.parent.name: yaml.safe_load(path.read_text(encoding="utf-8"))["kind"]
        for path in (PROJECTS / "templates").glob("*/project.yaml")
    } == {"study": "study", "evidence": "evidence"}


def test_examples_pass_the_privacy_scan(tmp_path):
    # Use a scratch root so the result does not depend on the owner's Git config.
    repo = make_repo(tmp_path / "repo")
    examples = repo / "examples"
    copytree(EXAMPLES, examples)
    paths = [
        path.relative_to(repo).as_posix()
        for path in examples.rglob("*")
        if path.is_file()
    ]
    assert guard_privacy.check_files(repo, paths) == []
