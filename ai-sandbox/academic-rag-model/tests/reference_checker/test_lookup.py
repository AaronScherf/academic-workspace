"""Batch lookup for agents: recorded registry answers only, no network."""
import ast
import json
import urllib.parse
from pathlib import Path

import pytest

from reference_checker import lookup
from tests.discovery.discover_journal_articles.test_reference_gate import DownRegistry, RecordedRegistry

KENYA = "Mobile money and household savings in Kenya"
CREDIT = "Working paper on informal credit"

CATALOG = [  # records the title searches can find
    {"doi": None, "title": CREDIT, "authors": ["Okafor"], "year": 2018},
    {"doi": "10.1234/found", "title": "Remittances and school enrolment", "authors": ["Nguyen", "Lee"], "year": 2016},
    # one work, three records: a working paper, a preprint and the published article
    {"doi": "10.3386/w999", "title": "Wealth shocks and local labour markets", "authors": ["Chodorow-Reich"], "year": 2019},
    {"doi": "10.2139/ssrn.999", "title": "Wealth shocks and local labour markets", "authors": ["Chodorow-Reich"], "year": 2019},
    {"doi": "10.1234/published", "title": "Wealth shocks and local labour markets", "authors": ["Chodorow-Reich"], "year": 2021},
]


class LookupRegistry(RecordedRegistry):
    """DOI answers from RecordedRegistry plus a title-search catalog."""

    def get(self, url):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if "api.crossref.org/works?" in url and "query.bibliographic" in query:
            title = query["query.bibliographic"][0].lower()
            items = [{"DOI": r["doi"], "title": [r["title"]], "author": [{"family": a} for a in r["authors"]],
                      "issued": {"date-parts": [[r["year"]]]}} for r in CATALOG if r["title"].lower() == title]
            return {"status": 200, "data": {"message": {"items": items}}}
        if "api.openalex.org/works?" in url and "search" in query:
            title = query["search"][0].lower()
            results = [{"doi": r["doi"] and "https://doi.org/" + r["doi"], "title": r["title"],
                        "publication_year": r["year"],
                        "authorships": [{"author": {"display_name": "A. " + a}} for a in r["authors"]]}
                       for r in CATALOG if r["title"].lower() == title]
            return {"status": 200, "data": {"results": results}}
        return super().get(url)


def item(**fields):
    base = {"title": KENYA, "authors": ["Ada Smith"], "year": 2020}
    base.update(fields)
    return base


def status_of(entry, client=None):
    return lookup.lookup_items([entry], client or LookupRegistry())[0]


def test_doi_that_matches_is_verified():
    result = status_of(item(doi="10.1234/a"))
    assert (result.status, result.doi) == ("VERIFIED", "10.1234/a")


def test_doi_of_another_work_is_a_defect():
    result = status_of(item(doi="10.1234/b"))
    assert result.status == "DEFECT" and "Rainfall shocks and conflict" in result.registry_title


def test_unregistered_doi_is_a_defect():
    assert status_of(item(doi="10.1234/zz")).status == "DEFECT"


def test_no_doi_but_a_matching_registry_record_is_verified_without_a_doi():
    result = status_of({"title": CREDIT, "authors": ["Chidi Okafor"], "year": 2018})
    assert (result.status, result.doi) == ("VERIFIED_NO_DOI", None)


def test_a_registry_record_with_a_doi_fills_the_doi_in():
    result = status_of({"title": "Remittances and school enrolment", "authors": ["Lee, B."], "year": 2016})
    assert (result.status, result.doi) == ("VERIFIED", "10.1234/found")


def test_same_title_by_different_authors_is_not_verified():
    result = status_of({"title": CREDIT, "authors": ["Pat Jones"], "year": 2018})
    assert result.status == "FLAGGED" and "authors" in result.reason


def test_same_title_in_a_distant_year_is_not_verified():
    assert status_of({"title": CREDIT, "authors": ["Chidi Okafor"], "year": 2005}).status == "FLAGGED"


def test_not_found_with_retrieval_evidence_is_a_gray_candidate():
    result = status_of({"title": "A programme evaluation nobody indexed", "authors": ["Ng"], "year": 2021,
                        "url": "https://example.org/report.pdf", "where_found": "NGO site, fetched PDF"})
    assert result.status == "GRAY_CANDIDATE"


def test_not_found_without_retrieval_evidence_is_flagged():
    result = status_of({"title": "A journal article from memory", "authors": ["Ng"], "year": 2021})
    assert result.status == "FLAGGED" and "not found" in result.reason


def test_missing_title_is_flagged():
    assert status_of({"authors": ["Ng"], "year": 2021}).reason.startswith("no title")


def test_registry_down_flags_rather_than_drops_or_verifies():
    result = status_of(item(doi="10.1234/a"), DownRegistry())
    assert result.status == "FLAGGED"
    result = status_of({"title": CREDIT, "authors": ["Okafor"], "year": 2018}, DownRegistry())
    assert result.status == "FLAGGED" and "unavailable" in result.reason


def test_every_input_item_comes_back_in_order():
    items = [item(doi="10.1234/a"), item(doi="10.1234/b"), {"authors": ["x"]}]
    assert [r.index for r in lookup.lookup_items(items, LookupRegistry())] == [0, 1, 2]


def test_empty_list_gives_empty_results():
    assert lookup.lookup_items([], LookupRegistry()) == []


def test_lookup_imports_nothing_from_review_or_pre_push():
    tree = ast.parse(Path(lookup.__file__).read_text(encoding="utf-8"))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not any(name.endswith(("review", "pre_push")) for name in imported), imported


# --- CLI, report and run log ---------------------------------------------------------------------------------------

def _run_cli(tmp_path, items, *extra, monkeypatch=None):
    path = tmp_path / "items.json"
    path.write_text(json.dumps(items) if not isinstance(items, str) else items, encoding="utf-8")
    return lookup.main([str(path), "--cache", str(tmp_path / "cache"), *extra])


@pytest.fixture(autouse=False)
def registry(monkeypatch):
    monkeypatch.setattr(lookup, "RegistryClient", lambda *args, **kwargs: LookupRegistry())


def test_markdown_report_has_the_scope_line_and_counts(tmp_path, registry, capsys):
    assert _run_cli(tmp_path, [item(doi="10.1234/a"), item(doi="10.1234/b")]) == 0
    out = capsys.readouterr().out
    assert "Scope: identity only" in out and "Paper descriptions and claim support were not checked" in out
    assert "Counts: DEFECT 1, VERIFIED 1" in out


def test_json_report_lists_every_item(tmp_path, registry, capsys):
    _run_cli(tmp_path, {"items": [item(doi="10.1234/a"), {"authors": ["x"]}]}, "--format", "json")
    report = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in report["results"]] == ["VERIFIED", "FLAGGED"]
    assert "claim support were not checked" in report["scope"]


@pytest.mark.parametrize("text", ["not json", '{"no": "items"}', '"a string"'])
def test_unreadable_input_exits_2_with_a_message(tmp_path, registry, capsys, text):
    assert _run_cli(tmp_path, text) == 2
    assert "cannot read" in capsys.readouterr().err


def test_missing_file_exits_2(tmp_path, capsys):
    assert lookup.main([str(tmp_path / "nope.json")]) == 2


def test_run_log_gets_one_line_per_run(tmp_path, registry):
    _run_cli(tmp_path, [item(doi="10.1234/a")])
    _run_cli(tmp_path, [item(doi="10.1234/a"), item(doi="10.1234/b")])
    lines = (tmp_path / "cache" / "lookup_runs.jsonl").read_text(encoding="utf-8").splitlines()
    first, second = map(json.loads, lines)
    assert (first["items"], first["counts"]) == (1, {"VERIFIED": 1})
    assert second["counts"] == {"VERIFIED": 1, "DEFECT": 1} and "seconds" in second


def test_exit_code_reflects_findings_only_when_asked(tmp_path, registry):
    assert _run_cli(tmp_path, [item(doi="10.1234/b")]) == 0
    assert _run_cli(tmp_path, [item(doi="10.1234/b")], "--exit-nonzero-on-findings") == 1
    assert _run_cli(tmp_path, [item(doi="10.1234/a")], "--exit-nonzero-on-findings") == 0


def test_a_work_with_several_same_title_records_matches_the_one_in_the_cited_year():
    result = status_of({"title": "Wealth shocks and local labour markets", "authors": ["Gabriel Chodorow-Reich"],
                        "year": 2021})
    assert (result.status, result.doi) == ("VERIFIED", "10.1234/published")


def test_each_cited_year_finds_its_own_record():
    result = status_of({"title": "Wealth shocks and local labour markets", "authors": ["Gabriel Chodorow-Reich"],
                        "year": 2019})
    assert result.status == "VERIFIED" and result.doi in ("10.3386/w999", "10.2139/ssrn.999")


def test_no_record_in_the_cited_year_range_is_flagged_for_the_year():
    result = status_of({"title": "Wealth shocks and local labour markets", "authors": ["Gabriel Chodorow-Reich"],
                        "year": 2010})
    assert result.status == "FLAGGED" and "dated" in result.reason
