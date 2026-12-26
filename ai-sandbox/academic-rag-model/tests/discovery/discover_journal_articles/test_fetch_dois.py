import argparse
import socket
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import pytest

from discovery.discover_journal_articles.access import AccessResult
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.fetch_dois import _clean_doi, parse_doi_text, run
from discovery.discover_journal_articles.manifest import load_manifest, manifest_path, record_outcome, save_manifest


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    """Fails any test that tries to reach the network, even where the code swallows the error."""
    attempts = []

    def refuse(*args, **kwargs):
        attempts.append(args)
        raise OSError("network blocked in tests")

    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    yield
    assert not attempts, f"live network call attempted: {attempts}"


class UnknownRegistry:
    """A registry that holds no DOI."""

    def get(self, url):
        return {"status": 404, "data": None}


class OneRecordRegistry:
    def get(self, url):
        if "doiRA" in url:
            return {"status": 200, "data": [{"RA": "Crossref"}]}
        return {"status": 200, "data": {"message": {
            "title": ["A Registry Only Paper"], "author": [{"family": "Smith", "given": "Ada"}],
            "issued": {"date-parts": [[2020]]}, "DOI": "10.1234/zz"}}}


def _args(tmp, **overrides):
    defaults = dict(
        doi=[], doi_file=None, folder=None, dry_run=False, time_budget_seconds=None,
        articles_dir=tmp, mailto="me@example.com", core_api_key=None,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def _work(doi, idx=None, is_oa=True):
    idx = idx or zlib.crc32(doi.lower().encode())  # one OpenAlex id per DOI
    return Work(
        openalex_id=f"W{idx}", doi=doi.lower(), title=f"Paper {idx}", authors=["A"], year=2024,
        abstract=None, concepts=["Economics"], is_oa=is_oa,
    )


class TestParsing(unittest.TestCase):
    def test_parentheses_and_colons_survive(self):
        for doi in ("10.1016/s0167-6296(98)00039-3", "10.1093/acprof:oso/9780199534081.003.0015"):
            self.assertEqual(_clean_doi(doi), doi)

    def test_prefixes_and_trailing_punctuation(self):
        self.assertEqual(_clean_doi("doi:10.1257/aer.p20151016."), "10.1257/aer.p20151016")
        self.assertEqual(_clean_doi("https://doi.org/10.1257/aer.p20151016,"), "10.1257/aer.p20151016")
        self.assertEqual(_clean_doi("http://dx.doi.org/10.1/x.y"), None)  # too-short registrant is not a DOI

    def test_unbalanced_closing_parenthesis_is_stripped(self):
        self.assertEqual(_clean_doi("10.1234/abc.def)"), "10.1234/abc.def")

    def test_not_a_doi(self):
        self.assertIsNone(_clean_doi("Smith 2020"))

    def test_file_text_comments_blanks_crlf_and_duplicates(self):
        text = "# header\r\n\r\n10.1257/pandp.20251021  # Brown et al. [RQ1, P1]\r\n10.1257/PANDP.20251021\r\nnot a doi\r\n"
        entries, rejected = parse_doi_text(text)
        self.assertEqual(entries, [("10.1257/pandp.20251021", "Brown et al. [RQ1, P1]")])
        self.assertEqual(rejected, ["not a doi"])


class TestRun(unittest.TestCase):
    @patch("discovery.discover_journal_articles.fetch_dois.make_client", return_value=UnknownRegistry())
    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    @patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi")
    def test_fetched_needs_manual_and_not_in_openalex(self, mock_resolve, mock_access, _client):
        works = {"10.1234/a": _work("10.1234/a", 1), "10.1234/b": _work("10.1234/b", 2)}
        mock_resolve.side_effect = lambda doi, mailto: works.get(doi)
        mock_access.side_effect = [
            AccessResult(status="fetched", content=b"%PDF-1.4", tier="unpaywall"),
            AccessResult(status="needs_manual"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            results = run(_args(tmp, doi=["10.1234/a", "10.1234/b", "10.1234/zzzz"], folder="Novelty Check"))
            outcomes = {r["doi"]: r["outcome"] for r in results}
            self.assertEqual(outcomes, {"10.1234/a": "fetched", "10.1234/b": "needs_manual", "10.1234/zzzz": "not_in_openalex"})

            folder = Path(tmp) / "novelty-check"
            self.assertEqual(len(list(folder.glob("*.pdf"))), 1)
            self.assertEqual(len(list(folder.glob("*.meta.json"))), 1)

            manifest = load_manifest(manifest_path(tmp))
            self.assertEqual(manifest["10.1234/a"]["status"], "fetched")
            self.assertEqual(manifest["10.1234/b"]["status"], "needs_manual")
            self.assertNotIn("10.1234/zzzz", manifest)  # no fake entry for an unknown DOI

            self.assertIn("10.1234/b", (Path(tmp) / "needs_manual_downloads.md").read_text(encoding="utf-8"))
            self.assertIn("not_in_openalex", (Path(tmp) / ".discovery" / "doi_fetch_report.md").read_text(encoding="utf-8"))

    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    @patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi")
    def test_already_fetched_skipped_but_needs_manual_retried(self, mock_resolve, mock_access):
        mock_resolve.return_value = _work("10.1234/b", 2)
        mock_access.return_value = AccessResult(status="fetched", content=b"%PDF-1.4", tier="core")
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {}
            record_outcome(manifest, "10.1234/a", "fetched", folder="economics")
            record_outcome(manifest, "10.1234/b", "needs_manual", folder="economics")
            save_manifest(manifest_path(tmp), manifest)

            results = run(_args(tmp, doi=["10.1234/a", "10.1234/B"]))
            self.assertEqual([r["outcome"] for r in results], ["already_seen", "fetched"])
            mock_resolve.assert_called_once()  # no network lookup for the DOI already on disk
            self.assertEqual(load_manifest(manifest_path(tmp))["10.1234/b"]["status"], "fetched")

    @patch("discovery.discover_journal_articles.acquire.resolve_full_text")
    @patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi")
    def test_dry_run_downloads_and_writes_nothing(self, mock_resolve, mock_access):
        mock_resolve.return_value = _work("10.1234/a", 1, is_oa=False)
        with tempfile.TemporaryDirectory() as tmp:
            results = run(_args(tmp, doi=["10.1234/a"], dry_run=True))
            self.assertEqual(results[0]["outcome"], "would_try")
            self.assertEqual(results[0]["tier"], "no_open_access_listed")
            mock_access.assert_not_called()
            self.assertEqual(list(Path(tmp).rglob("*")), [])

    @patch("discovery.discover_journal_articles.fetch_dois.make_client", return_value=UnknownRegistry())
    @patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi")
    def test_doi_file_and_rejected_lines_reported(self, mock_resolve, _client):
        mock_resolve.return_value = None
        with tempfile.TemporaryDirectory() as tmp:
            doi_file = Path(tmp) / "list.txt"
            doi_file.write_text("10.1234/a  # first\nnonsense\n", encoding="utf-8")
            results = run(_args(tmp, doi_file=str(doi_file)))
            self.assertEqual({r["outcome"] for r in results}, {"not_in_openalex", "not_a_doi"})


if __name__ == "__main__":
    unittest.main()


# --- --check-references -----------------------------------------------------------------------------------------

from discovery.discover_journal_articles.fetch_dois import render_report
from reference_checker import review as ledger
from tests.discovery.discover_journal_articles.test_reference_gate import DownRegistry, RecordedRegistry

GATE_CLIENT = "discovery.discover_journal_articles.fetch_dois.make_client"
RIGHT = "Smith (2020). Mobile money and household savings in Kenya."

MIXED_LIST = "\n".join([
    f"10.1234/a  # {RIGHT}",                                           # label names the registered work
    f"10.1234/b  # {RIGHT}",                                           # label names a different paper
    "10.1234/c  # Smith (2019)",                                      # authors and year only
    "10.1234/zz",                                                     # bare, unregistered
    "10.1234/a2",                                                     # bare
]) + "\n"


def _doi_file(tmp_path, text):
    path = tmp_path / "dois.txt"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _run_with_mocks(tmp_path, text, client=None, access_result=None, **overrides):
    articles = tmp_path / "articles"
    articles.mkdir(exist_ok=True)
    with patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi",
               side_effect=lambda doi, mailto: _work(doi)) as resolve, \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text",
               return_value=access_result or AccessResult(status="fetched", content=b"%PDF-1.4", tier="unpaywall")
               ) as access, \
         patch(GATE_CLIENT, return_value=client or RecordedRegistry()):
        results = run(_args(str(articles), doi_file=_doi_file(tmp_path, text), folder="Check", **overrides))
    return results, articles, resolve, access


def test_flag_off_results_and_report_are_unchanged(tmp_path):
    text = "10.1234/a  # Smith (2019)\n10.1234/b\n10.1234/c  # Smith (2020). A full title.\n"
    results, articles, _, access = _run_with_mocks(tmp_path, text)
    assert results == [
        {"doi": "10.1234/a", "label": "Smith (2019)", "outcome": "fetched", "tier": "unpaywall", "folder": "check"},
        {"doi": "10.1234/b", "label": "", "outcome": "fetched", "tier": "unpaywall", "folder": "check"},
        {"doi": "10.1234/c", "label": "Smith (2020). A full title.", "outcome": "fetched", "tier": "unpaywall",
         "folder": "check"},
    ]
    assert render_report(results) == (
        "# DOI fetch report\n\n| DOI | Label | Outcome | Tier | Folder |\n|---|---|---|---|---|\n"
        "| `10.1234/a` | Smith (2019) | fetched | unpaywall | check |\n"
        "| `10.1234/b` |  | fetched | unpaywall | check |\n"
        "| `10.1234/c` | Smith (2020). A full title. | fetched | unpaywall | check |\n\nTotals: fetched 3\n")
    assert not (articles / ".discovery" / "reference_check.md").exists()
    assert access.call_count == 3


def test_flag_on_fetches_only_confirmed_and_holds_the_rest(tmp_path):
    results, articles, resolve, access = _run_with_mocks(tmp_path, MIXED_LIST, check_references=True)
    outcomes = {r["doi"]: (r["outcome"], r["tier"], r.get("checked", False)) for r in results}
    assert outcomes == {
        "10.1234/a": ("fetched", "unpaywall", True),
        "10.1234/b": ("reference_defect", "WRONG_WORK", False),
        "10.1234/c": ("reference_held", "TITLE_MISSING", False),
        "10.1234/zz": ("reference_held", None, False),
        "10.1234/a2": ("reference_held", None, False),
    }
    assert access.call_count == 1 and resolve.call_count == 1  # nothing else was looked up or downloaded
    assert list(load_manifest(manifest_path(articles))) == ["10.1234/a"]
    by_doi = {r["doi"]: r for r in results}
    assert by_doi["10.1234/b"]["detail"].endswith("Rainfall shocks and conflict")
    assert "no title" in by_doi["10.1234/c"]["detail"]
    assert by_doi["10.1234/zz"]["detail"] == "no citation text: name the work"


def test_reference_check_file_lists_every_held_doi_and_raise_reads_it(tmp_path):
    results, articles, _, _ = _run_with_mocks(tmp_path, MIXED_LIST, check_references=True)
    path = articles / ".discovery" / "reference_check.md"
    listed = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("- ")]
    assert [line.rsplit("https://doi.org/", 1)[1] for line in listed] == ["10.1234/b", "10.1234/c", "10.1234/zz",
                                                                          "10.1234/a2"]
    store = tmp_path / "store"
    ledger.raise_items([path], RecordedRegistry(), store=store, repo_root=tmp_path, strict=True)
    flagged = {entry["doi"] for entry in ledger.load_defects(store)} | {item.doi for item in ledger.load_review(store)}
    assert flagged == {"10.1234/b", "10.1234/c", "10.1234/zz", "10.1234/a2"}


def test_dry_run_with_flag_checks_and_writes_nothing(tmp_path):
    results, articles, _, access = _run_with_mocks(tmp_path, MIXED_LIST, check_references=True, dry_run=True)
    assert {r["doi"]: r["outcome"] for r in results}["10.1234/b"] == "reference_defect"
    assert {r["doi"]: r["outcome"] for r in results}["10.1234/a"] == "would_try"
    assert access.call_count == 0
    assert list(articles.rglob("*")) == []


def test_first_label_of_a_duplicate_doi_is_judged(tmp_path):
    text = f"10.1234/b  # {RIGHT}\n10.1234/b  # Jones (2018). Rainfall shocks and conflict.\n"
    results, _, _, access = _run_with_mocks(tmp_path, text, check_references=True)
    assert [r["outcome"] for r in results] == ["reference_defect"] and access.call_count == 0


def test_registry_down_holds_everything(tmp_path):
    results, articles, _, access = _run_with_mocks(tmp_path, f"10.1234/a  # {RIGHT}\n", client=DownRegistry(),
                                                   check_references=True)
    assert [r["outcome"] for r in results] == ["reference_held"] and access.call_count == 0
    assert not (articles / ".discovery" / "seen.json").exists()


def test_report_gains_checked_and_detail_columns_only_with_the_flag(tmp_path):
    results, _, _, _ = _run_with_mocks(tmp_path, MIXED_LIST, check_references=True)
    on = render_report(results, check_references=True)
    assert "| Checked | Detail |" in on and "reference_defect" in on
    assert "Detail" not in render_report(results)


def test_run_continues_after_one_doi_fails_its_check(tmp_path, monkeypatch):
    from discovery.discover_journal_articles import reference_gate

    real_check = reference_gate.check

    def flaky(row, client):
        if row["identifier"] == "10.1234/b":
            raise RuntimeError("unexpected")
        return real_check(row, client)

    monkeypatch.setattr(reference_gate, "check", flaky)
    text = f"10.1234/b  # {RIGHT}\n10.1234/a  # {RIGHT}\n"
    results, articles, _, _ = _run_with_mocks(tmp_path, text, check_references=True)
    assert {r["doi"]: r["outcome"] for r in results} == {"10.1234/b": "reference_held", "10.1234/a": "fetched"}
    held = (articles / ".discovery" / "reference_check.md").read_text(encoding="utf-8")
    assert "10.1234/b" in held and "10.1234/a" not in held


def test_report_footer_ignores_a_check_file_left_by_an_earlier_run(tmp_path, monkeypatch, capsys):
    from discovery.discover_journal_articles import fetch_dois

    articles = tmp_path / "articles"
    (articles / ".discovery").mkdir(parents=True)
    (articles / ".discovery" / "reference_check.md").write_text("- stale https://doi.org/10.1234/old\n",
                                                                 encoding="utf-8")
    monkeypatch.setenv("OPENALEX_CONTACT_EMAIL", "someone@example.com")
    monkeypatch.setattr("sys.argv", ["fetch_dois", "--doi", "10.1234/a", "--dry-run", "--articles-dir",
                                     str(articles)])
    with patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi",
               side_effect=lambda doi, mailto: _work(doi)), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text",
               return_value=AccessResult(status="fetched", content=b"%PDF-1.4", tier="unpaywall")):
        fetch_dois.main()
    assert "reference_check.md" not in capsys.readouterr().out


@pytest.mark.parametrize("access_result,status", [
    (AccessResult(status="needs_manual"), "needs_manual"),
    (AccessResult(status="fetched", content=b"%PDF-1.4", tier="unpaywall"), "fetched")])
def test_the_caveat_stays_on_the_manifest_entry(tmp_path, access_result, status):
    from tests.discovery.discover_journal_articles.test_reference_gate import NoYearRegistry
    _, articles, _, _ = _run_with_mocks(
        tmp_path, "10.1234/a  # Smith (2020). Mobile money and household savings in Kenya.\n",
        client=NoYearRegistry(), access_result=access_result, check_references=True)
    entry = load_manifest(manifest_path(articles))["10.1234/a"]
    assert entry["status"] == status and "no publication year" in entry["reference_check_note"]


# --- DOIs OpenAlex does not know, and the shared acquire step ----------------------------------------------------


def _run_unknown(tmp_path, registry, access_result, **overrides):
    with patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi", return_value=None), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text", return_value=access_result) as access, \
         patch("discovery.discover_journal_articles.acquire.load_topic_index", side_effect=OSError("no index")), \
         patch(GATE_CLIENT, return_value=registry):
        results = run(_args(str(tmp_path), doi=["10.1234/zz"], **overrides))
    return results, access


def test_fetch_dois_unknown_to_openalex_is_recorded_not_dropped(tmp_path):
    results, access = _run_unknown(tmp_path, OneRecordRegistry(), AccessResult(status="needs_manual", reason="http_403"))
    assert (results[0]["outcome"], results[0]["reason"]) == ("needs_manual", "not_in_openalex")
    assert results[0]["folder"] == "misc"  # no topic index in this folder
    entry = load_manifest(manifest_path(tmp_path))["10.1234/zz"]
    assert entry["status"] == "needs_manual" and entry["failure_reason"] == "http_403"
    assert entry["candidate"]["source"] == "crossref_registry"
    assert (entry["title"], entry["authors"], entry["year"]) == ("A Registry Only Paper", ["Smith"], 2020)
    assert access.call_args.kwargs["untrusted_urls"] is True


def test_registry_paper_is_fetched_into_the_named_folder(tmp_path):
    results, _ = _run_unknown(tmp_path, OneRecordRegistry(),
                              AccessResult(status="fetched", content=b"%PDF-1.4", tier="core"),
                              folder="Check", project="abca")
    assert (results[0]["outcome"], results[0]["tier"], results[0]["folder"]) == ("fetched", "core", "check")
    assert len(list((tmp_path / "check").glob("*.pdf"))) == 1
    assert load_manifest(manifest_path(tmp_path))["10.1234/zz"]["projects"] == ["abca"]


def test_dry_run_of_a_registry_only_doi_writes_nothing(tmp_path):
    results, access = _run_unknown(tmp_path, OneRecordRegistry(), None, dry_run=True)
    assert (results[0]["outcome"], results[0]["reason"]) == ("would_try", "not_in_openalex")
    assert access.call_count == 0 and list(tmp_path.rglob("*")) == []


def test_a_cut_off_download_leaves_the_entry_relevant(tmp_path):
    results, _ = _run_unknown(tmp_path, OneRecordRegistry(), AccessResult(status="needs_manual", cut_off=True))
    assert results[0]["outcome"] == "not_attempted_time_budget"
    assert load_manifest(manifest_path(tmp_path))["10.1234/zz"]["status"] == "relevant"


def test_a_paper_already_on_disk_under_another_key_is_not_refetched(tmp_path):
    save_manifest(manifest_path(tmp_path), {"W1": {"status": "fetched", "folder": "economics",
                                                    "identifiers": ["10.1234/a"]}})
    with patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi",
               return_value=_work("10.1234/a")), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text") as access:
        results = run(_args(str(tmp_path), doi=["10.1234/a"]))
    assert (results[0]["outcome"], results[0]["folder"]) == ("already_seen", "economics")
    access.assert_not_called()


# --- an OpenAlex outage must not damage what is already recorded -------------------------------------------------


@pytest.mark.parametrize("status", ["needs_manual", "relevant", "proposed"])
def test_registry_fallback_keeps_the_existing_entry_and_retries_it(tmp_path, status, capsys):
    candidate = {"title": "Good title", "authors": ["Ada Smith"], "year": 2019, "abstract": "An abstract",
                 "doi": "10.1234/zz", "openalex_id": "https://openalex.org/W5", "source": "openalex",
                 "oa_url": "https://example.org/a.pdf", "arxiv_id": "1901.00001"}
    save_manifest(manifest_path(tmp_path), {"10.1234/zz": {
        "status": status, "folder": "reviewed", "title": "Good title", "authors": ["Ada Smith"], "year": 2019,
        "doi_url": "https://issuer.org/listed", "access_note": "library", "relevance_score": 0.8,
        "projects": ["one"], "candidate": candidate}})

    results, access = _run_unknown(tmp_path, OneRecordRegistry(),
                                   AccessResult(status="needs_manual", reason="http_403"), project="two")

    assert (results[0]["outcome"], results[0]["folder"]) == ("needs_manual", "reviewed")
    tried = access.call_args.args[0]
    assert (tried.oa_url, tried.arxiv_id, tried.source) == ("https://example.org/a.pdf", "1901.00001", "openalex")
    assert access.call_args.kwargs["untrusted_urls"] is False
    entry = load_manifest(manifest_path(tmp_path))["10.1234/zz"]
    kept = entry["candidate"]
    assert (kept["abstract"], kept["year"], kept["source"]) == ("An abstract", 2019, "openalex")
    assert (entry["title"], entry["authors"], entry["year"]) == ("Good title", ["Ada Smith"], 2019)
    assert (entry["doi_url"], entry["access_note"]) == ("https://issuer.org/listed", "library")
    assert entry["relevance_score"] == 0.8 and entry["projects"] == ["one", "two"]
    assert "OpenAlex returned no record (unknown or unavailable)" in capsys.readouterr().out


def test_registry_fallback_with_a_folder_flag_moves_the_existing_entry(tmp_path):
    save_manifest(manifest_path(tmp_path), {"10.1234/zz": {"status": "needs_manual", "folder": "reviewed",
                                                           "title": "Good title"}})
    results, _ = _run_unknown(tmp_path, OneRecordRegistry(), AccessResult(status="needs_manual"), folder="Check")
    assert results[0]["folder"] == "check"
    assert load_manifest(manifest_path(tmp_path))["10.1234/zz"]["title"] == "Good title"


def test_the_topic_index_and_model_load_once_per_run(tmp_path):
    with patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi", return_value=None), \
         patch("discovery.discover_journal_articles.acquire.resolve_full_text",
               return_value=AccessResult(status="needs_manual")), \
         patch("discovery.discover_journal_articles.acquire.load_topic_index") as index, \
         patch("discovery.discover_journal_articles.acquire.load_relevance_model") as model, \
         patch("discovery.discover_journal_articles.topic_match.nearest_topic", return_value=("topic", 0.9)), \
         patch(GATE_CLIENT, return_value=OneRecordRegistry()):
        results = run(_args(str(tmp_path), doi=["10.1234/x", "10.1234/y", "10.1234/z"]))
    assert [r["folder"] for r in results] == ["topic"] * 3
    assert index.call_count == 1 and model.call_count == 1


def test_a_doi_openalex_knows_keeps_the_listed_url_and_access_note(tmp_path):
    save_manifest(manifest_path(tmp_path), {"10.1234/a": {
        "status": "needs_manual", "folder": "reports", "title": "Listed", "doi_url": "https://issuer.org/a",
        "url": "https://issuer.org/a", "access_note": "library", "failure_reason": "paywall"}})
    for result, status in ((AccessResult(status="needs_manual"), "needs_manual"),
                           (AccessResult(status="fetched", content=b"%PDF-1.4", tier="core"), "fetched")):
        with patch("discovery.discover_journal_articles.fetch_dois.resolve_work_by_doi",
                   return_value=_work("10.1234/a", 7)), \
             patch("discovery.discover_journal_articles.acquire.resolve_full_text", return_value=result):
            run(_args(str(tmp_path), doi=["10.1234/a"]))
        entry = load_manifest(manifest_path(tmp_path))["10.1234/a"]
        assert (entry["status"], entry["url"], entry["access_note"]) == (status, "https://issuer.org/a", "library")
        assert (entry["title"], entry["doi_url"]) == ("Paper 7", "https://doi.org/10.1234/a")
        assert "failure_reason" not in entry
