import json
from unittest.mock import MagicMock, patch

import pytest

from discovery.discover_journal_articles.access import AccessResult
from discovery.discover_journal_articles.acquire import acquire
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.funnel import Funnel
from discovery.discover_journal_articles.identity import record_relevant
from discovery.discover_journal_articles.manifest import record_outcome
from discovery.discover_journal_articles.topic_match import TopicIndex

A = "discovery.discover_journal_articles.acquire"
PDF = AccessResult(status="fetched", content=b"%PDF-1.4", tier="open_access")


@pytest.fixture(autouse=True)
def _public_dns():
    with patch("discovery.discover_journal_articles.access.socket.getaddrinfo",
               return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
        yield


@pytest.fixture(autouse=True)
def topic_index():
    """No test reaches OpenAlex or downloads a model; by default the index is unavailable."""
    with patch(f"{A}.load_topic_index", side_effect=OSError("offline")) as load, \
            patch(f"{A}.load_relevance_model", return_value=_Model()):
        yield load


class _Vector(list):
    def tolist(self):
        return list(self)


class _Model:
    def encode(self, text, normalize_embeddings=True):
        return _Vector([float("annual" in text.lower()), float("crop" in text.lower())])


def _index():
    return TopicIndex(names=["economics", "agricultural-science"], texts=["annual", "crop"], level="concept")


def _paper(n=1, **fields):
    return Candidate(**{"title": f"Paper {n}", "authors": ["Ada Smith"], "year": 2020, "doi": f"10.1/{n}",
                        "source": "openalex", "concepts": ["Economics"], **fields})


def _report(**fields):
    return Candidate(**{"title": "Annual evaluation", "kind": "report", "issuer": "IEG", "source": "file_import",
                        **fields})


def _acquire(tmp_path, manifest, result=PDF, keys=None, **kwargs):
    with patch(f"{A}.resolve_full_text", return_value=result) as access:
        counts = acquire(tmp_path, manifest, keys, "me@example.com", None, **kwargs)
    return counts, access


def test_acquire_fetches_relevant_entry_and_marks_fetched(tmp_path):
    manifest = {}
    key = record_relevant(manifest, _paper(), 0.8, "abstract", reference_check_note="no year")
    manifest[key]["projects"] = ["p"]
    funnel, zotero = Funnel("r", None), MagicMock()

    counts, _ = _acquire(tmp_path, manifest, funnel=funnel, zotero=zotero)

    pdf = tmp_path / "economics" / "10-1-1.pdf"
    assert counts == {"fetched": 1, "needs_manual": 0, "skipped_no_url": 0, "fetched_paths": [str(pdf)],
                      "fetched_tiers": ["open_access"],
                      "stopped_reason": None}
    assert pdf.read_bytes() == b"%PDF-1.4"
    entry = manifest[key]
    assert (entry["status"], entry["folder"], entry["title"], entry["year"]) == ("fetched", "economics", "Paper 1", 2020)
    assert (entry["doi_url"], entry["reference_check_note"], entry["relevance_score"]) == (
        "https://doi.org/10.1/1", "no year", 0.8)
    sidecar = (tmp_path / "economics" / "10-1-1.meta.json").read_text(encoding="utf-8")
    assert '"relevance_score": 0.8' in sidecar and "no year" in sidecar and '"p"' in sidecar
    assert funnel.record()["counts"] == {"openalex": {"fetch_attempted": 1, "fetched": 1}}
    candidate, path, folder = zotero.call_args.args
    assert (candidate.title, path, folder) == ("Paper 1", pdf, "economics")


def test_acquire_uses_the_folder_already_on_the_entry(tmp_path):
    manifest = {}
    key = record_relevant(manifest, _paper(), 0.8, "abstract")
    manifest[key]["folder"] = "chosen"
    _acquire(tmp_path, manifest)
    assert (tmp_path / "chosen" / "10-1-1.pdf").exists()


def test_acquire_leaves_other_statuses_alone(tmp_path):
    manifest = {}
    record_outcome(manifest, "10.1/done", "fetched", folder="x")
    record_outcome(manifest, "10.1/manual", "needs_manual", folder="x")
    before = {k: dict(v) for k, v in manifest.items()}

    counts, access = _acquire(tmp_path, manifest, keys=["10.1/done", "10.1/manual", "10.1/absent"])

    assert access.call_count == 0 and manifest == before and counts["fetched"] == 0


def test_acquire_takes_only_the_named_keys(tmp_path):
    manifest = {}
    first = record_relevant(manifest, _paper(1), 0.8, "abstract")
    second = record_relevant(manifest, _paper(2), 0.8, "abstract")
    _acquire(tmp_path, manifest, keys=[second])
    assert (manifest[first]["status"], manifest[second]["status"]) == ("relevant", "fetched")


def test_acquire_no_doi_report_with_url_is_attempted(tmp_path):
    manifest = {}
    key = record_relevant(manifest, _report(urls=["https://example.org/a.pdf"]), 0.8, "abstract")

    counts, access = _acquire(tmp_path, manifest)

    assert access.call_args.args[0].oa_url == "https://example.org/a.pdf"
    assert manifest[key]["candidate"]["oa_url"] is None
    assert counts["fetched"] == 1


def test_reports_with_one_title_do_not_overwrite_each_other(tmp_path):
    manifest = {}
    long_path = "https://example.org/" + "a" * 100
    for candidate in (_report(issuer_doc_id="D1"), _report(issuer_doc_id="D2"),
                      _report(issuer=None, urls=[long_path + "/1.pdf"]),
                      _report(issuer=None, urls=[long_path + "/2.pdf"])):
        record_relevant(manifest, candidate, 0.8, "abstract")
    counts, _ = _acquire(tmp_path, manifest, result=PDF)
    # the two with only a document number have no URL to try
    assert len(set(counts["fetched_paths"])) == 2
    from discovery.discover_journal_articles.topic_routing import pdf_filename
    names = {pdf_filename(Candidate.from_dict(e["candidate"])) for e in manifest.values()}
    assert len(names) == 4


def test_acquire_no_url_goes_to_needs_manual_without_network_call(tmp_path):
    manifest = {}
    key = record_relevant(manifest, _report(issuer_doc_id="D1"), 0.8, "abstract")
    funnel = Funnel("r", None)

    counts, access = _acquire(tmp_path, manifest, funnel=funnel)

    assert access.call_count == 0
    assert (counts["needs_manual"], counts["skipped_no_url"]) == (1, 1)
    assert (manifest[key]["status"], manifest[key]["failure_reason"]) == ("needs_manual", "no_file_offered")
    assert funnel.record()["counts"] == {"file_import": {"needs_manual": 1}}


def test_acquire_tries_arxiv_for_a_work_with_no_doi_or_url(tmp_path):
    manifest = {}
    record_relevant(manifest, _paper(doi=None, openalex_id="https://openalex.org/W1", arxiv_id="2401.1"),
                    0.8, "abstract")
    _, access = _acquire(tmp_path, manifest)
    assert access.call_count == 1


@pytest.mark.parametrize("reason", ["paywall", "no_open_access_copy", "link_dead", "no_file_offered"])
def test_failure_reason_recorded(tmp_path, reason):
    manifest = {}
    key = record_relevant(manifest, _paper(), 0.8, "abstract", reference_check_note="no year")

    counts, _ = _acquire(tmp_path, manifest, result=AccessResult(status="needs_manual", reason=reason))

    entry = manifest[key]
    assert counts["needs_manual"] == 1
    assert (entry["status"], entry["failure_reason"], entry["folder"]) == ("needs_manual", reason, "economics")
    assert (entry["title"], entry["authors"], entry["doi_url"], entry["reference_check_note"]) == (
        "Paper 1", ["Ada Smith"], "https://doi.org/10.1/1", "no year")


def test_acquire_stops_at_the_deadline_and_leaves_the_rest_relevant(tmp_path):
    manifest = {}
    first = record_relevant(manifest, _paper(1), 0.8, "abstract")
    second = record_relevant(manifest, _paper(2), 0.8, "abstract")
    with patch(f"{A}.time.monotonic", side_effect=[0.0, 100.0]):
        counts, _ = _acquire(tmp_path, manifest, deadline=50.0)
    assert counts["stopped_reason"] == "time_budget_exhausted"
    assert (manifest[first]["status"], manifest[second]["status"]) == ("fetched", "relevant")


def test_imported_urls_that_are_not_public_are_never_requested(tmp_path):
    manifest = {}
    key = record_relevant(manifest, _report(oa_url="file:///etc/passwd",
                                            urls=["http://localhost/a.pdf", "http://10.0.0.5/b.pdf"]),
                          0.8, "abstract")
    counts, access = _acquire(tmp_path, manifest)
    assert access.call_count == 0 and counts["skipped_no_url"] == 1
    assert (manifest[key]["status"], manifest[key]["failure_reason"]) == ("needs_manual", "no_file_offered")


def test_the_first_public_listing_url_is_tried_as_untrusted(tmp_path):
    manifest = {}
    record_relevant(manifest, _report(oa_url="http://127.0.0.1/a.pdf",
                                      urls=["file:///b.pdf", "https://example.org/c.pdf"]), 0.8, "abstract")
    _, access = _acquire(tmp_path, manifest)
    assert access.call_args.args[0].oa_url == "https://example.org/c.pdf"
    assert access.call_args.kwargs["untrusted_urls"] is True


def test_openalex_candidates_are_fetched_as_before(tmp_path):
    manifest = {}
    record_relevant(manifest, _paper(oa_url="http://10.0.0.5/a.pdf"), 0.8, "abstract")
    _, access = _acquire(tmp_path, manifest)
    assert access.call_args.args[0].oa_url == "http://10.0.0.5/a.pdf"
    assert access.call_args.kwargs["untrusted_urls"] is False


def test_an_unclassified_failure_records_no_reason(tmp_path):
    manifest = {}
    key = record_relevant(manifest, _paper(), 0.8, "abstract")
    _acquire(tmp_path, manifest, result=AccessResult(status="needs_manual"))
    assert manifest[key]["status"] == "needs_manual" and "failure_reason" not in manifest[key]


@pytest.mark.parametrize("papers", [1, 2])
def test_a_deadline_inside_one_papers_url_chain_leaves_it_relevant(tmp_path, papers):
    manifest = {}
    keys = [record_relevant(manifest, _paper(n), 0.8, "abstract") for n in range(1, papers + 1)]

    counts, access = _acquire(tmp_path, manifest, result=AccessResult(status="needs_manual", cut_off=True))

    assert access.call_count == 1 and counts["stopped_reason"] == "time_budget_exhausted"
    assert (counts["fetched"], counts["needs_manual"]) == (0, 0)
    assert [manifest[k]["status"] for k in keys] == ["relevant"] * papers


def _sidecar(folder):
    return json.loads(next(folder.glob("*.meta.json")).read_text(encoding="utf-8"))


def test_reports_go_to_the_nearest_topic_and_the_index_loads_once(tmp_path, topic_index):
    topic_index.side_effect = None
    topic_index.return_value = _index()
    manifest = {}
    keys = [record_relevant(manifest, _report(title=t, urls=[f"https://example.org/{n}.pdf"]), 0.8, "abstract")
            for n, t in enumerate(("Annual evaluation", "Crop survey"))]

    _acquire(tmp_path, manifest)

    assert [manifest[k]["folder"] for k in keys] == ["economics", "agricultural-science"]
    assert _sidecar(tmp_path / "agricultural-science")["topic_match_score"] == 1.0
    assert topic_index.call_count == 1


def test_openalex_papers_need_no_topic_index(tmp_path, topic_index):
    manifest = {}
    record_relevant(manifest, _paper(), 0.8, "abstract")
    _acquire(tmp_path, manifest)
    assert topic_index.call_count == 0
    assert "topic_match_score" not in _sidecar(tmp_path / "economics")


def test_an_unavailable_index_is_tried_once_and_uses_misc(tmp_path, topic_index, capsys):
    manifest = {}
    keys = [record_relevant(manifest, _report(issuer_doc_id=d), 0.8, "abstract") for d in ("D1", "D2")]
    _acquire(tmp_path, manifest)
    assert [manifest[k]["folder"] for k in keys] == ["misc", "misc"]
    assert topic_index.call_count == 1 and "WARNING" in capsys.readouterr().out


def test_a_paper_with_a_listed_project_folder_goes_there(tmp_path, topic_index):
    (tmp_path / ".discovery").mkdir()
    (tmp_path / ".discovery" / "project_folders.json").write_text('["evidence-map"]', encoding="utf-8")
    manifest = {}
    key = record_relevant(manifest, _paper(), 0.8, "abstract")
    manifest[key]["projects"] = ["other", "evidence-map"]
    _acquire(tmp_path, manifest)
    assert manifest[key]["folder"] == "evidence-map" and topic_index.call_count == 0


def test_acquire_records_the_file_name_and_a_status_change_keeps_it(tmp_path):
    from discovery.discover_journal_articles.identity import transition
    manifest = {}
    key = record_relevant(manifest, _report(urls=["http://www.example.org/r?utm_source=x"]), 0.8, "abstract")
    counts, _ = _acquire(tmp_path, manifest)
    [path] = counts["fetched_paths"]
    assert path.endswith(manifest[key]["pdf_name"]) and manifest[key]["pdf_name"].endswith(".pdf")
    name = manifest[key]["pdf_name"]
    transition(manifest, key, "relevant")
    assert manifest[key]["pdf_name"] == name


def test_two_documents_on_one_page_do_not_share_a_file(tmp_path):
    manifest = {}
    keys = [record_relevant(manifest, _report(title=t, urls=["https://example.org/search"]), 0.8, "abstract")
            for t in ("Annual water report", "Crop roads evaluation")]
    for key in keys:
        manifest[key]["folder"] = "reports"
    _acquire(tmp_path, manifest)
    names = [manifest[k]["pdf_name"] for k in keys]
    assert len(set(names)) == 2
    for name, title in zip(names, ("Annual water report", "Crop roads evaluation")):
        sidecar = (tmp_path / "reports" / name).with_suffix(".meta.json")
        assert json.loads(sidecar.read_text(encoding="utf-8"))["title"] == title
