from unittest import mock

import pytest

from discovery.discover_journal_articles import discovery
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.http_utils import FetchError
from discovery.discover_journal_articles.sources.openalex import OpenAlexAdapter
from discovery.snowball.graph import graphs_for, paper_id_of


def _response(payload, status=200):
    response = mock.MagicMock()
    response.status_code = status
    response.json.return_value = payload
    return response


def _record(n, work_type="article"):
    return {"id": f"https://openalex.org/W{n}", "doi": None, "title": f"Paper {n}", "type": work_type,
            "publication_year": 2020, "authorships": [], "abstract_inverted_index": None}


def _fetcher(reference_ids, resolvable_type="article"):
    """A fake fetch_with_retries: the seed record lists `reference_ids`; a filter call returns those IDs."""
    calls = []

    def fetch(method, url, params=None, **kwargs):
        calls.append((url, dict(params or {})))
        if url.endswith("/works/W1") or url.endswith("/works/https://openalex.org/W1"):
            return _response({"id": "https://openalex.org/W1",
                              "referenced_works": [f"https://openalex.org/W{n}" for n in reference_ids]})
        wanted = params["filter"].removeprefix("openalex:").split("|")
        return _response({"results": [_record(int(w.lstrip("W")), resolvable_type) for w in wanted]})

    return fetch, calls


def test_iter_referenced_works_reads_ids_then_resolves_in_batches():
    fetch, calls = _fetcher(range(100, 330))  # 230 references
    with mock.patch.object(discovery, "fetch_with_retries", fetch):
        works = list(discovery.iter_referenced_works("W1", "me@example.org", 50))
    assert len(works) == 230
    filter_calls = [c for c in calls if "filter" in c[1]]
    assert [len(c[1]["filter"].removeprefix("openalex:").split("|")) for c in filter_calls] == [50, 50, 50, 50, 30]
    assert len(calls) == 1 + 5
    assert all(c[1]["filter"].startswith("openalex:W") for c in filter_calls)


def test_iter_referenced_works_skips_excluded_work_types():
    fetch, _ = _fetcher([2, 3], resolvable_type="dataset")
    with mock.patch.object(discovery, "fetch_with_retries", fetch):
        assert list(discovery.iter_referenced_works("W1", "me@example.org", 50)) == []


def test_iter_referenced_works_empty_list_makes_no_batch_call():
    fetch, calls = _fetcher([])
    with mock.patch.object(discovery, "fetch_with_retries", fetch):
        assert list(discovery.iter_referenced_works("W1", "me@example.org", 50)) == []
    assert len(calls) == 1


def test_references_unresolvable_seed_yields_nothing_and_does_not_raise():
    with mock.patch.object(discovery, "fetch_with_retries", return_value=_response({}, status=404)):
        assert list(discovery.iter_referenced_works("W1", "me@example.org", 50)) == []
    with mock.patch.object(discovery, "fetch_with_retries", side_effect=FetchError("boom")):
        assert list(discovery.iter_referenced_works("W1", "me@example.org", 50)) == []


def test_openalex_references_yield_candidates_up_to_the_limit():
    adapter = OpenAlexAdapter("me@example.org")
    fetch, _ = _fetcher(range(100, 130))
    with mock.patch.object(discovery, "fetch_with_retries", fetch):
        got = list(adapter.references("W1", 5))
    assert len(got) == 5
    assert all(isinstance(c, Candidate) and c.source == "openalex" for c in got)
    assert got[0].query_label == "W1"


def test_openalex_citations_wraps_iter_citing_works():
    adapter = OpenAlexAdapter("me@example.org")
    work = discovery.Work(openalex_id="W9", doi=None, title="Citer", authors=[], year=2021, abstract=None)
    with mock.patch.object(discovery, "iter_citing_works", return_value=iter([work, work])) as citing:
        got = list(adapter.citations("W1", 1))
    assert [c.title for c in got] == ["Citer"]
    assert citing.call_args.args[0] == "W1"


class _Graph:
    def __init__(self, name, has_graph=True, references=True, citations=True):
        self.name, self.has_citation_graph = name, has_graph
        if references:
            self.references = lambda paper_id, limit: iter(())
        if citations:
            self.citations = lambda paper_id, limit: iter(())


def test_graphs_for_directions():
    full, no_graph, forward_only = _Graph("a"), _Graph("b", has_graph=False), _Graph("c", references=False)
    adapters = [full, no_graph, forward_only]
    names = lambda pairs: [(g.name, m) for g, m in pairs]  # noqa: E731
    assert names(graphs_for(adapters, "forward")) == [("a", "citations"), ("c", "citations")]
    assert names(graphs_for(adapters, "backward")) == [("a", "references")]
    assert names(graphs_for(adapters, "both")) == [("a", "references"), ("a", "citations"), ("c", "citations")]
    with pytest.raises(ValueError):
        graphs_for(adapters, "sideways")


def test_paper_id_of_prefers_openalex_then_doi():
    assert paper_id_of(Candidate(title="t", openalex_id="W5", doi="10.1/x")) == "W5"
    assert paper_id_of(Candidate(title="t", doi="10.1/x")) == "10.1/x"
    assert paper_id_of(Candidate(title="t")) is None


def test_openalex_adapter_counts_every_request_it_makes():
    from discovery.discover_journal_articles import http_utils

    adapter = OpenAlexAdapter("me@example.org")
    answers = iter([_response({"referenced_works": ["https://openalex.org/W5"]}),
                    _response({"results": [_record(5)]})])
    with mock.patch.object(http_utils.requests, "request", side_effect=lambda *a, **k: next(answers)):
        before = adapter.calls
        got = list(adapter.references("W1", 5))
    assert len(got) == 1
    assert adapter.calls - before == 2


def test_references_reraises_quota_when_resolving_a_doi_seed():
    adapter = OpenAlexAdapter("me@example.org")
    with mock.patch.object(discovery, "fetch_with_retries", side_effect=FetchError("slow down", status_code=429)):
        with pytest.raises(FetchError):
            list(adapter.references("10.1/x", 5))
        with pytest.raises(FetchError):
            list(adapter.citations("10.1/x", 5))
    with mock.patch.object(discovery, "fetch_with_retries", side_effect=FetchError("boom", status_code=500)):
        assert list(adapter.references("10.1/x", 5)) == []


def test_search_still_swallows_a_failed_seed_resolution():
    from discovery.discover_journal_articles.query import Query

    adapter = OpenAlexAdapter("me@example.org")
    with mock.patch.object(discovery, "fetch_with_retries", side_effect=FetchError("slow down", status_code=429)):
        assert list(adapter.search(Query(seeds=["10.1/x"]), 50)) == []


def test_iter_referenced_works_reraises_quota_on_the_record_fetch():
    with mock.patch.object(discovery, "fetch_with_retries", side_effect=FetchError("slow down", status_code=429)):
        with pytest.raises(FetchError):
            list(discovery.iter_referenced_works("W1", "me@example.org", 50))


def test_iter_referenced_works_raises_on_an_unexpected_batch_status():
    answers = iter([_response({"referenced_works": ["https://openalex.org/W5"]}), _response({}, status=204)])
    with mock.patch.object(discovery, "fetch_with_retries", side_effect=lambda *a, **k: next(answers)):
        with pytest.raises(FetchError):
            list(discovery.iter_referenced_works("W1", "me@example.org", 50))
