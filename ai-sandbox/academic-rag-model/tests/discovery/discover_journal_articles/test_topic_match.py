import json
import re

import pytest

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Topic
from discovery.discover_journal_articles.topic_match import (
    TopicIndex, evaluate_agreement, labelled_from_sidecars, load_topic_index, nearest_topic, topic_index_path,
)

_WORDS = ("crop", "soil", "bank", "money", "court", "law")


class _Vector(list):
    def tolist(self):
        return list(self)


class FakeModel:
    def __init__(self):
        self.encoded = []

    def encode(self, text, normalize_embeddings=True):
        self.encoded.append(text)
        tokens = re.findall(r"[a-z]+", text.lower())
        return _Vector(float(tokens.count(w)) for w in _WORDS)


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


CONCEPTS = [
    {"display_name": "Agricultural science", "description": "crop soil", "level": 0},
    {"display_name": "Economics", "description": "bank money", "level": 0},
]


def _topic(n, name, field, subfield, keywords):
    return {"id": f"https://openalex.org/T{n}", "display_name": name, "description": "", "keywords": keywords,
            "field": {"display_name": field}, "subfield": {"display_name": subfield}}


TOPICS = [
    _topic(1, "Crop yields", "Agricultural and Biological Sciences", "Agronomy", ["crop", "soil"]),
    _topic(2, "Monetary policy", "Economics, Econometrics and Finance", "Finance", ["bank", "money"]),
]


class FakeFetcher:
    """Serves /concepts and /topics, one record per page."""

    def __init__(self):
        self.calls = []

    def __call__(self, method, url, params=None):
        self.calls.append((url, dict(params)))
        records = CONCEPTS if url.endswith("/concepts") else TOPICS
        start = params["page"] - 1
        return _Response({"results": records[start:start + 1], "meta": {"count": len(records)}})


def _index():
    return TopicIndex(names=["agricultural-science", "economics"],
                      texts=["Agricultural science. crop soil", "Economics. bank money"], level="concept")


def _report(title, abstract=None, **fields):
    return Candidate(title=title, abstract=abstract, source="file_import", **fields)


def test_nearest_topic_uses_the_abstract():
    folder, score = nearest_topic(_report("A study", "money held by a bank"), _index(), FakeModel())
    assert folder == "economics" and score == pytest.approx(1.0)


def test_no_abstract_candidate_is_matched_on_title():
    model = FakeModel()
    folder, score = nearest_topic(_report("Soil and crop notes"), _index(), model)
    assert folder == "agricultural-science" and score > 0
    assert model.encoded[-1] == "Soil and crop notes"


def test_no_new_topic_folder_is_created_for_unmatched_text():
    index = _index()
    folder, score = nearest_topic(_report("Zebra migration"), index, FakeModel())
    assert folder in index.names and score == 0.0


def test_index_texts_are_embedded_once():
    index, model = _index(), FakeModel()
    nearest_topic(_report("crop"), index, model)
    nearest_topic(_report("bank"), index, model)
    assert len(model.encoded) == 4


def test_evaluate_agreement_counts_matches():
    labelled = [
        Candidate(title="crop soil", concepts=["Agricultural science"]),
        Candidate(title="bank money", concepts=["Economics"]),
        Candidate(title="bank", concepts=["Agricultural science"]),
        Candidate(title="no label of its own"),
    ]
    assert evaluate_agreement(_index(), FakeModel(), labelled) == pytest.approx(2 / 3)
    assert evaluate_agreement(_index(), FakeModel(), []) == 0.0


def test_evaluate_agreement_at_field_level_uses_the_papers_own_topic(tmp_path):
    index = load_topic_index(tmp_path / "c.json", level="field", fetcher=FakeFetcher())
    labelled = [Candidate(title="bank money", concepts=["Economics"],
                          topics=[Topic(id="https://openalex.org/T2", display_name="Monetary policy", score=0.9)])]
    assert evaluate_agreement(index, FakeModel(), labelled) == 1.0


def test_index_cache_is_reused_without_a_second_fetch(tmp_path):
    fetcher = FakeFetcher()
    cache = topic_index_path(tmp_path)
    first = load_topic_index(cache, level="concept", fetcher=fetcher)
    assert first.names == ["agricultural-science", "economics"]  # both pages
    assert fetcher.calls[0][1]["filter"] == "level:0"
    calls = len(fetcher.calls)
    second = load_topic_index(cache, level="concept", fetcher=fetcher)
    assert (second.names, second.texts, len(fetcher.calls)) == (first.names, first.texts, calls)
    assert json.loads(cache.read_text(encoding="utf-8"))["concepts"]


def test_subfield_level_reads_topics_with_names_and_keywords(tmp_path):
    fetcher = FakeFetcher()
    index = load_topic_index(tmp_path / "c.json", level="subfield", fetcher=fetcher)
    assert index.names == ["agronomy", "finance"]
    assert "Crop yields" in index.texts[0] and "soil" in index.texts[0]
    assert all(url.endswith("/topics") for url, _ in fetcher.calls)


@pytest.mark.parametrize("folders, level", [
    (["economics", "agricultural-science"], "concept"),
    (["economics-econometrics-and-finance"], "field"),
    (["agronomy", "finance"], "subfield"),
    ([], "concept"),
])
def test_level_is_detected_from_existing_folders(tmp_path, capsys, folders, level):
    for name in [*folders, "misc"]:
        (tmp_path / name).mkdir()
    index = load_topic_index(topic_index_path(tmp_path), fetcher=FakeFetcher())
    assert index.level == level
    assert f"topic level: {level}" in capsys.readouterr().out


def test_project_folders_do_not_count_towards_the_level(tmp_path):
    for name in ("economics", "agronomy", "finance"):
        (tmp_path / name).mkdir()
    (tmp_path / ".discovery").mkdir()
    (tmp_path / ".discovery" / "project_folders.json").write_text('["agronomy", "finance"]', encoding="utf-8")
    assert load_topic_index(topic_index_path(tmp_path), fetcher=FakeFetcher()).level == "concept"


def test_an_empty_taxonomy_is_an_error_and_is_not_cached(tmp_path):
    def empty(method, url, params=None):
        return _Response({"results": [], "meta": {}})

    with pytest.raises(RuntimeError):
        load_topic_index(tmp_path / "c.json", level="concept", fetcher=empty)
    assert not (tmp_path / "c.json").exists()


def test_labelled_from_sidecars_takes_openalex_papers_and_manifest_abstracts(tmp_path):
    folder = tmp_path / "economics"
    folder.mkdir()
    (folder / "a.meta.json").write_text(json.dumps(
        {"title": "A", "openalex_id": "W1", "concepts": ["Economics"], "topics": []}), encoding="utf-8")
    (folder / "b.meta.json").write_text(json.dumps({"title": "B", "concepts": []}), encoding="utf-8")
    manifest = {"w1": {"candidate": {"openalex_id": "W1", "abstract": "bank money"}}}
    labelled = labelled_from_sidecars(tmp_path, manifest)
    assert [(c.title, c.abstract) for c in labelled] == [("A", "bank money")]


def test_a_partial_list_is_an_error_and_is_not_cached(tmp_path):
    def cut_off(method, url, params=None):
        return _Response({"results": CONCEPTS[:1] if params["page"] == 1 else [], "meta": {"count": 2}})

    with pytest.raises(RuntimeError, match="1 of 2"):
        load_topic_index(tmp_path / "c.json", level="concept", fetcher=cut_off)
    assert not (tmp_path / "c.json").exists()


def test_a_complete_list_with_a_count_is_cached(tmp_path):
    def whole(method, url, params=None):
        return _Response({"results": CONCEPTS, "meta": {"count": 2, "next_cursor": None}})

    assert len(load_topic_index(tmp_path / "c.json", level="concept", fetcher=whole).names) == 2
    assert (tmp_path / "c.json").exists()


def test_later_pages_are_asked_for_by_number_which_needs_no_api_key(tmp_path):
    # OpenAlex refuses cursor paging past the first page without a key (401, seen live 2026-12-28).
    fetcher = FakeFetcher()
    load_topic_index(tmp_path / "c.json", level="concept", fetcher=fetcher)
    assert [params["page"] for _, params in fetcher.calls] == [1, 2]
    assert not any("cursor" in params for _, params in fetcher.calls)


def test_topic_keywords_given_as_objects_are_read_by_name(tmp_path):
    # The shape the live /topics list has (seen 2026-12-28); older answers gave plain strings.
    record = _topic(3, "Plant taxonomy", "Agricultural and Biological Sciences", "Plant Science",
                    [{"id": "https://openalex.org/keywords/asteraceae", "display_name": "Asteraceae", "score": 0.5}])

    def fetch(method, url, params=None):
        return _Response({"results": [record], "meta": {"count": 1}})

    index = load_topic_index(tmp_path / "c.json", level="field", fetcher=fetch)
    assert index.texts[0].endswith("Asteraceae")
