"""
discovery.py
OpenAlex-only work resolution: resolves a faculty name or topic query
into Work records. Knows nothing about relevance scoring, full-text
access, or where files land -- see relevance.py, access.py,
topic_routing.py for those.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from discovery.discover_journal_articles.http_utils import QUOTA_STATUSES, FetchError, fetch_with_retries

_OPENALEX_BASE = "https://api.openalex.org"
COLUMBIA_ROR = "https://ror.org/00hj8s172"

_ARXIV_URL_RE = re.compile(r"arxiv\.org/abs/([\w.\-]+)", re.IGNORECASE)

# Confirmed live 2026-09-02: an author's OpenAlex works list includes
# RCT trial registrations and replication-data records (type="dataset")
# alongside real papers -- these can never have a fetchable PDF and
# shouldn't burn a --max-results/--max-examined candidate slot.
_EXCLUDED_WORK_TYPES = frozenset({"dataset"})


@dataclass
class Topic:
    id: str
    display_name: str
    score: float


@dataclass
class Work:
    openalex_id: str
    doi: str | None
    title: str
    authors: list[str]
    year: int | None
    abstract: str | None
    concepts: list[str] = field(default_factory=list)
    topics: list[Topic] = field(default_factory=list)
    oa_url: str | None = None
    is_oa: bool = False
    arxiv_id: str | None = None
    page_count: int | None = None


def doi_url(work: Work) -> str:
    if work.doi:
        return f"https://doi.org/{work.doi}"
    return work.openalex_id


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    """OpenAlex stores abstracts as {word: [positions]} to sidestep
    publisher copyright on the plain-text form -- reassembling it here is
    the standard, documented way to get the abstract back."""
    if not inverted_index:
        return None
    positions = []
    for word, indices in inverted_index.items():
        for index in indices:
            positions.append((index, word))
    positions.sort()
    return " ".join(word for _, word in positions)


def _bare_doi(doi_url: str | None) -> str | None:
    """OpenAlex's own `doi` field is a full https://doi.org/... URL, not
    a bare DOI -- Unpaywall's API and our own manifest/dedup keys both
    want the bare form."""
    if not doi_url:
        return None
    return doi_url.split("doi.org/")[-1]


def _extract_arxiv_id(record: dict) -> str | None:
    for location in record.get("locations") or []:
        url = (location or {}).get("landing_page_url") or ""
        match = _ARXIV_URL_RE.search(url)
        if match:
            return match.group(1)
    return None


def _parse_topics(record: dict) -> list[Topic]:
    """Unlike deprecated Concepts (see the comment in _work_from_openalex
    below), Topics have no numeric "level" to sort by -- ranking by
    score alone is the correct behavior here, and is itself the fix for
    the single-broadest-Concept folder-routing bug (topic_routing.py's
    propose_folder, added separately)."""
    topics = []
    for entry in record.get("topics") or []:
        display_name = entry.get("display_name")
        if not display_name:
            continue
        topics.append(Topic(id=entry.get("id") or "", display_name=display_name, score=entry.get("score") or 0.0))
    return sorted(topics, key=lambda t: -t.score)


def _work_from_openalex(record: dict) -> Work:
    # Confirmed live 2026-09-02: the top-scored concept is often a
    # narrow, homonym-prone level-2/3 concept (e.g. "GRASP" the
    # metaheuristic algorithm, for a paper merely using the word
    # "grasp") even when a sensible, broad level-0 field ("Sociology",
    # "Computer science") is also present, just scored lower. Since
    # topic_routing.py uses concepts[0] for the folder name, a level-0
    # concept wins whenever one exists, regardless of score ranking
    # among narrower ones; falls back to plain score ranking otherwise.
    concepts = sorted(
        record.get("concepts") or [],
        key=lambda c: (c.get("level") != 0, -(c.get("score") or 0)),
    )
    open_access = record.get("open_access") or {}
    return Work(
        openalex_id=record.get("id"),
        doi=_bare_doi(record.get("doi")),
        title=record.get("title") or "Untitled",
        authors=[
            (a.get("author") or {}).get("display_name", "")
            for a in record.get("authorships") or []
        ],
        year=record.get("publication_year"),
        abstract=reconstruct_abstract(record.get("abstract_inverted_index")),
        concepts=[c.get("display_name") for c in concepts if c.get("display_name")],
        topics=_parse_topics(record),
        oa_url=open_access.get("oa_url"),
        is_oa=bool(open_access.get("is_oa")),
        arxiv_id=_extract_arxiv_id(record),
        page_count=None,  # OpenAlex doesn't reliably provide this
    )


def resolve_author_id(name: str, mailto: str, ror: str = COLUMBIA_ROR) -> str | None:
    params = {"search": name, "mailto": mailto}
    if ror:
        params["filter"] = f"last_known_institutions.ror:{ror}"
    response = fetch_with_retries("GET", f"{_OPENALEX_BASE}/authors", params=params)
    results = response.json().get("results", [])
    if not results and ror:
        response = fetch_with_retries(
            "GET", f"{_OPENALEX_BASE}/authors", params={"search": name, "mailto": mailto}
        )
        results = response.json().get("results", [])
    return results[0]["id"] if results else None


def iter_author_works(author_id: str, mailto: str, batch_size: int):
    page = 1
    while True:
        params = {
            "filter": f"author.id:{author_id}",
            "sort": "publication_year:desc,cited_by_count:desc",
            "per-page": batch_size,
            "page": page,
            "mailto": mailto,
        }
        response = fetch_with_retries("GET", f"{_OPENALEX_BASE}/works", params=params)
        results = response.json().get("results", [])
        if not results:
            return
        for record in results:
            if record.get("type") in _EXCLUDED_WORK_TYPES:
                continue
            yield _work_from_openalex(record)
        page += 1


def iter_topic_works(keywords: str, mailto: str, batch_size: int, ror: str | None = None):
    page = 1
    while True:
        # OpenAlex's filter syntax treats a bare comma as the filter
        # separator (400 "A filter value contains an unescaped comma"),
        # so a free-text --topic phrase containing one must be quoted.
        quoted_keywords = f'"{keywords}"' if "," in keywords else keywords
        search_filter = f"default.search:{quoted_keywords}"
        if ror:
            search_filter += f",institutions.ror:{ror}"
        params = {
            "filter": search_filter,
            "per-page": batch_size,
            "page": page,
            "mailto": mailto,
        }
        response = fetch_with_retries("GET", f"{_OPENALEX_BASE}/works", params=params)
        results = response.json().get("results", [])
        if not results:
            return
        for record in results:
            if record.get("type") in _EXCLUDED_WORK_TYPES:
                continue
            yield _work_from_openalex(record)
        page += 1


def resolve_work_by_doi(doi: str, mailto: str, raise_on: frozenset[int] = frozenset()) -> Work | None:
    """None when OpenAlex cannot supply the work. A failure whose HTTP status is in `raise_on` is raised instead, for
    a caller that must tell a spent budget from a missing paper."""
    try:
        response = fetch_with_retries(
            "GET", f"{_OPENALEX_BASE}/works/https://doi.org/{doi}", params={"mailto": mailto},
        )
    except FetchError as err:
        if err.status_code in raise_on:
            raise
        return None
    if response.status_code != 200:
        return None
    return _work_from_openalex(response.json())


def resolve_work_by_title(title: str, mailto: str) -> Work | None:
    """The best OpenAlex match for a free-text title (GET /works?filter=title.search:...), for papers with no
    DOI or OpenAlex ID on hand. Callers must check the result's own title before trusting it: a title search can
    return a different paper with similar wording."""
    quoted = f'"{title}"' if "," in title else title
    try:
        response = fetch_with_retries("GET", f"{_OPENALEX_BASE}/works",
                                      params={"filter": f"title.search:{quoted}", "per-page": 1, "mailto": mailto})
    except FetchError:
        return None
    results = response.json().get("results", [])
    return _work_from_openalex(results[0]) if results else None


def resolve_work_by_title_crossref(title: str, mailto: str = "") -> Work | None:
    """The best Crossref match for a free-text title, as a Work (no OpenAlex id), or None. For a paper OpenAlex has
    no record of, such as a journal News & Views piece. Callers must check the result against the paper's own
    text. `mailto` is accepted for the resolver signature and deliberately not sent: Crossref needs no contact."""
    try:
        response = fetch_with_retries("GET", "https://api.crossref.org/works",
                                      params={"query.bibliographic": title, "rows": 1})
    except FetchError:
        return None
    items = (response.json().get("message") or {}).get("items") or []
    if not items or not items[0].get("DOI"):
        return None
    record = items[0]
    authors = [" ".join(p for p in (a.get("given"), a.get("family")) if p) for a in record.get("author") or []]
    date = ((record.get("issued") or {}).get("date-parts") or [[None]])[0]
    return Work(openalex_id="", doi=record["DOI"].lower(), title=(record.get("title") or ["Untitled"])[0],
                authors=[a for a in authors if a], year=date[0] if date else None, abstract=None)


def resolve_work_by_openalex_id(openalex_id: str, mailto: str) -> Work | None:
    """Looks a Work up directly by its OpenAlex ID (GET /works/{id}),
    for manifest keys that were built from an OpenAlex ID rather than a
    DOI -- OpenAlex accepts the full https://openalex.org/W... URL as
    the path segment, same as resolve_work_by_doi's doi.org URL."""
    try:
        response = fetch_with_retries("GET", f"{_OPENALEX_BASE}/works/{openalex_id}", params={"mailto": mailto})
    except FetchError:
        return None
    if response.status_code != 200:
        return None
    return _work_from_openalex(response.json())


def iter_citing_works(openalex_id: str, mailto: str, batch_size: int):
    page = 1
    while True:
        params = {
            "filter": f"cites:{openalex_id}",
            "per-page": batch_size,
            "page": page,
            "mailto": mailto,
        }
        response = fetch_with_retries("GET", f"{_OPENALEX_BASE}/works", params=params)
        results = response.json().get("results", [])
        if not results:
            return
        for record in results:
            if record.get("type") in _EXCLUDED_WORK_TYPES:
                continue
            yield _work_from_openalex(record)
        page += 1


# OpenAlex documents 100 IDs per OR filter in its newer recipes and 50 in older guides; 50 is safe under both.
_MAX_IDS_PER_FILTER = 50


def iter_referenced_works(openalex_id: str, mailto: str, batch_size: int):
    """Yields the works a paper cites (its `referenced_works`), resolved in OR-filter batches of at most
    `batch_size` IDs (never more than 50). A seed OpenAlex cannot supply yields nothing; a spent budget (402 or 429)
    and any batch answer that is not a 200 are raised, so they are not mistaken for a paper with no references."""
    try:
        response = fetch_with_retries(
            "GET", f"{_OPENALEX_BASE}/works/{openalex_id}",
            params={"select": "id,referenced_works", "mailto": mailto},
        )
    except FetchError as err:
        if err.status_code in QUOTA_STATUSES:
            raise
        return
    if response.status_code != 200:
        return
    short_ids = [ref.rsplit("/", 1)[-1] for ref in response.json().get("referenced_works") or []]
    size = max(1, min(batch_size, _MAX_IDS_PER_FILTER))
    for start in range(0, len(short_ids), size):
        batch = short_ids[start:start + size]
        params = {"filter": "openalex:" + "|".join(batch), "per-page": size, "mailto": mailto}
        batch_response = fetch_with_retries("GET", f"{_OPENALEX_BASE}/works", params=params)
        if batch_response.status_code != 200:
            raise FetchError(f"unexpected status {batch_response.status_code} resolving referenced works",
                             status_code=batch_response.status_code)
        for record in batch_response.json().get("results", []):
            if record.get("type") in _EXCLUDED_WORK_TYPES:
                continue
            yield _work_from_openalex(record)


def resolve_works(faculty: list[str], topics: list[str], mailto: str, batch_size: int):
    """Chains every --faculty query (fully paged) then every --topic query
    into one generator, per spec S4 step 1. Deliberately lazy (a
    generator, not a list) so an early stop in relevance.select_relevant_works
    (S3's max-results/max-examined ceilings) never pages further into
    OpenAlex than it needs to."""
    for name in faculty:
        author_id = resolve_author_id(name, mailto)
        if author_id is None:
            print(f"WARNING: could not resolve an OpenAlex author id for {name!r}; skipping.")
            continue
        yield from iter_author_works(author_id, mailto, batch_size)
    for keywords in topics:
        yield from iter_topic_works(keywords, mailto, batch_size)
