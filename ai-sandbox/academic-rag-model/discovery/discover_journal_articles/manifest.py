"""
manifest.py
Dedup manifest per spec S5: research/journal-articles/.discovery/seen.json,
keyed by DOI (falling back to OpenAlex work id absent a DOI), so a paper
reached by both a --faculty and a --topic query in the same or a later
run is only ever fetched once.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlencode, urlsplit, urlunsplit

from discovery.discover_journal_articles.atomic_io import write_json_atomic
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work


def manifest_path(articles_dir) -> Path:
    return Path(articles_dir) / ".discovery" / "seen.json"


def load_manifest(path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_manifest(path, manifest: dict) -> None:
    write_json_atomic(path, manifest)


def manifest_key(work: Work) -> str:
    return work.doi or work.openalex_id


_TRACKING_PARAM_RE = re.compile(r"^(utm_.*|ref|fbclid|gclid)$", re.IGNORECASE)
_DOI_KEY_RE = re.compile(r"^10\.\S+/")
_DOI_HOSTS = frozenset({"doi.org", "dx.doi.org"})
_NON_JOURNAL_KINDS = frozenset({"report", "evaluation", "web_page", "dataset"})
_TITLE_KEY_PREFIX = "title:"
_OPENALEX_KEY_PREFIX = "https://openalex.org/"
_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})
_ROMAN_RE = re.compile(r"(?=[ivx])x{0,3}(ix|iv|v?i{0,3})")
DUPLICATE_RATIO = 0.92  # how alike two folded titles are when they name one document


def is_doi_key(key: str) -> bool:
    return bool(_DOI_KEY_RE.match(key))


def is_openalex_key(key: str) -> bool:
    return key.startswith(_OPENALEX_KEY_PREFIX)


def is_title_key(key: str) -> bool:
    """True for the key of a document known only by its title: not a DOI, an OpenAlex id or an address."""
    return key.startswith(_TITLE_KEY_PREFIX)


def fold_title(title: str | None) -> str:
    """The letters, marks and digits of a title, of any script, without case; "" when it has none."""
    folded = unicodedata.normalize("NFKC", title or "").casefold()
    return "".join(c for c in folded if unicodedata.category(c)[0] in "LMN")


def title_numerals(title: str) -> list[str]:
    """The numbers and roman numerals in a title: what tells 'Part I' from 'Part II'."""
    tokens = re.findall(r"\d+|[^\W\d_]+", unicodedata.normalize("NFKC", title).casefold())
    numerals = [t for t in tokens if t.isdigit() or _ROMAN_RE.fullmatch(t)]
    return sorted(numerals + [c for t in tokens if not t.isdigit() for c in t if c.isnumeric()])  # such as Chinese


def titles_agree(a: str | None, b: str | None) -> bool:
    """False when two titles name different documents: they are not near-identical, or their numbers differ. An
    empty title says nothing, so it agrees."""
    folded_a, folded_b = fold_title(a) or (a or "").strip(), fold_title(b) or (b or "").strip()
    if not folded_a or not folded_b or folded_a == folded_b:
        return True
    return (title_numerals(a) == title_numerals(b)
            and difflib.SequenceMatcher(None, folded_a, folded_b, autojunk=False).ratio() >= DUPLICATE_RATIO)


def title_key(title: str | None, year: int | None, authors: list[str]) -> str | None:
    """`title:<sha1 of title|year|first author's surname>`, stable across spellings of case, punctuation and
    name order; None only for an empty title. Letters, marks and digits of any script count; a title with none
    of them (say "????" from a badly encoded export) is hashed as written."""
    normalized = fold_title(title) or (title or "").strip()
    if not normalized:
        return None
    first = unicodedata.normalize("NFKD", (authors[0] if authors else "").split(",")[0].casefold())
    words = re.findall(r"[^\W\d_]+", "".join(c for c in first if not unicodedata.combining(c)))
    words = [w for w in words if len(w) > 1 and w not in _NAME_SUFFIXES]
    text = f"{normalized}|{year or ''}|{words[-1] if words else ''}"
    return _TITLE_KEY_PREFIX + hashlib.sha1(text.encode("utf-8")).hexdigest()


def canonical_url(url: str) -> str:
    """One spelling per document URL, so the same report reached two ways dedups: https, lower-case host without
    `www.`, no tracking parameters, no trailing slash, and no fragment unless it is a route (`#/...`, `#!...`).
    "" for anything but an http(s) address with a host ("N/A" in an exported list)."""
    try:
        parts = urlsplit(url.strip())
        if parts.scheme not in ("http", "https") or not parts.hostname:
            return ""
    except ValueError:  # e.g. an unclosed '[' from a hand-made list
        return ""
    host = parts.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING_PARAM_RE.match(k)])
    path = parts.path.rstrip("/")
    fragment = parts.fragment if parts.fragment.startswith(("/", "!")) else ""
    return urlunsplit(("https", host, path, query, fragment))


def entry_kind(key: str, entry: dict) -> str:
    """The entry's kind, derived for entries recorded before `kind` existed: a DOI or OpenAlex key is a journal
    article unless OpenAlex typed it otherwise; any other key is a web page."""
    if entry.get("kind"):
        return entry["kind"]
    if is_doi_key(key) or is_openalex_key(key):
        return "working_paper" if entry.get("work_type") in ("preprint", "report") else "journal_article"
    return "web_page"


def is_dataset_entry(entry: dict) -> bool:
    """A registered dataset (kind `dataset`): downloaded by hand and kept raw, never matched to a transcript. Not the
    same as `work_type == "dataset"`, which is how OpenAlex typed a work found by discovery."""
    return entry.get("kind") == "dataset"


def is_journal_like(key: str, entry: dict) -> bool:
    """False for reports, evaluations and web pages: registry identity checks do not apply to them."""
    return entry_kind(key, entry) not in _NON_JOURNAL_KINDS


def _doc_id_pair(issuer: str | None, doc_id: str | None) -> tuple[str, str] | None:
    if issuer and doc_id:
        return issuer.strip().lower(), doc_id.strip().lower()
    return None


def _match_form(name: str) -> str:
    """The spelling two identifiers are compared in: DOIs ignore case, URLs are canonical, and a doi.org URL is
    its DOI."""
    name = name.strip()
    if is_doi_key(name):
        return name.lower()
    if not name.lower().startswith("http"):
        return name
    url = canonical_url(name)
    if not url:
        return ""
    parts = urlsplit(url)
    doi = unquote(parts.path.lstrip("/"))
    return doi.lower() if parts.netloc in _DOI_HOSTS and is_doi_key(doi) else url


def _is_url_match_form(form: str) -> bool:
    """A web address, which different documents can share. An OpenAlex id is spelled as one but names one work."""
    return form.startswith("http") and not is_openalex_key(form)


def identifiers_of(candidate: Candidate | Work) -> list[str]:
    """Everything a candidate is known by: lower-cased DOI, OpenAlex id, `issuer:document number` lower-cased and
    each URL (`oa_url` included) through canonical_url; a doi.org URL counts as its DOI. With none of those, its
    title_key."""
    ids = [candidate.doi.strip().lower() if candidate.doi else None, candidate.openalex_id]
    pair = _doc_id_pair(getattr(candidate, "issuer", None), getattr(candidate, "issuer_doc_id", None))
    if pair:
        ids.append(":".join(pair))
    urls = (*getattr(candidate, "urls", []), getattr(candidate, "oa_url", None))
    ids += [_match_form(u) for u in urls if u and u.strip().lower().startswith("http")]
    known = list(dict.fromkeys(i for i in ids if i))
    if known:
        return known
    fallback = title_key(candidate.title, candidate.year, candidate.authors)
    return [fallback] if fallback else []


def entry_identifiers(key: str, entry: dict) -> set[str]:
    """Everything a manifest entry is known by, in match form: its key, `identifiers`, `aliases` and `url`."""
    names = (key, *(entry.get("identifiers") or []), *(entry.get("aliases") or []), entry.get("url"))
    return {form for n in names if n for form in (_match_form(n),) if form}


def _entry_title(entry: dict) -> str:
    return entry.get("title") or (entry.get("candidate") or {}).get("title") or ""


def find_by_ids(
    manifest: dict, ids: list[str], issuer: str | None = None, doc_id: str | None = None, title: str | None = None,
) -> str | None:
    """The manifest key already holding a document known by any of `ids` or by (issuer, document number), or None.
    Identifiers are tried against every entry before any URL. A URL alone, which a landing or search page gives to
    many documents, never joins two whose DOIs, document numbers or titles differ; it stands when either title is
    missing."""
    pair = _doc_id_pair(issuer, doc_id)
    wanted = {_match_form(i): i for i in ids if i}
    wanted.pop("", None)  # an unparseable address matches nothing
    urls = {form for form in wanted if _is_url_match_form(form)}
    strong = wanted.keys() - urls
    for form in strong:
        if wanted[form] in manifest:
            return wanted[form]
    if pair:
        strong = strong | {":".join(pair)}
    for existing_key, entry in manifest.items():
        if pair and _doc_id_pair(entry.get("issuer"), entry.get("issuer_doc_id")) == pair:
            return existing_key
        if not strong.isdisjoint(entry_identifiers(existing_key, entry)):
            return existing_key

    untitled = None
    dois = {form for form in strong if is_doi_key(form)}
    for existing_key, entry in manifest.items():
        known = entry_identifiers(existing_key, entry)
        if urls.isdisjoint(known):
            continue
        known_dois = {form for form in known if is_doi_key(form)}
        known_pair = _doc_id_pair(entry.get("issuer"), entry.get("issuer_doc_id"))
        if dois and known_dois and dois.isdisjoint(known_dois):
            continue
        if pair and known_pair and pair != known_pair:
            continue
        if title and _entry_title(entry):
            if titles_agree(title, _entry_title(entry)):
                return existing_key
        elif untitled is None:
            untitled = existing_key
    return untitled


def find_existing(manifest: dict, key: str, issuer: str | None = None, doc_id: str | None = None) -> str | None:
    """The manifest key already holding this document, or None. Matches the key itself, any entry's
    `identifiers`, `aliases` or `url` (DOIs ignoring case), or the (issuer, issuer_doc_id) pair, so one report
    reached by two URLs is one entry."""
    if key in manifest and not (issuer and doc_id):  # before its URL, which another entry may share
        return key
    return find_by_ids(manifest, [key], issuer, doc_id)


def free_key(manifest: dict, key: str, issuer: str | None = None, doc_id: str | None = None) -> str:
    """A key for a new entry that overwrites nothing. Call it only after a lookup found no match: a taken key then
    belongs to another document (two on one landing page). The result is the same on every run."""
    if key not in manifest:
        return key
    pair = _doc_id_pair(issuer, doc_id)
    if pair and ":".join(pair) not in manifest:
        return ":".join(pair)
    suffix = hashlib.sha1(":".join(pair or ()).encode("utf-8")).hexdigest()[:8]
    new_key, n = f"{key}#{suffix}", 2
    while new_key in manifest:
        new_key, n = f"{key}#{suffix}-{n}", n + 1
    return new_key


def add_alias(manifest: dict, existing_key: str, alias: str) -> None:
    entry = manifest[existing_key]
    aliases = entry.setdefault("aliases", [])
    if alias != existing_key and alias not in aliases:
        aliases.append(alias)


def project_folders_path(articles_dir) -> Path:
    return Path(articles_dir) / ".discovery" / "project_folders.json"


def load_project_folders(articles_dir) -> set[str]:
    """Folder names the owner keeps as project folders (a JSON list). Audits never move a paper out of one."""
    path = project_folders_path(articles_dir)
    if not path.exists():
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return set(json.load(f))


def is_pinned(entry: dict, current_folder: str | None, project_folders: set[str]) -> bool:
    return (entry.get("folder_kind") == "project" or bool(entry.get("projects"))
            or (current_folder or entry.get("folder")) in project_folders)


def is_seen(manifest: dict, key: str) -> bool:
    return find_existing(manifest, key) is not None


def record_outcome(
    manifest: dict, key: str, status: str, folder: str | None = None, metadata: dict | None = None
) -> None:
    entry = {"status": status, "fetched_at": datetime.now(timezone.utc).isoformat()}
    if folder is not None:
        entry["folder"] = folder
    if metadata:
        entry.update(metadata)
    manifest[key] = entry


def is_known(manifest: dict, candidate: Candidate | Work) -> bool:
    """True if the manifest already holds this document under any of its identifiers. A candidate may have
    neither a DOI nor an OpenAlex id."""
    return find_by_ids(manifest, identifiers_of(candidate), getattr(candidate, "issuer", None),
                       getattr(candidate, "issuer_doc_id", None), candidate.title) is not None


def skip_already_seen(works, manifest: dict, counts: dict):
    """Filters out already-seen candidates (fetched/needs_manual/
    downloaded/proposed) BEFORE they reach relevance scoring. Shared by
    discover.py's author/topic routes and snowball.py's citation route
    -- confirmed real 2026-09-02 that filtering after scoring wastes
    --max-results slots re-selecting already-seen candidates on a
    rerun."""
    for work in works:
        if is_known(manifest, work):
            counts["already_seen"] += 1
            continue
        yield work
