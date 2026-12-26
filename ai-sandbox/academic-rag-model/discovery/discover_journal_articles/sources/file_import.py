"""
file_import.py
A source that reads a list the owner exported by hand (RIS, BibTeX or CSV),
for databases whose terms bar scripted access and for lists a collaborator
sends. The file is the query: every record with a title is yielded.
"""
from __future__ import annotations

import csv
import difflib
import io
import re
import unicodedata
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

from discovery.discover_journal_articles import discovery
from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.funnel import scrub
from discovery.discover_journal_articles.query import Query

_TITLE_MATCH_RATIO = 0.92

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)\s*", re.IGNORECASE)
_DOI_RE = re.compile(r"10\.\d+/\S+")
_ROMAN_RE = re.compile(r"(?=[ivx])x{0,3}(ix|iv|v?i{0,3})")
_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
_YEAR_RE = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")

_RIS_LINE_RE = re.compile(r"^([A-Z][A-Z0-9])  -(?: (.*))?$")
_BIB_ENTRY_RE = re.compile(r"^[ \t]*@(\w+)[ \t]*[{(]", re.MULTILINE)
_BIB_FIELD_RE = re.compile(r"[\s,]*([\w:.-]+)\s*=\s*")
_LATEX_ACCENTS = {"'": "\u0301", "`": "\u0300", "^": "\u0302", '"': "\u0308", "~": "\u0303"}
_LATEX_ACCENT_RE = re.compile(r"""\\(['`^"~])\s*(?:\{\\?([A-Za-z])\}|([A-Za-z]))""")

# Exact file type codes, then words looked for inside free-text type values.
_KIND_CODES = {
    "jour": "journal_article", "ejour": "journal_article", "jfull": "journal_article", "article": "journal_article",
    "rprt": "report", "govdoc": "report", "techreport": "report",
    "unpb": "working_paper", "unpublished": "working_paper",
    "elec": "web_page", "icomm": "web_page", "blog": "web_page", "online": "web_page", "electronic": "web_page",
    "www": "web_page",
}
_KIND_WORDS = (("workingpaper", "working_paper"), ("discussionpaper", "working_paper"),
               ("preprint", "working_paper"), ("journalarticle", "journal_article"),
               ("evaluation", "evaluation"), ("report", "report"), ("webpage", "web_page"),
               ("website", "web_page"))


def _clean(value: str | None) -> str | None:
    text = " ".join((value or "").split())
    return text or None


def _doi(value: str | None) -> str | None:
    """The bare DOI, or None for anything else (exports write 'N/A', '-' and the like)."""
    text = _DOI_PREFIX_RE.sub("", (value or "").strip())
    return text if _DOI_RE.fullmatch(text) else None


def _year(value: str | None) -> int | None:
    match = _YEAR_RE.search(value or "")
    return int(match.group(1)) if match else None


def _display_name(name: str) -> str:
    """'Last, First' as 'First Last'; anything else unchanged."""
    parts = [p.strip() for p in name.split(",")]
    if len(parts) == 2 and all(parts):
        return f"{parts[1]} {parts[0]}"
    return " ".join(name.split())


def _kind(value: str | None) -> str:
    key = re.sub(r"[^a-z]", "", (value or "").lower())
    if key in _KIND_CODES:
        return _KIND_CODES[key]
    return next((kind for word, kind in _KIND_WORDS if word in key), "journal_article")


def _record(title=None, authors=(), year=None, doi=None, venue=None, url=None, abstract=None, kind=None) -> dict:
    return {"title": _clean(title), "authors": list(authors), "year": _year(year), "doi": _doi(doi),
            "venue": _clean(venue), "url": _clean(url), "abstract": _clean(abstract), "kind": _kind(kind)}


def parse_ris(text: str) -> list[dict]:
    """One dict per record. A record without a title has title None."""
    raw_records: list[list[list[str]]] = []
    current: list[list[str]] | None = None
    for line in text.lstrip("\ufeff").splitlines():
        match = _RIS_LINE_RE.match(line.rstrip())
        if match:
            tag, value = match.group(1), (match.group(2) or "").strip()
            if tag == "ER":
                current = None
                continue
            if tag == "TY" or current is None:
                current = []
                raw_records.append(current)
            current.append([tag, value])
        elif current and line.strip():
            current[-1][1] += " " + line.strip()

    records = []
    for fields in raw_records:
        def first(*tags):
            return next((v for tag in tags for t, v in fields if t == tag and v), None)

        records.append(_record(
            title=first("TI", "T1", "CT"),
            authors=[_display_name(v) for t, v in fields if t in ("AU", "A1") and v],
            year=first("PY", "Y1", "DA"),
            doi=first("DO"),
            venue=first("JO", "JF", "T2", "JA"),
            url=first("UR"),
            abstract=first("AB", "N2"),
            kind=first("TY"),
        ))
    return records


def _closing(text: str, start: int, closer: str) -> int:
    """Index of the first `closer` at brace depth 0 from `start`, or -1."""
    depth, i = 0, start
    while i < len(text):
        char = text[i]
        if char == "\\":
            i += 2
            continue
        if depth == 0 and char == closer:
            return i
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        i += 1
    return -1


def _bib_fields(body: str) -> dict[str, str] | None:
    """The fields after an entry's citation key, or None if a value never closes."""
    fields: dict[str, str] = {}
    pos = body.find(",") + 1
    if not pos:
        return fields
    while match := _BIB_FIELD_RE.match(body, pos):
        pos, parts = match.end(), []
        while True:
            opener = body[pos:pos + 1]
            if opener in ("{", '"'):
                end = _closing(body, pos + 1, "}" if opener == "{" else '"')
                if end < 0:
                    return None
                parts.append(body[pos + 1:end])
                pos = end + 1
            else:
                bare = re.compile(r"[^,#\s]*").match(body, pos)
                parts.append(bare.group())
                pos = bare.end()
            joined = re.compile(r"\s*#\s*").match(body, pos)
            if not joined:
                break
            pos = joined.end()
        fields[match.group(1).lower()] = "".join(parts)
    return fields


def _delatex(value: str) -> str:
    value = _LATEX_ACCENT_RE.sub(
        lambda m: unicodedata.normalize("NFC", (m.group(2) or m.group(3)) + _LATEX_ACCENTS[m.group(1)]), value)
    value = re.sub(r"\\([&%_#$])", r"\1", value)
    return value.replace("{", "").replace("}", "")


def _bib_authors(value: str) -> list[str]:
    """Splits on 'and' outside braces; a braced (corporate) name is kept as written."""
    names, depth, last = [], 0, 0
    for match in re.finditer(r"[{}]|\s+and\s+", value):
        if match.group() == "{":
            depth += 1
        elif match.group() == "}":
            depth -= 1
        elif depth == 0:
            names.append(value[last:match.start()])
            last = match.end()
    names.append(value[last:])
    authors = []
    for name in (n.strip() for n in names):
        if not name or name == "others":
            continue
        corporate = name.startswith("{") and _closing(name, 1, "}") == len(name) - 1
        plain = " ".join(_delatex(name).split())
        authors.append(plain if corporate else _display_name(plain))
    return authors


def parse_bibtex(text: str) -> list[dict]:
    """One dict per entry. A broken entry, or one without a title, has title None."""
    text = text.lstrip("\ufeff")
    # Entries are cut at each line-starting '@type{', so a broken one cannot swallow the rest.
    starts = list(_BIB_ENTRY_RE.finditer(text))
    records = []
    for index, start in enumerate(starts):
        entry_type = start.group(1).lower()
        if entry_type in ("comment", "preamble", "string"):
            continue
        chunk = text[start.end():starts[index + 1].start() if index + 1 < len(starts) else len(text)]
        end = _closing(chunk, 0, "}" if start.group().endswith("{") else ")")
        fields = _bib_fields(chunk[:end]) if end >= 0 else None
        if fields is None:
            records.append(_record())
            continue

        def get(*names):
            return next((_delatex(fields[n]) for n in names if fields.get(n)), None)

        type_field = get("type")
        records.append(_record(
            title=get("title"),
            authors=_bib_authors(fields.get("author", "")),
            year=get("year", "date"),
            doi=get("doi"),
            venue=get("journal", "journaltitle", "booktitle", "institution"),
            url=get("url"),
            abstract=get("abstract"),
            kind=type_field if _kind(type_field) != "journal_article" else entry_type,
        ))
    return records


def _csv_authors(value: str) -> list[str]:
    if ";" in value or "|" in value:
        names = re.split(r"[;|]", value)
    else:
        names = value.split(",")
        # 'Jane Doe, John Roe' is two people; 'Doe, Jane' is one.
        if not all(" " in name.strip() for name in names):
            names = [value]
    return [_display_name(name) for name in names if name.strip()]


def _parse_csv(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff"), newline=""))
    headers = {(name or "").strip().lower() for name in reader.fieldnames or []}
    if "title" not in headers:
        raise ValueError("CSV export has no Title column")
    records = []
    for row in reader:
        values = {k.strip().lower(): v for k, v in row.items() if k is not None and v and v.strip()}
        if not values:
            continue

        def get(*names):
            return next((values[n] for n in names if n in values), None)

        records.append(_record(
            title=get("title"),
            authors=_csv_authors(get("author_names", "authors") or ""),
            year=get("year"),
            doi=get("doi"),
            venue=get("journal", "venue"),
            url=get("url"),
            abstract=get("abstract"),
            kind=get("type", "kind", "item type", "document type", "publication type"),
        ))
    return records


_PARSERS = {".ris": parse_ris, ".bib": parse_bibtex, ".bibtex": parse_bibtex, ".csv": _parse_csv}


SUPPORTED_SUFFIXES = tuple(_PARSERS)


def _title_key(title: str) -> str:
    return "".join(char for char in title.casefold() if char.isalnum())


def _same_title(a: str, b: str) -> bool:
    a, b = _title_key(a), _title_key(b)
    return bool(a and b) and (a == b or difflib.SequenceMatcher(None, a, b).ratio() >= _TITLE_MATCH_RATIO)


def _numerals(title: str) -> list[str]:
    """The numbers and roman numerals in a title: what tells 'Part I' from 'Part II'."""
    tokens = re.findall(r"\d+|[^\W\d_]+", title.casefold())
    return sorted(t for t in tokens if t.isdigit() or _ROMAN_RE.fullmatch(t))


def _surnames(authors: list[str]) -> set[str]:
    surnames = set()
    for author in authors:
        folded = unicodedata.normalize("NFKD", author.split(",")[0].casefold())
        words = re.findall(r"[^\W\d_]+", "".join(c for c in folded if not unicodedata.combining(c)))
        # Initials and suffixes are not surnames ('Doe J.', 'Jane Doe Jr.').
        words = [w for w in words if len(w) > 1 and w not in _NAME_SUFFIXES]
        if words:
            surnames.add(words[-1])
    return surnames


def _same_work(candidate: Candidate, work: discovery.Work) -> bool:
    """A similar title, the same numerals, and no disagreement on year or authors where both have them."""
    if not _same_title(candidate.title, work.title) or _numerals(candidate.title) != _numerals(work.title):
        return False
    if candidate.year and work.year and abs(candidate.year - work.year) > 1:
        return False
    ours, theirs = _surnames(candidate.authors), _surnames(work.authors)
    return not (ours and theirs) or bool(ours & theirs)


class FileImportAdapter:
    supports = frozenset({"topic"})
    returns_abstracts = True
    has_citation_graph = False

    def __init__(self, path: str | Path, label: str, mailto: str, enrich: bool = True):
        self.path = Path(path)
        self.name = f"file:{label}"
        self.mailto = mailto
        self.enrich = enrich
        self.skipped_records = 0  # records without a readable title, from the last search

    def search(self, query: Query, batch_size: int) -> Iterator[Candidate]:
        """Yields every titled record in the file, whatever the query asks for."""
        self.skipped_records = 0
        records = self._read()
        found_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for record in records:
            if record["title"] is None:
                self.skipped_records += 1
                continue
            candidate = Candidate(
                title=record["title"],
                authors=record["authors"],
                year=record["year"],
                abstract=record["abstract"],
                doi=record["doi"],
                urls=[record["url"]] if record["url"] else [],
                source=self.name,
                kind=record["kind"],
                query_label=query.label or None,
                found_at=found_at,
            )
            if self.enrich and not (candidate.doi and candidate.abstract):
                self._enrich(candidate)
            yield candidate
        if self.skipped_records:
            print(f"WARNING: {self.name}: skipped {self.skipped_records} record(s) with no readable title.")
        if self.skipped_records == len(records):
            print(f"WARNING: {self.name}: no records found in {self.path}.")

    def _read(self) -> list[dict]:
        parser = _PARSERS.get(self.path.suffix.lower())
        if parser is None:
            raise ValueError(f"unsupported export type {self.path.suffix!r}; use .ris, .bib or .csv")
        data = self.path.read_bytes()
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:  # spreadsheet exports on Windows
            text = data.decode("cp1252", errors="replace")
        return parser(text)

    def _enrich(self, candidate: Candidate) -> None:
        """Fills a missing DOI or abstract from a lookup that is the same work; otherwise leaves it as read."""
        lookups = []
        if candidate.doi:
            lookups.append((discovery.resolve_work_by_doi, candidate.doi))
        lookups.append((discovery.resolve_work_by_title, candidate.title))
        lookups.append((discovery.resolve_work_by_title_crossref, candidate.title))
        for lookup, key in lookups:
            # Crossref supplies no abstract, so it is only worth asking for a DOI.
            if candidate.doi and (candidate.abstract or lookup is discovery.resolve_work_by_title_crossref):
                return
            try:
                work = lookup(key, self.mailto)
            except Exception as exc:  # one bad lookup must not end the import
                print(scrub(f"WARNING: {self.name}: lookup failed for {candidate.title!r}: {type(exc).__name__}: {exc}"))
                continue
            if work is None or not _same_work(candidate, work):
                continue
            if candidate.doi and work.doi and candidate.doi.lower() != work.doi.lower():
                continue  # same title, different document (e.g. a working-paper version)
            candidate.doi = candidate.doi or work.doi
            candidate.abstract = candidate.abstract or work.abstract
            candidate.openalex_id = candidate.openalex_id or work.openalex_id or None
            candidate.oa_url = candidate.oa_url or work.oa_url
            candidate.is_oa = candidate.is_oa or work.is_oa
