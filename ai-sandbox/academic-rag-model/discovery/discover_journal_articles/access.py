"""
access.py
Full-text resolution per spec S1/S3/S6: Unpaywall -> Semantic Scholar ->
CORE.ac.uk (all three open-access discovery; Semantic Scholar and
CORE.ac.uk added 2026-09-02/03 since Unpaywall's own OA-repository
coverage is incomplete) -> arXiv (preprints). Papers none of these can
reach are reported as needs_manual. CORE.ac.uk requires a free API key
(CORE_API_KEY) registered at core.ac.uk/services/api -- skipped
silently when unset. Columbia's own
Academic Commons repository was considered as a fourth tier alongside
CORE.ac.uk but deliberately not built: it has no single-DOI lookup API
(OAI-PMH is harvest-only; its REST API's search shape is undocumented),
and its content is already harvested into CORE.ac.uk's own index, so a
dedicated integration would add real engineering cost for likely
redundant coverage. A response that isn't actually application/pdf (a
login or landing page) is never written to disk. Zenodo file links are the
one exception on the label (_labelled_pdf); their bytes are still checked.

An institutional-proxy (EZProxy) tier and its download pacing were removed
2026-12-07: the tier never worked in practice and implied that gated papers
could be fetched. Gated papers now end as needs_manual.
"""
from __future__ import annotations

import html
import ipaddress
import re
import socket
import time
from http.cookiejar import CookieJar
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from requests.cookies import RequestsCookieJar

from discovery.discover_journal_articles.candidate import Candidate
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.http_utils import (
    FetchError,
    fetch_with_retries,
    is_pdf_response,
    is_valid_pdf_bytes,
)

_UNPAYWALL_BASE = "https://api.unpaywall.org/v2"
_SEMANTIC_SCHOLAR_BASE = "https://api.semanticscholar.org/graph/v1/paper"
_ZENODO_BASE = "https://zenodo.org/api/records"
_ZENODO_FILE_PATH_RE = re.compile(r"/(api/)?records/\d+/files/")
_ZENODO_DOI_RE = re.compile(r"10\.5281/zenodo\.(\d+)", re.IGNORECASE)
_CORE_BASE = "https://api.core.ac.uk/v3/search/works"

# Confirmed live 2026-09-03: a real CORE.ac.uk downloadUrl 403'd with
# requests' own default User-Agent -- a Cloudflare "Just a moment..."
# bot challenge -- but succeeded with a real browser User-Agent string. Every download
# (not just CORE's) sends one now, since a default python-requests/x.x
# UA is exactly the kind of fingerprint this class of block targets.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)


@dataclass
class AccessResult:
    status: str  # "fetched" or "needs_manual"
    content: bytes | None = None
    tier: str | None = None
    # Why nothing was fetched: "paywall", "no_file_offered", "link_dead" or "no_open_access_copy". None when a file
    # was fetched, or when a failure was transient or unclassified, so that nothing lasting can be claimed.
    reason: str | None = None
    cut_off: bool = False  # the deadline stopped the chain with URLs still untried


def _error_reason(error: FetchError) -> str:
    if error.status_code in (401, 402, 403):
        return "paywall"
    if error.status_code in (404, 410) or (error.status_code is None and error.connection_failed):
        return "link_dead"
    return "unknown"


def _chain_reason(failures: list[str]) -> str | None:
    """One reason for a whole chain of attempts."""
    if "paywall" in failures:
        return "paywall"
    if "unknown" in failures:
        return None
    return next((r for r in ("no_file_offered", "link_dead") if r in failures), "no_open_access_copy")


def _note_lookup_failure(error: FetchError, failures: list[str] | None) -> None:
    """A provider that answered 404 has no record; any other failure means the question was not answered."""
    if failures is not None and error.status_code != 404:
        failures.append("unknown")


def try_unpaywall(doi: str | None, mailto: str, failures: list[str] | None = None) -> str | None:
    if not doi:
        return None
    try:
        response = fetch_with_retries("GET", f"{_UNPAYWALL_BASE}/{doi}", params={"email": mailto})
    except FetchError as err:
        # A DOI Unpaywall doesn't recognize returns 404 -- a permanent,
        # non-retryable failure, not a bug -- just no OA record for it.
        _note_lookup_failure(err, failures)
        return None
    if response.status_code != 200:
        return None
    return (response.json().get("best_oa_location") or {}).get("url_for_pdf")


def try_zenodo(doi: str | None, failures: list[str] | None = None) -> str | None:
    """The PDF of an open Zenodo record, for a Zenodo DOI. Its DOI record has no file link and the services below
    often have none either. Of several PDFs the largest is taken, as the others are usually annexes."""
    match = _ZENODO_DOI_RE.fullmatch(doi or "")
    if not match:
        return None
    try:
        response = fetch_with_retries("GET", f"{_ZENODO_BASE}/{match.group(1)}")
    except FetchError as err:
        _note_lookup_failure(err, failures)
        return None
    if response.status_code != 200:
        return None
    record = response.json()
    if (record.get("metadata") or {}).get("access_right") != "open":
        return None
    pdfs = [f for f in record.get("files") or [] if (f.get("key") or "").lower().endswith(".pdf")]
    if not pdfs:
        return None
    return (max(pdfs, key=lambda f: f.get("size") or 0).get("links") or {}).get("self")


def try_semantic_scholar(doi: str | None, failures: list[str] | None = None) -> str | None:
    """A second, independent free OA-discovery source alongside
    Unpaywall -- real API, not scraping, no bot-detection risk. Added
    2026-09-02 since Unpaywall's own OA-repository coverage is
    incomplete; Semantic Scholar's crawl sometimes catches a green-OA
    copy Unpaywall hasn't indexed."""
    if not doi:
        return None
    try:
        response = fetch_with_retries(
            "GET", f"{_SEMANTIC_SCHOLAR_BASE}/DOI:{doi}", params={"fields": "openAccessPdf"},
        )
    except FetchError as err:
        _note_lookup_failure(err, failures)
        return None
    if response.status_code != 200:
        return None
    return (response.json().get("openAccessPdf") or {}).get("url")


def try_core(doi: str | None, api_key: str | None, failures: list[str] | None = None) -> str | None:
    """A third, independent free OA-discovery source alongside Unpaywall
    and Semantic Scholar. Requires a free API key (CORE_API_KEY,
    registered at core.ac.uk/services/api) -- skipped entirely when unset. Returns the first
    result's direct downloadUrl, falling back to the first entry in
    sourceFulltextUrls when downloadUrl is absent."""
    if not doi or not api_key:
        return None
    try:
        response = fetch_with_retries(
            "GET", _CORE_BASE, params={"q": f'doi:"{doi}"'}, headers={"Authorization": f"Bearer {api_key}"},
        )
    except FetchError as err:
        _note_lookup_failure(err, failures)
        return None
    if response.status_code != 200:
        return None
    results = response.json().get("results") or []
    if not results:
        return None
    result = results[0]
    return result.get("downloadUrl") or next(iter(result.get("sourceFulltextUrls") or []), None)


def try_arxiv_url(arxiv_id: str | None) -> str | None:
    if not arxiv_id:
        return None
    return f"https://arxiv.org/pdf/{arxiv_id}.pdf"


# Both attribute orders occur in the wild (name before content, and the reverse).
_CITATION_PDF_META = (
    re.compile(r'''<meta[^>]+name=["']citation_pdf_url["'][^>]+content=["']([^"']+)["']''', re.IGNORECASE),
    re.compile(r'''<meta[^>]+content=["']([^"']+)["'][^>]+name=["']citation_pdf_url["']''', re.IGNORECASE),
)


def _citation_pdf_url(response) -> str | None:
    """The direct-PDF link a publisher landing page advertises in its <meta name="citation_pdf_url"> tag (the
    Highwire/Google Scholar convention, used by PLOS, BMJ, Springer and others), resolved against the page URL.
    OpenAlex often lists the landing page, not the PDF, as a paper's open-access location (confirmed live
    2026-11-11: PLOS ONE returned a normal 200 HTML page whose tag pointed at the PDF)."""
    try:
        text = response.text
    except Exception:
        return None
    if not isinstance(text, str):
        return None
    for pattern in _CITATION_PDF_META:
        match = pattern.search(text)
        if match:
            try:
                return urljoin(getattr(response, "url", "") or "", html.unescape(match.group(1)).strip())
            except ValueError:  # not a URL
                return None
    return None


_MAX_FOLLOW_REDIRECTS = 10  # publisher chains through doi.org run to several hops


def _address_is_public(address) -> bool:
    return not (
        address.is_private or address.is_loopback or address.is_link_local or address.is_reserved
        or address.is_multicast or address.is_unspecified or not address.is_global
        or getattr(address, "is_site_local", False)  # fec0::/10, which only IPv6 addresses report
    )


def _is_public_http_url(url: str) -> bool:
    """True only for an http(s) URL whose host is not localhost and whose every resolved address is public. For
    links from page content or imported lists, which are untrusted. A DNS answer can change between this check and the connect
    (rebinding); closing that needs pinning the connection to the validated address, which this does not do."""
    if not isinstance(url, str) or "\\" in url:  # urlparse and the HTTP client disagree about which host a backslash leaves
        return False
    try:
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    if parsed.scheme not in ("http", "https") or not host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        return _address_is_public(ipaddress.ip_address(host))
    except ValueError:
        pass  # a hostname: resolve it
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, ValueError):
        return False
    try:
        return bool(infos) and all(_address_is_public(ipaddress.ip_address(info[4][0])) for info in infos)
    except ValueError:
        return False


def _resolves(url: str) -> bool:
    try:
        socket.getaddrinfo((urlparse(url).hostname or "").rstrip("."), None)
    except (OSError, ValueError):
        return False
    return True


def _public_after_lookup_retries(url: str) -> bool | None:
    """_is_public_http_url, giving a host that does not resolve two more tries. None when it never resolves."""
    for delay in (1, 2, 0):
        if _is_public_http_url(url):
            return True
        if not (isinstance(url, str) and url.startswith(("http://", "https://"))) or _resolves(url):
            return _is_public_http_url(url)
        time.sleep(delay)
    return None


def _get_checked(url: str, failures: list[str]):
    """GET a URL someone else supplied (a provider, a page or an imported list), without credentials, following at
    most _MAX_FOLLOW_REDIRECTS redirects by hand so the URL and every Location are validated (requests would
    otherwise follow them unchecked). Cookies set along the way are kept, scoped to their own hosts. The final
    response, or None with why appended to `failures`."""
    cookies = RequestsCookieJar()
    for _ in range(_MAX_FOLLOW_REDIRECTS + 1):
        public = _public_after_lookup_retries(url)
        if public is None:
            failures.append("link_dead")
            return None
        if not public:
            break
        try:
            response = fetch_with_retries(
                "GET", url, headers={"User-Agent": _USER_AGENT}, timeout=30, allow_redirects=False,
                cookies=cookies,
            )
            if isinstance(response.cookies, CookieJar):
                cookies.update(response.cookies)
            location = response.headers.get("Location")
            if response.status_code not in (301, 302, 303, 307, 308) or not location:
                return response
            try:  # headers are read as latin-1; servers that put UTF-8 in Location mean UTF-8, as requests assumes
                location = location.encode("latin-1").decode("utf-8")
            except UnicodeError:
                pass
            url = urljoin(url, location)
        except FetchError as err:
            failures.append(_error_reason(err))
            return None
        except ValueError:  # a Location that is not a URL
            break
    failures.append("unknown")
    return None


def _labelled_pdf(response, url: str) -> bool:
    """Whether the response to `url` is offered as a PDF. Zenodo labels its record files
    application/octet-stream, so for those links only that label is enough; the bytes are checked either way."""
    if is_pdf_response(response):
        return True
    parts = urlparse(url)
    return (parts.scheme == "https" and parts.hostname == "zenodo.org"
            and bool(_ZENODO_FILE_PATH_RE.match(parts.path))
            and "application/octet-stream" in response.headers.get("Content-Type", "").lower())


def _pdf_content(response, url: str, failures: list[str]) -> bytes | None:
    if response.status_code != 200:
        failures.append("unknown")
        return None
    if not _labelled_pdf(response, url) or not is_valid_pdf_bytes(response.content):
        failures.append("no_file_offered")
        return None
    return response.content


def _fetch_followup_pdf(url: str, failures: list[str]) -> bytes | None:
    """Fetches a page-advertised PDF link; it comes from page content, so it is always checked."""
    response = _get_checked(url, failures)
    return None if response is None else _pdf_content(response, url, failures)


def _download(url: str, failures: list[str] | None = None, _follow_landing: bool = True) -> bytes | None:
    """The PDF at url, or None with why appended to `failures`. The URL and each redirect from it must be a public
    address. A refused or failed download simply leaves the caller to try its next tier."""
    failures = [] if failures is None else failures
    response = _get_checked(url, failures)
    if response is None:
        return None
    if response.status_code == 200 and not _labelled_pdf(response, url) and _follow_landing:
        # A landing page, not a PDF: follow its advertised PDF link once, without credentials. Bot-blocking publishers still fail here and fall through to the
        # next tier / needs_manual exactly as before.
        pdf_url = _citation_pdf_url(response)
        if pdf_url and pdf_url != url:
            return _fetch_followup_pdf(pdf_url, failures)
        failures.append("no_file_offered")
        return None
    return _pdf_content(response, url, failures)


def _oa_candidates(work: Work, mailto: str, core_api_key: str | None, failures: list[str]):
    """Lazily yields (tier_name, url) pairs in provider-preference order.
    Each try_*() call only runs once the generator is advanced past the
    previous yield -- a successful early tier never queries a later one,
    but a *failed download* of an early tier's URL (handled by the
    caller) resumes this generator to fetch the next candidate, instead
    of giving up after the first present-but-broken URL (the audit's
    core finding)."""
    if work.oa_url:
        yield "open_access", work.oa_url
    url = try_zenodo(work.doi, failures)
    if url:
        yield "zenodo", url
    url = try_unpaywall(work.doi, mailto, failures)
    if url:
        yield "unpaywall", url
    url = try_semantic_scholar(work.doi, failures)
    if url:
        yield "semantic_scholar", url
    url = try_core(work.doi, core_api_key, failures)
    if url:
        yield "core", url


def resolve_full_text(
    work: Work | Candidate, mailto: str, core_api_key: str | None = None, deadline: float | None = None,
) -> AccessResult:
    """deadline, when given, is a time.monotonic() timestamp checked
    before each individual download attempt -- A.5's per-run budget was
    previously only checked between papers in discover.py's own loop, so
    one paper's full OA+arXiv chain under sustained 429s could
    still run well past the budget before the next check."""
    def _deadline_exhausted() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    seen_urls: set[str] = set()
    failures: list[str] = []
    cut_off = False
    for tier, url in _oa_candidates(work, mailto, core_api_key, failures):
        if url in seen_urls:
            continue
        seen_urls.add(url)
        if _deadline_exhausted():
            cut_off = True
            break
        content = _download(url, failures)
        if content:
            return AccessResult(status="fetched", content=content, tier=tier)

    arxiv_url = try_arxiv_url(work.arxiv_id)
    if arxiv_url and not cut_off:
        if _deadline_exhausted():
            cut_off = True
        else:
            content = _download(arxiv_url, failures)
            if content:
                return AccessResult(status="fetched", content=content, tier="arxiv")

    if cut_off:
        return AccessResult(status="needs_manual", cut_off=True)
    return AccessResult(status="needs_manual", reason=_chain_reason(failures))
