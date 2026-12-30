import unittest
from unittest.mock import MagicMock, patch

import pytest

from discovery.discover_journal_articles.access import (
    AccessResult,
    resolve_full_text,
    try_arxiv_url,
    try_core,
    try_semantic_scholar,
    try_unpaywall,
    try_zenodo,
)
from discovery.discover_journal_articles.discovery import Work
from discovery.discover_journal_articles.http_utils import FetchError


@pytest.fixture(autouse=True)
def _every_host_is_public():
    """Downloads resolve their host; tests use made-up hosts and no network. Tests of the check patch over this."""
    with patch("discovery.discover_journal_articles.access.socket.getaddrinfo",
               return_value=[(2, 1, 6, "", ("93.184.216.34", 0))]):
        yield


def _work(doi="10.1/abc", oa_url=None, arxiv_id=None):
    return Work(
        openalex_id="W1", doi=doi, title="T", authors=[], year=2024, abstract=None,
        oa_url=oa_url, arxiv_id=arxiv_id,
    )


def _real_pdf_bytes() -> bytes:
    # A real, pypdf-parseable PDF -- Task 1 (is_valid_pdf_bytes) now
    # requires the downloaded body to actually open, not just start with
    # "%PDF-", so fixture content for a successful download must be real.
    import io
    from pypdf import PdfWriter
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


_REAL_PDF_BYTES = _real_pdf_bytes()


def _pdf_response(content=None):
    return MagicMock(status_code=200, headers={"Content-Type": "application/pdf"}, content=content or _REAL_PDF_BYTES)


def _html_response():
    return MagicMock(status_code=200, headers={"Content-Type": "text/html"}, content=b"<html>login</html>")


class TestTryUnpaywall(unittest.TestCase):
    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_returns_pdf_url(self, mock_fetch):
        response = MagicMock(status_code=200)
        response.json.return_value = {"best_oa_location": {"url_for_pdf": "https://x.com/p.pdf"}}
        mock_fetch.return_value = response
        self.assertEqual(try_unpaywall("10.1/abc", "me@example.com"), "https://x.com/p.pdf")

    def test_none_without_doi(self):
        self.assertIsNone(try_unpaywall(None, "me@example.com"))


class TestTrySemanticScholar(unittest.TestCase):
    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_returns_open_access_pdf_url(self, mock_fetch):
        response = MagicMock(status_code=200)
        response.json.return_value = {"openAccessPdf": {"url": "https://x.com/s2.pdf"}}
        mock_fetch.return_value = response
        self.assertEqual(try_semantic_scholar("10.1/abc"), "https://x.com/s2.pdf")

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_none_when_no_open_access_pdf(self, mock_fetch):
        response = MagicMock(status_code=200)
        response.json.return_value = {"openAccessPdf": None}
        mock_fetch.return_value = response
        self.assertIsNone(try_semantic_scholar("10.1/abc"))

    def test_none_without_doi(self):
        self.assertIsNone(try_semantic_scholar(None))

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_none_on_terminal_error(self, mock_fetch):
        from discovery.discover_journal_articles.http_utils import FetchError
        mock_fetch.side_effect = FetchError("not found")
        self.assertIsNone(try_semantic_scholar("10.1/unknown"))


class TestTryCore(unittest.TestCase):
    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_returns_download_url(self, mock_fetch):
        response = MagicMock(status_code=200)
        response.json.return_value = {"results": [{"downloadUrl": "https://core.ac.uk/download/123.pdf"}]}
        mock_fetch.return_value = response
        self.assertEqual(try_core("10.1/abc", "my-api-key"), "https://core.ac.uk/download/123.pdf")

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_falls_back_to_source_fulltext_urls(self, mock_fetch):
        response = MagicMock(status_code=200)
        response.json.return_value = {
            "results": [{"downloadUrl": None, "sourceFulltextUrls": ["https://example.com/repo/123.pdf"]}],
        }
        mock_fetch.return_value = response
        self.assertEqual(try_core("10.1/abc", "my-api-key"), "https://example.com/repo/123.pdf")

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_none_when_no_results(self, mock_fetch):
        response = MagicMock(status_code=200)
        response.json.return_value = {"results": []}
        mock_fetch.return_value = response
        self.assertIsNone(try_core("10.1/abc", "my-api-key"))

    def test_none_without_doi(self):
        self.assertIsNone(try_core(None, "my-api-key"))

    def test_none_without_api_key(self):
        self.assertIsNone(try_core("10.1/abc", None))

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_none_on_terminal_error(self, mock_fetch):
        from discovery.discover_journal_articles.http_utils import FetchError
        mock_fetch.side_effect = FetchError("not found")
        self.assertIsNone(try_core("10.1/unknown", "my-api-key"))

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_sends_bearer_auth_and_doi_query(self, mock_fetch):
        response = MagicMock(status_code=200)
        response.json.return_value = {"results": []}
        mock_fetch.return_value = response
        try_core("10.1/abc", "my-api-key")
        _, kwargs = mock_fetch.call_args
        self.assertEqual(kwargs["headers"], {"Authorization": "Bearer my-api-key"})
        self.assertEqual(kwargs["params"], {"q": 'doi:"10.1/abc"'})


def _zenodo_record(*files, access="open"):
    """Shaped as GET /api/records/12768 answered on 2026-12-30."""
    record = {"metadata": {"access_right": access}, "files": [
        {"key": key, "size": size, "links": {"self": f"https://zenodo.org/api/records/1/files/{key}/content"}}
        for key, size in files]}
    return MagicMock(status_code=200, json=MagicMock(return_value=record))


@patch("discovery.discover_journal_articles.access.fetch_with_retries")
class TestTryZenodo(unittest.TestCase):
    def test_gives_the_largest_pdf_of_an_open_record(self, mock_fetch):
        mock_fetch.return_value = _zenodo_record(("annex.pdf", 10), ("data.csv", 900), ("Paper.PDF", 500))
        self.assertEqual(try_zenodo("10.5281/zenodo.12768"),
                         "https://zenodo.org/api/records/1/files/Paper.PDF/content")
        self.assertEqual(mock_fetch.call_args.args, ("GET", "https://zenodo.org/api/records/12768"))

    def test_other_dois_are_not_asked_about(self, mock_fetch):
        for doi in (None, "10.1/abc", "10.5281/zenodo.12a", "10.5281/other.1"):
            self.assertIsNone(try_zenodo(doi))
        mock_fetch.assert_not_called()

    def test_nothing_from_a_record_that_is_not_open(self, mock_fetch):
        for access in ("closed", "embargoed", "restricted", None):
            mock_fetch.return_value = _zenodo_record(("paper.pdf", 5), access=access)
            self.assertIsNone(try_zenodo("10.5281/zenodo.1"))

    def test_nothing_from_a_record_without_a_pdf(self, mock_fetch):
        mock_fetch.return_value = _zenodo_record(("data.zip", 5))
        self.assertIsNone(try_zenodo("10.5281/zenodo.1"))

    def test_a_failed_lookup_is_noted(self, mock_fetch):
        mock_fetch.side_effect = FetchError("boom", status_code=500)
        failures = []
        self.assertIsNone(try_zenodo("10.5281/zenodo.1", failures))
        self.assertEqual(failures, ["unknown"])

    def test_the_chain_downloads_from_zenodo_before_asking_the_aggregators(self, mock_fetch):
        mock_fetch.return_value = _zenodo_record(("paper.pdf", 5))
        with patch("discovery.discover_journal_articles.access._download", return_value=b"%PDF-") as download:
            result = resolve_full_text(_work(doi="10.5281/zenodo.1"), "me@example.org")
        self.assertEqual((result.status, result.tier), ("fetched", "zenodo"))
        self.assertEqual(mock_fetch.call_count, 1)
        download.assert_called_once()


class TestZenodoOctetStream(unittest.TestCase):
    """Zenodo serves record files as application/octet-stream (seen 2026-12-30)."""

    def _fetched(self, url, content=_REAL_PDF_BYTES):
        response = MagicMock(status_code=200, content=content,
                             headers={"Content-Type": "application/octet-stream"})
        with patch("discovery.discover_journal_articles.access.fetch_with_retries", return_value=response), \
                patch("discovery.discover_journal_articles.access._public_after_lookup_retries", return_value=True):
            return resolve_full_text(_work(doi=None, oa_url=url), "me@example.org").content

    def test_a_zenodo_file_link_gives_the_pdf(self):
        for url in ("https://zenodo.org/api/records/1/files/p.pdf/content",
                    "https://zenodo.org/records/1/files/p.pdf?download=1"):
            self.assertEqual(self._fetched(url), _REAL_PDF_BYTES, url)

    def test_the_bytes_must_still_be_a_pdf(self):
        self.assertIsNone(self._fetched("https://zenodo.org/records/1/files/p.pdf", b"MZ not a pdf"))

    def test_other_links_still_need_the_pdf_label(self):
        for url in ("https://example.org/records/1/files/p.pdf",
                    "https://zenodo.org.example.org/records/1/files/p.pdf",
                    "http://zenodo.org/records/1/files/p.pdf",
                    "https://zenodo.org/communities/x/p.pdf"):
            self.assertIsNone(self._fetched(url), url)


class TestTryArxivUrl(unittest.TestCase):
    def test_builds_pdf_url(self):
        self.assertEqual(try_arxiv_url("2401.12345"), "https://arxiv.org/pdf/2401.12345.pdf")

    def test_none_without_id(self):
        self.assertIsNone(try_arxiv_url(None))


class TestResolveFullText(unittest.TestCase):
    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_uses_open_access_url_first(self, mock_fetch):
        mock_fetch.return_value = _pdf_response(_REAL_PDF_BYTES)
        work = _work(oa_url="https://x.com/p.pdf")

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result, AccessResult(status="fetched", content=_REAL_PDF_BYTES, tier="open_access"))

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_download_sends_a_realistic_user_agent(self, mock_fetch):
        # Confirmed live 2026-09-03: a real CORE.ac.uk downloadUrl 403'd
        # with default requests' own User-Agent (a Cloudflare "Just a
        # moment..." bot challenge) but succeeded with a real browser
        # User-Agent string -- _download() must always send one.
        mock_fetch.return_value = _pdf_response(_REAL_PDF_BYTES)
        work = _work(oa_url="https://x.com/p.pdf")

        resolve_full_text(work, "me@example.com")

        _, kwargs = mock_fetch.call_args
        self.assertIn("User-Agent", kwargs["headers"])
        self.assertNotIn("python-requests", kwargs["headers"]["User-Agent"])

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_falls_back_to_semantic_scholar_when_unpaywall_has_no_oa(self, mock_fetch):
        no_oa_response = MagicMock(status_code=200)
        no_oa_response.json.return_value = {"best_oa_location": None}
        s2_response = MagicMock(status_code=200)
        s2_response.json.return_value = {"openAccessPdf": {"url": "https://x.com/s2.pdf"}}
        mock_fetch.side_effect = [no_oa_response, s2_response, _pdf_response(_REAL_PDF_BYTES)]
        work = _work(doi="10.1/abc", oa_url=None, arxiv_id=None)

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result.tier, "semantic_scholar")
        self.assertEqual(result.content, _REAL_PDF_BYTES)

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_falls_back_to_core_when_semantic_scholar_has_no_oa(self, mock_fetch):
        no_oa_response = MagicMock(status_code=200)
        no_oa_response.json.return_value = {"best_oa_location": None}
        no_s2_response = MagicMock(status_code=200)
        no_s2_response.json.return_value = {"openAccessPdf": None}
        core_response = MagicMock(status_code=200)
        core_response.json.return_value = {"results": [{"downloadUrl": "https://core.ac.uk/download/123.pdf"}]}
        mock_fetch.side_effect = [no_oa_response, no_s2_response, core_response, _pdf_response(_REAL_PDF_BYTES)]
        work = _work(doi="10.1/abc", oa_url=None, arxiv_id=None)

        result = resolve_full_text(
            work, "me@example.com", core_api_key="my-api-key",
        )

        self.assertEqual(result.tier, "core")
        self.assertEqual(result.content, _REAL_PDF_BYTES)

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_core_skipped_without_api_key_falls_through_to_arxiv(self, mock_fetch):
        no_oa_response = MagicMock(status_code=200)
        no_oa_response.json.return_value = {"best_oa_location": None}
        no_s2_response = MagicMock(status_code=200)
        no_s2_response.json.return_value = {"openAccessPdf": None}
        mock_fetch.side_effect = [no_oa_response, no_s2_response, _pdf_response(_REAL_PDF_BYTES)]
        work = _work(doi="10.1/abc", oa_url=None, arxiv_id="2401.12345")

        result = resolve_full_text(
            work, "me@example.com", core_api_key=None,
        )

        self.assertEqual(result.tier, "arxiv")
        self.assertEqual(result.content, _REAL_PDF_BYTES)

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_falls_back_to_arxiv(self, mock_fetch):
        # doi=None short-circuits try_unpaywall() before it makes any
        # fetch_with_retries call, so the single mocked response below is
        # unambiguously the arXiv download attempt.
        mock_fetch.return_value = _pdf_response(_REAL_PDF_BYTES)
        work = _work(doi=None, oa_url=None, arxiv_id="2401.12345")

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result.tier, "arxiv")
        self.assertEqual(result.content, _REAL_PDF_BYTES)

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_falls_through_to_next_oa_provider_when_first_oa_url_fails_download(self, mock_fetch):
        # The audit's core finding: a present-but-broken oa_url must not
        # block trying Unpaywall/Semantic Scholar/CORE -- only an
        # exhausted provider list reaches needs_manual.
        broken_oa_download = _html_response()
        unpaywall_lookup = MagicMock(status_code=200)
        unpaywall_lookup.json.return_value = {"best_oa_location": {"url_for_pdf": "https://x.com/unpaywall.pdf"}}
        mock_fetch.side_effect = [broken_oa_download, unpaywall_lookup, _pdf_response(_REAL_PDF_BYTES)]
        work = _work(doi="10.1/abc", oa_url="https://x.com/broken.pdf")

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result.tier, "unpaywall")
        self.assertEqual(result.content, _REAL_PDF_BYTES)

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_does_not_redownload_a_url_already_tried_by_an_earlier_provider(self, mock_fetch):
        same_url = "https://x.com/shared.pdf"
        broken_download = _html_response()
        unpaywall_lookup = MagicMock(status_code=200)
        unpaywall_lookup.json.return_value = {"best_oa_location": {"url_for_pdf": same_url}}
        no_s2 = MagicMock(status_code=200)
        no_s2.json.return_value = {"openAccessPdf": None}
        mock_fetch.side_effect = [broken_download, unpaywall_lookup, no_s2]
        work = _work(doi="10.1/abc", oa_url=same_url)

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result.status, "needs_manual")
        # oa_url download + unpaywall lookup + semantic_scholar lookup = 3 --
        # same_url must never be re-downloaded a second time via unpaywall.
        self.assertEqual(mock_fetch.call_count, 3)

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_html_response_never_written_falls_through_to_needs_manual(self, mock_fetch):
        mock_fetch.return_value = _html_response()
        work = _work(oa_url="https://x.com/p.pdf")

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result.status, "needs_manual")
        self.assertIsNone(result.content)

    def test_needs_manual_without_any_viable_tier(self):
        work = _work(doi=None, oa_url=None, arxiv_id=None)

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result, AccessResult(status="needs_manual", reason="no_open_access_copy"))

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_pdf_content_type_with_non_pdf_bytes_is_rejected(self, mock_fetch):
        # A host that mislabels an error page as application/pdf must not
        # produce a "fetched" result just because the header looked right.
        fake_pdf = MagicMock(status_code=200, headers={"Content-Type": "application/pdf"}, content=b"not a pdf")
        mock_fetch.return_value = fake_pdf
        work = _work(doi=None, oa_url="https://x.com/p.pdf")

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result.status, "needs_manual")

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_terminal_http_error_falls_through_instead_of_crashing(self, mock_fetch):
        # Confirmed live 2026-09-02: a real OA link (aeaweb.org) returned a
        # permanent 403. fetch_with_retries() raises FetchError for a
        # non-retryable status like this rather than returning a response
        # -- _download() must catch that and treat it as "this tier
        # failed," not let it crash the whole run.
        from discovery.discover_journal_articles.http_utils import FetchError
        mock_fetch.side_effect = FetchError("GET https://x.com/p.pdf failed with status 403 after 3 attempts")
        work = _work(oa_url="https://x.com/p.pdf")

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result.status, "needs_manual")
        self.assertIsNone(result.content)

    @patch("discovery.discover_journal_articles.access.time.monotonic")
    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_deadline_exhausted_mid_chain_stops_before_the_next_download(
        self, mock_fetch, mock_monotonic
    ):
        # Confirmed real (code review finding, 2026-10-15): the per-run
        # time budget (A.5) was only checked between papers in
        # discover.py's loop -- one paper's own OA -> arXiv
        # chain under sustained 429s could run arbitrarily long before
        # the next check. resolve_full_text() must honor a deadline
        # between its own tiers too, not just let the caller stop
        # between papers.
        mock_fetch.return_value = _pdf_response(_REAL_PDF_BYTES)
        mock_monotonic.return_value = 1000.0  # already past the deadline
        work = _work(doi="10.1/abc", oa_url="https://x.com/p.pdf", arxiv_id="1234.5678")

        result = resolve_full_text(
            work, "me@example.com", deadline=999.0,
        )

        self.assertEqual(result.status, "needs_manual")
        self.assertTrue(result.cut_off)
        mock_fetch.assert_not_called()


class TestLandingPageFallback(unittest.TestCase):
    def setUp(self):
        patcher = patch("discovery.discover_journal_articles.access.socket.getaddrinfo",
                        return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
        patcher.start()
        self.addCleanup(patcher.stop)

    """OpenAlex often lists a publisher landing page as the OA location; its citation_pdf_url meta tag points at
    the real PDF (confirmed live 2026-11-11 for PLOS ONE)."""

    @staticmethod
    def _landing(html, url="https://journals.example.org/article?id=1"):
        return MagicMock(status_code=200, headers={"Content-Type": "text/html"}, text=html, url=url, content=html.encode())

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_follows_citation_pdf_url_once(self, mock_fetch):
        page = self._landing('<meta name="citation_pdf_url" content="/article/file?id=1&amp;type=printable">')
        mock_fetch.side_effect = [page, _pdf_response()]
        work = _work(oa_url="https://doi.org/10.1/abc")

        result = resolve_full_text(work, "me@example.com")

        self.assertEqual(result, AccessResult(status="fetched", content=_REAL_PDF_BYTES, tier="open_access"))
        self.assertEqual(mock_fetch.call_args_list[1].args[1], "https://journals.example.org/article/file?id=1&type=printable")

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_reversed_attribute_order(self, mock_fetch):
        page = self._landing('<meta content="https://cdn.example.org/p.pdf" name="citation_pdf_url" />')
        mock_fetch.side_effect = [page, _pdf_response()]
        result = resolve_full_text(_work(oa_url="https://doi.org/10.1/abc"), "me@example.com")
        self.assertEqual(result.status, "fetched")

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_never_follows_a_second_landing_page(self, mock_fetch):
        page = self._landing('<meta name="citation_pdf_url" content="https://x.org/next">')
        mock_fetch.return_value = page  # every URL, including the followed link, is another landing page
        result = resolve_full_text(_work(oa_url="https://doi.org/10.1/abc"), "me@example.com")
        self.assertEqual(result.status, "needs_manual")  # terminates: the hop is followed once, never chained

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_landing_page_without_the_tag_is_needs_manual(self, mock_fetch):
        mock_fetch.return_value = self._landing("<html>no pdf link here</html>")
        result = resolve_full_text(_work(oa_url="https://doi.org/10.1/abc"), "me@example.com")
        self.assertEqual(result.status, "needs_manual")

class TestLandingPageFollowSafety(unittest.TestCase):
    """The advertised PDF link is page-controlled: no credentials, no internal targets, redirects re-checked."""

    def test_refuses_internal_and_non_http_targets(self):
        from discovery.discover_journal_articles.access import _is_public_http_url
        for bad in (
            "http://127.0.0.1/p.pdf", "http://localhost/p.pdf", "http://10.0.0.5/p.pdf",
            "http://169.254.169.254/latest", "http://[::1]/p.pdf", "file:///etc/passwd", "ftp://a.org/p.pdf",
        ):
            self.assertFalse(_is_public_http_url(bad), bad)

    @patch("discovery.discover_journal_articles.access.socket.getaddrinfo")
    def test_hostname_resolving_to_private_address_refused(self, mock_dns):
        from discovery.discover_journal_articles.access import _is_public_http_url
        mock_dns.return_value = [(2, 1, 6, "", ("192.168.1.10", 0))]
        self.assertFalse(_is_public_http_url("https://rebind.example.org/p.pdf"))
        mock_dns.return_value = [(2, 1, 6, "", ("93.184.216.34", 0)), (2, 1, 6, "", ("10.0.0.1", 0))]
        self.assertFalse(_is_public_http_url("https://mixed.example.org/p.pdf"))
        mock_dns.return_value = [(2, 1, 6, "", ("93.184.216.34", 0))]
        self.assertTrue(_is_public_http_url("https://ok.example.org/p.pdf"))

    @patch("discovery.discover_journal_articles.access.socket.getaddrinfo",
           return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])

    @patch("discovery.discover_journal_articles.access.fetch_with_retries")
    def test_redirect_to_internal_address_is_refused(self, mock_fetch, mock_dns):
        from discovery.discover_journal_articles.access import _download
        page = MagicMock(status_code=200, headers={"Content-Type": "text/html"}, url="https://a.org/x",
                         text='<meta name="citation_pdf_url" content="https://a.org/p.pdf">', content=b"")
        redirect = MagicMock(status_code=302, headers={"Location": "http://169.254.169.254/latest"}, content=b"")
        mock_fetch.side_effect = [page, redirect]
        self.assertIsNone(_download("https://a.org/x"))
        self.assertEqual(mock_fetch.call_count, 2)  # landing + first hop; the internal Location is never fetched
        self.assertFalse(mock_fetch.call_args_list[1].kwargs.get("allow_redirects", True))


class TestFailureReason(unittest.TestCase):
    def _reason(self, *responses, **work_fields):
        with patch("discovery.discover_journal_articles.access.fetch_with_retries", side_effect=list(responses)):
            return resolve_full_text(_work(**{"doi": None, **work_fields}), "me@example.com").reason

    @staticmethod
    def _error(status, **kwargs):
        from discovery.discover_journal_articles.http_utils import FetchError
        return FetchError("failed", status_code=status, **kwargs)

    def test_refused_download_is_a_paywall(self):
        for status in (401, 402, 403):
            self.assertEqual(self._reason(self._error(status), oa_url="https://x.com/p.pdf"), "paywall", status)

    def test_missing_or_unreachable_is_link_dead(self):
        for status in (404, 410):
            self.assertEqual(self._reason(self._error(status), oa_url="https://x.com/p.pdf"), "link_dead", status)
        unreachable = self._error(None, connection_failed=True)
        self.assertEqual(self._reason(unreachable, oa_url="https://x.com/p.pdf"), "link_dead")

    def test_a_transient_or_unclassified_failure_has_no_reason(self):
        for status in (400, 429, 500, 503, None):  # None without connection_failed: a timeout
            self.assertIsNone(self._reason(self._error(status), oa_url="https://x.com/p.pdf"), status)

    def test_a_transient_failure_beats_every_reason_but_paywall(self):
        for other, expected in ((404, None), (403, "paywall")):
            reason = self._reason(self._error(503), self._error(other), oa_url="https://x.com/p.pdf",
                                  arxiv_id="2401.1")
            self.assertEqual(reason, expected, other)
        self.assertIsNone(self._reason(self._error(429), _html_response(), oa_url="https://x.com/p",
                                       arxiv_id="2401.1"))

    def test_a_lookup_that_could_not_be_made_is_not_no_open_access_copy(self):
        no_s2 = MagicMock(status_code=200)
        no_s2.json.return_value = {"openAccessPdf": None}
        self.assertIsNone(self._reason(self._error(429), no_s2, doi="10.1/abc"))
        self.assertEqual(self._reason(self._error(404), no_s2, doi="10.1/abc"), "no_open_access_copy")

    def test_a_page_that_is_not_a_pdf_offers_no_file(self):
        self.assertEqual(self._reason(_html_response(), oa_url="https://x.com/p"), "no_file_offered")

    def test_paywall_outweighs_a_dead_link_elsewhere_in_the_chain(self):
        reason = self._reason(self._error(404), self._error(403), oa_url="https://x.com/p.pdf", arxiv_id="2401.1")
        self.assertEqual(reason, "paywall")

    def test_no_candidate_url(self):
        self.assertEqual(self._reason(), "no_open_access_copy")

    def test_a_fetched_result_has_no_reason(self):
        self.assertIsNone(self._reason(_pdf_response(), oa_url="https://x.com/p.pdf"))


def _redirect(location):
    return MagicMock(status_code=302, headers={"Location": location}, content=b"")


@patch("discovery.discover_journal_articles.access.socket.getaddrinfo",
       return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
@patch("discovery.discover_journal_articles.access.fetch_with_retries")
class TestUntrustedUrls(unittest.TestCase):
    def _resolve(self, url, **kwargs):
        return resolve_full_text(_work(doi=None, oa_url=url), "me@example.com", **kwargs)

    def test_non_public_urls_are_never_requested(self, mock_fetch, mock_dns):
        for url in ("file:///etc/passwd", "http://10.0.0.5/p.pdf", "http://localhost/p.pdf", "http://100.64.0.1/p.pdf",
                    "http://[::1]/p.pdf", "http://127.0.0.1\\@example.org/p.pdf", "http://[bad/p.pdf"):
            self.assertEqual(self._resolve(url).status, "needs_manual", url)
        mock_fetch.assert_not_called()

    def test_a_redirect_to_a_private_address_is_not_followed(self, mock_fetch, mock_dns):
        mock_fetch.side_effect = [_redirect("http://127.0.0.1/p.pdf")]
        result = self._resolve("https://ok.example.org/p.pdf")
        self.assertEqual((result.status, result.reason), ("needs_manual", None))
        self.assertEqual(mock_fetch.call_count, 1)
        self.assertFalse(mock_fetch.call_args.kwargs["allow_redirects"])

    def test_a_public_redirect_is_followed(self, mock_fetch, mock_dns):
        mock_fetch.side_effect = [_redirect("/q.pdf"), _pdf_response()]
        self.assertEqual(self._resolve("https://ok.example.org/p.pdf").status, "fetched")
        self.assertEqual(mock_fetch.call_args_list[1].args[1], "https://ok.example.org/q.pdf")

    def test_redirects_are_bounded(self, mock_fetch, mock_dns):
        mock_fetch.return_value = _redirect("https://ok.example.org/loop")
        self.assertEqual(self._resolve("https://ok.example.org/p.pdf").status, "needs_manual")
        self.assertEqual(mock_fetch.call_count, 11)

    def test_the_landing_page_follow_up_is_checked_too(self, mock_fetch, mock_dns):
        page = MagicMock(status_code=200, headers={"Content-Type": "text/html"}, url="https://a.org/x",
                         text='<meta name="citation_pdf_url" content="http://127.0.0.1/p.pdf">', content=b"")
        mock_fetch.side_effect = [page]
        self.assertEqual(self._resolve("https://a.org/x").status, "needs_manual")
        self.assertEqual(mock_fetch.call_count, 1)
        self.assertFalse(mock_fetch.call_args.kwargs["allow_redirects"])


class TestFetchErrorKind(unittest.TestCase):
    def test_only_a_non_timeout_connection_failure_is_marked(self):
        import requests
        from discovery.discover_journal_articles.http_utils import FetchError, fetch_with_retries
        for error, expected in ((requests.ConnectionError(), True), (requests.ConnectTimeout(), False),
                                (requests.ReadTimeout(), False), (requests.TooManyRedirects(), False)):
            with patch("discovery.discover_journal_articles.http_utils.requests.request", side_effect=error):
                with self.assertRaises(FetchError) as caught:
                    fetch_with_retries("GET", "https://x.com", retries=1)
            self.assertEqual(caught.exception.connection_failed, expected, type(error).__name__)


def test_a_site_local_ipv6_address_is_not_public():
    from discovery.discover_journal_articles.access import _is_public_http_url
    assert not _is_public_http_url("http://[fec0::1]/p.pdf")
    assert _is_public_http_url("http://[2606:4700:4700::1111]/p.pdf")


if __name__ == "__main__":
    unittest.main()


@patch("discovery.discover_journal_articles.access.socket.getaddrinfo",
       return_value=[(2, 1, 6, "", ("93.184.216.34", 0))])
@patch("discovery.discover_journal_articles.access.fetch_with_retries")
class TestEveryDownloadIsChecked(unittest.TestCase):
    """OpenAlex and provider links are third-party too: each hop must be a public address."""

    def _resolve(self, url="https://ok.example.org/p.pdf"):
        return resolve_full_text(_work(doi=None, oa_url=url), "me@example.com")

    def test_a_provider_redirect_to_a_private_address_is_not_followed(self, mock_fetch, mock_dns):
        mock_fetch.side_effect = [_redirect("http://127.0.0.1/p.pdf")]
        self.assertEqual(self._resolve().status, "needs_manual")
        self.assertEqual(mock_fetch.call_count, 1)
        self.assertFalse(mock_fetch.call_args.kwargs["allow_redirects"])

    def test_a_private_provider_url_is_never_requested(self, mock_fetch, mock_dns):
        self.assertEqual(self._resolve("http://10.0.0.5/p.pdf").status, "needs_manual")
        mock_fetch.assert_not_called()

    def test_a_long_publisher_redirect_chain_still_downloads(self, mock_fetch, mock_dns):
        hops = [_redirect(f"https://ok.example.org/{n}") for n in range(8)]
        mock_fetch.side_effect = [*hops, _pdf_response()]
        self.assertEqual(self._resolve().status, "fetched")

    def test_cookies_set_by_a_redirect_are_sent_on_the_next_hop(self, mock_fetch, mock_dns):
        from requests.cookies import RequestsCookieJar
        first = _redirect("/q.pdf")
        first.cookies = RequestsCookieJar()
        first.cookies.set("session", "1", domain="ok.example.org", path="/")
        mock_fetch.side_effect = [first, _pdf_response()]
        self.assertEqual(self._resolve().status, "fetched")
        self.assertEqual(mock_fetch.call_args_list[1].kwargs["cookies"].get("session"), "1")


def test_a_host_that_does_not_resolve_is_a_dead_link():
    with patch("discovery.discover_journal_articles.access.socket.getaddrinfo", side_effect=OSError), \
         patch("discovery.discover_journal_articles.access.time.sleep"), \
         patch("discovery.discover_journal_articles.access.fetch_with_retries") as fetch:
        result = resolve_full_text(_work(doi=None, oa_url="https://gone.example.org/p.pdf"), "me@example.com")
    assert result.reason == "link_dead"
    fetch.assert_not_called()


def test_a_malformed_advertised_link_is_ignored():
    page = MagicMock(status_code=200, headers={"Content-Type": "text/html"}, url="https://a.org/x",
                     text='<meta name="citation_pdf_url" content="http://[bad/x.pdf">', content=b"")
    with patch("discovery.discover_journal_articles.access.fetch_with_retries", return_value=page):
        assert resolve_full_text(_work(doi=None, oa_url="https://a.org/x"), "me@example.com").status == "needs_manual"


def test_a_utf8_redirect_location_is_requested_as_sent():
    raw = "/caf\u00e9.pdf".encode("utf-8").decode("latin-1")  # how http headers arrive
    with patch("discovery.discover_journal_articles.access.fetch_with_retries",
               side_effect=[_redirect(raw), _pdf_response()]) as fetch:
        resolve_full_text(_work(doi=None, oa_url="https://a.org/x"), "me@example.com")
    assert fetch.call_args_list[1].args[1] == "https://a.org/caf\u00e9.pdf"


def test_a_brief_dns_failure_is_retried():
    answer = [(2, 1, 6, "", ("93.184.216.34", 0))]
    with patch("discovery.discover_journal_articles.access.socket.getaddrinfo",
               side_effect=[OSError, answer, answer, answer]), \
         patch("discovery.discover_journal_articles.access.time.sleep"), \
         patch("discovery.discover_journal_articles.access.fetch_with_retries", return_value=_pdf_response()):
        assert resolve_full_text(_work(doi=None, oa_url="https://a.org/x"), "me@example.com").status == "fetched"
