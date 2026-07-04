"""Tests for the SHL catalog scraper module."""

import pytest
import httpx
import asyncio
from unittest.mock import AsyncMock, patch, MagicMock
from bs4 import BeautifulSoup

from app.catalog.scraper import (
    _normalize_url,
    _find_next_page,
    _extract_row,
    _extract_from_links,
    _is_prepackaged_solution,
    _cell_has_checkmark,
    _build_page_url,
    parse_catalog_page,
    fetch_page,
    scrape_catalog,
    RETRY_DELAYS,
    MAX_RETRIES,
    PAGE_SIZE,
)


class TestNormalizeUrl:
    """Tests for URL normalization / deduplication."""

    def test_strips_trailing_slash(self):
        url = "https://www.shl.com/solutions/products/product-catalog/view/test/"
        normalized = _normalize_url(url)
        assert not normalized.endswith("/")

    def test_lowercases_scheme_and_host(self):
        url = "HTTPS://WWW.SHL.COM/solutions/products/product-catalog/view/test"
        normalized = _normalize_url(url)
        assert normalized.startswith("https://www.shl.com/")

    def test_removes_fragment(self):
        url = "https://www.shl.com/path#section"
        normalized = _normalize_url(url)
        assert "#" not in normalized

    def test_preserves_query_params(self):
        url = "https://www.shl.com/path?type=1&start=12"
        normalized = _normalize_url(url)
        assert "type=1" in normalized

    def test_empty_url_returns_empty(self):
        assert _normalize_url("") == ""

    def test_same_url_different_trailing_slash(self):
        url1 = "https://www.shl.com/products/view/test/"
        url2 = "https://www.shl.com/products/view/test"
        assert _normalize_url(url1) == _normalize_url(url2)


class TestIsPrepackagedSolution:
    """Tests for filtering out Pre-packaged Job Solutions."""

    def test_identifies_prepackaged_by_url(self):
        assessment = {"name": "Test", "url": "https://shl.com/job-solution/test"}
        assert _is_prepackaged_solution(assessment) is True

    def test_identifies_prepackaged_by_name(self):
        assessment = {"name": "Pre-packaged Manager", "url": "https://shl.com/view/x"}
        assert _is_prepackaged_solution(assessment) is True

    def test_allows_individual_test(self):
        assessment = {
            "name": "Verbal Reasoning",
            "url": "https://shl.com/product-catalog/view/verbal-reasoning",
        }
        assert _is_prepackaged_solution(assessment) is False

    def test_allows_solution_word_in_url(self):
        # "solution" alone in a URL slug is NOT filtered (many individual tests
        # have "solution" in their name like "Workplace Safety - Individual 7.0 Solution")
        assessment = {
            "name": "Workplace Safety",
            "url": "https://shl.com/view/workplace-safety-individual-7-0-solution",
        }
        assert _is_prepackaged_solution(assessment) is False


class TestBuildPageUrl:
    """Tests for pagination URL construction."""

    def test_first_page(self):
        url = _build_page_url("https://www.shl.com/solutions/products/product-catalog/", 0)
        assert "type=1" in url
        assert "start=0" in url

    def test_second_page(self):
        url = _build_page_url("https://www.shl.com/solutions/products/product-catalog/", 12)
        assert "start=12" in url

    def test_custom_type_filter(self):
        url = _build_page_url("https://www.shl.com/solutions/products/product-catalog/", 0, type_filter=2)
        assert "type=2" in url


class TestExtractRow:
    """Tests for table row extraction."""

    def test_extracts_basic_row(self):
        html = """
        <tr>
            <td><a href="/solutions/products/product-catalog/view/verbal-reasoning">Verbal Reasoning</a></td>
            <td><span class="catalogue__circle--yes"></span></td>
            <td></td>
            <td>Ability &amp; Aptitude</td>
        </tr>
        """
        soup = BeautifulSoup(html, "html.parser")
        row = soup.find("tr")
        result = _extract_row(row, "https://www.shl.com/")
        assert result is not None
        assert result["name"] == "Verbal Reasoning"
        assert "verbal-reasoning" in result["url"]
        assert result["remote_testing"] == "Yes"
        assert result["adaptive"] == "No"
        assert result["test_type"] == "Ability & Aptitude"

    def test_skips_header_row(self):
        html = """
        <tr>
            <th>Name</th>
            <th>Remote</th>
            <th>Adaptive</th>
            <th>Type</th>
        </tr>
        """
        soup = BeautifulSoup(html, "html.parser")
        row = soup.find("tr")
        result = _extract_row(row, "https://www.shl.com/")
        assert result is None

    def test_skips_row_without_link(self):
        html = """
        <tr>
            <td>No link here</td>
            <td></td>
        </tr>
        """
        soup = BeautifulSoup(html, "html.parser")
        row = soup.find("tr")
        result = _extract_row(row, "https://www.shl.com/")
        assert result is None

    def test_makes_url_absolute(self):
        html = """
        <tr>
            <td><a href="/solutions/products/product-catalog/view/test">Test</a></td>
            <td></td>
        </tr>
        """
        soup = BeautifulSoup(html, "html.parser")
        row = soup.find("tr")
        result = _extract_row(row, "https://www.shl.com/catalog/")
        assert result is not None
        assert result["url"].startswith("https://www.shl.com/")


class TestFindNextPage:
    """Tests for pagination link detection."""

    def test_finds_aria_label_next(self):
        html = '<div><a aria-label="Next" href="/catalog?start=12">Next</a></div>'
        soup = BeautifulSoup(html, "html.parser")
        result = _find_next_page(soup, "https://www.shl.com/")
        assert result is not None
        assert "start=12" in result

    def test_finds_next_class(self):
        html = '<div><a class="next" href="/catalog?start=24">»</a></div>'
        soup = BeautifulSoup(html, "html.parser")
        result = _find_next_page(soup, "https://www.shl.com/")
        assert result is not None
        assert "start=24" in result

    def test_finds_pagination_nav_next(self):
        html = """
        <nav class="pagination">
            <a href="/page1">1</a>
            <a href="/page2">2</a>
            <a href="/page3">Next</a>
        </nav>
        """
        soup = BeautifulSoup(html, "html.parser")
        result = _find_next_page(soup, "https://www.shl.com/")
        assert result is not None
        assert "page3" in result

    def test_returns_none_when_no_next(self):
        html = "<div><p>No pagination here</p></div>"
        soup = BeautifulSoup(html, "html.parser")
        result = _find_next_page(soup, "https://www.shl.com/")
        assert result is None

    def test_resolves_relative_urls(self):
        html = '<a aria-label="Next" href="?type=1&start=12">Next</a>'
        soup = BeautifulSoup(html, "html.parser")
        result = _find_next_page(soup, "https://www.shl.com/catalog/")
        assert result is not None
        assert result.startswith("https://")


class TestCellHasCheckmark:
    """Tests for checkmark detection in table cells."""

    def test_detects_catalogue_circle_yes(self):
        html = '<td><span class="catalogue__circle--yes"></span></td>'
        soup = BeautifulSoup(html, "html.parser")
        cell = soup.find("td")
        assert _cell_has_checkmark(cell) is True

    def test_detects_checkmark_character(self):
        html = "<td>✓</td>"
        soup = BeautifulSoup(html, "html.parser")
        cell = soup.find("td")
        assert _cell_has_checkmark(cell) is True

    def test_detects_aria_label_yes(self):
        html = '<td><span aria-label="Yes"></span></td>'
        soup = BeautifulSoup(html, "html.parser")
        cell = soup.find("td")
        assert _cell_has_checkmark(cell) is True

    def test_empty_cell_no_checkmark(self):
        html = "<td></td>"
        soup = BeautifulSoup(html, "html.parser")
        cell = soup.find("td")
        assert _cell_has_checkmark(cell) is False


class TestExtractFromLinks:
    """Tests for fallback link-based extraction."""

    def test_finds_catalog_view_links(self):
        html = """
        <div>
            <a href="/solutions/products/product-catalog/view/test-1">Test 1</a>
            <a href="/solutions/products/product-catalog/view/test-2">Test 2</a>
            <a href="/other/page">Not a catalog link</a>
        </div>
        """
        soup = BeautifulSoup(html, "html.parser")
        results = _extract_from_links(soup, "https://www.shl.com/")
        assert len(results) == 2
        assert results[0]["name"] == "Test 1"
        assert results[1]["name"] == "Test 2"

    def test_deduplicates_links(self):
        html = """
        <div>
            <a href="/solutions/products/product-catalog/view/test-1">Test 1</a>
            <a href="/solutions/products/product-catalog/view/test-1">Test 1 Again</a>
        </div>
        """
        soup = BeautifulSoup(html, "html.parser")
        results = _extract_from_links(soup, "https://www.shl.com/")
        assert len(results) == 1

    def test_skips_empty_names(self):
        html = """
        <div>
            <a href="/solutions/products/product-catalog/view/test-1"></a>
        </div>
        """
        soup = BeautifulSoup(html, "html.parser")
        results = _extract_from_links(soup, "https://www.shl.com/")
        assert len(results) == 0


class TestFetchPage:
    """Tests for fetch_page with retry logic."""

    @pytest.mark.asyncio
    async def test_successful_fetch(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.text = "<html>content</html>"
        mock_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)

        result = await fetch_page(mock_client, "https://example.com")
        assert result == "<html>content</html>"
        assert mock_client.get.call_count == 1

    @pytest.mark.asyncio
    async def test_retries_on_http_error(self):
        error_response = MagicMock()
        error_response.status_code = 500

        success_response = MagicMock()
        success_response.status_code = 200
        success_response.text = "<html>ok</html>"
        success_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            side_effect=[
                httpx.HTTPStatusError("500", request=MagicMock(), response=error_response),
                success_response,
            ]
        )

        with patch("app.catalog.scraper.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_page(mock_client, "https://example.com")

        assert result == "<html>ok</html>"
        assert mock_client.get.call_count == 2

    @pytest.mark.asyncio
    async def test_retries_on_network_error(self):
        success_response = MagicMock()
        success_response.status_code = 200
        success_response.text = "<html>ok</html>"
        success_response.raise_for_status = MagicMock()

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            side_effect=[
                httpx.RequestError("Connection failed", request=MagicMock()),
                success_response,
            ]
        )

        with patch("app.catalog.scraper.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_page(mock_client, "https://example.com")

        assert result == "<html>ok</html>"
        assert mock_client.get.call_count == 2

    @pytest.mark.asyncio
    async def test_returns_none_after_max_retries(self):
        error_response = MagicMock()
        error_response.status_code = 503

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            side_effect=httpx.HTTPStatusError("503", request=MagicMock(), response=error_response)
        )

        with patch("app.catalog.scraper.asyncio.sleep", new_callable=AsyncMock):
            result = await fetch_page(mock_client, "https://example.com")

        assert result is None
        assert mock_client.get.call_count == MAX_RETRIES

    @pytest.mark.asyncio
    async def test_retry_delays_are_exponential(self):
        """Verify retry uses 1s, 2s, 4s backoff."""
        assert RETRY_DELAYS == [1, 2, 4]
        assert MAX_RETRIES == 3


class TestParseCatalogPage:
    """Tests for full page parsing."""

    def test_parses_table_with_assessments(self):
        html = """
        <html><body>
        <table>
            <tr><th>Name</th><th>Remote</th><th>Adaptive</th><th>Type</th></tr>
            <tr>
                <td><a href="/solutions/products/product-catalog/view/verbal-reasoning">Verbal Reasoning</a></td>
                <td><span class="catalogue__circle--yes"></span></td>
                <td></td>
                <td>Ability &amp; Aptitude</td>
            </tr>
            <tr>
                <td><a href="/solutions/products/product-catalog/view/numerical-reasoning">Numerical Reasoning</a></td>
                <td><span class="catalogue__circle--yes"></span></td>
                <td><span class="catalogue__circle--yes"></span></td>
                <td>Ability &amp; Aptitude</td>
            </tr>
        </table>
        </body></html>
        """
        assessments, next_url = parse_catalog_page(html, "https://www.shl.com/catalog/")
        assert len(assessments) == 2
        assert assessments[0]["name"] == "Verbal Reasoning"
        assert assessments[0]["remote_testing"] == "Yes"
        assert assessments[0]["adaptive"] == "No"
        assert assessments[1]["adaptive"] == "Yes"
        assert next_url is None

    def test_falls_back_to_link_extraction(self):
        html = """
        <html><body>
        <div>
            <a href="/solutions/products/product-catalog/view/test-1">Test 1</a>
            <a href="/solutions/products/product-catalog/view/test-2">Test 2</a>
        </div>
        </body></html>
        """
        assessments, next_url = parse_catalog_page(html, "https://www.shl.com/")
        assert len(assessments) == 2


class TestScrapeCatalogDeduplication:
    """Tests for URL deduplication in scrape_catalog."""

    @pytest.mark.asyncio
    async def test_deduplicates_by_normalized_url(self):
        page1_html = """
        <html><body>
        <table>
            <tr>
                <td><a href="/solutions/products/product-catalog/view/test-1/">Test 1</a></td>
                <td></td><td></td><td>Type A</td>
            </tr>
            <tr>
                <td><a href="/solutions/products/product-catalog/view/test-1">Test 1 Duplicate</a></td>
                <td></td><td></td><td>Type A</td>
            </tr>
        </table>
        </body></html>
        """

        with patch("app.catalog.scraper.fetch_page", new_callable=AsyncMock) as mock_fetch:
            mock_fetch.side_effect = [page1_html, None]  # page1 then empty page2
            with patch("app.catalog.scraper.asyncio.sleep", new_callable=AsyncMock):
                results = await scrape_catalog("https://www.shl.com/solutions/products/product-catalog/?type=1&start=0")

        # Should deduplicate: test-1/ and test-1 are the same
        assert len(results) == 1
        assert results[0]["name"] == "Test 1"
