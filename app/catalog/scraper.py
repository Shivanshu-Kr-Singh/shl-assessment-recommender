"""
SHL Product Catalog Scraper.

Scrapes the Individual Test Solutions from the SHL product catalog,
traversing all paginated pages. Extracts assessment metadata including
name, URL, test type, description, duration, remote_testing, and adaptive flag.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlencode, parse_qs, urlunparse

import httpx
from bs4 import BeautifulSoup, Tag

from app.logging_config import get_logger

logger = get_logger(__name__)

# The SHL catalog base URL
BASE_URL = "https://www.shl.com/solutions/products/product-catalog/"

# Individual Test Solutions filter: type=1 selects individual tests only
# This excludes Pre-packaged Job Solutions (type=2)
INDIVIDUAL_TESTS_URL = BASE_URL + "?type=1&start=0"

CATALOG_DATA_PATH = Path(__file__).parent / "data" / "catalog.json"

# Items per page on the SHL catalog
PAGE_SIZE = 12

# Headers to mimic a browser request
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

# Retry configuration: 3 retries with exponential backoff (1s, 2s, 4s)
MAX_RETRIES = 3
RETRY_DELAYS = [1, 2, 4]  # Exponential backoff in seconds


def _normalize_url(url: str) -> str:
    """Normalize a URL for deduplication purposes.

    Strips trailing slashes, removes fragments, and lowercases the scheme/host.

    Args:
        url: The URL to normalize.

    Returns:
        A normalized URL string suitable for comparison.
    """
    if not url:
        return ""
    parsed = urlparse(url)
    # Lowercase scheme and host, strip trailing slash from path
    normalized_path = parsed.path.rstrip("/")
    # Rebuild without fragment
    normalized = urlunparse((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        normalized_path,
        parsed.params,
        parsed.query,
        "",  # Remove fragment
    ))
    return normalized


async def fetch_page(client: httpx.AsyncClient, url: str) -> str | None:
    """Fetch a single page with retry logic and exponential backoff.

    Implements 3 retries with delays of 1s, 2s, 4s for transient failures.
    Handles both httpx.RequestError (network issues) and httpx.HTTPStatusError
    (4xx/5xx responses).

    Args:
        client: The httpx async client instance.
        url: The URL to fetch.

    Returns:
        The HTML content as a string, or None if all retries failed.
    """
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.get(url, headers=HEADERS, follow_redirects=True)
            response.raise_for_status()
            logger.info(
                "page_fetched",
                url=url,
                status=response.status_code,
                attempt=attempt + 1,
            )
            return response.text
        except httpx.HTTPStatusError as exc:
            if attempt < MAX_RETRIES - 1:
                delay = RETRY_DELAYS[attempt]
                logger.warning(
                    "page_fetch_retry",
                    url=url,
                    attempt=attempt + 1,
                    max_retries=MAX_RETRIES,
                    delay_seconds=delay,
                    status_code=exc.response.status_code,
                    error=str(exc),
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    "page_fetch_failed",
                    url=url,
                    attempts_exhausted=MAX_RETRIES,
                    status_code=exc.response.status_code,
                    error=str(exc),
                )
                return None
        except httpx.RequestError as exc:
            if attempt < MAX_RETRIES - 1:
                delay = RETRY_DELAYS[attempt]
                logger.warning(
                    "page_fetch_retry",
                    url=url,
                    attempt=attempt + 1,
                    max_retries=MAX_RETRIES,
                    delay_seconds=delay,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    "page_fetch_failed",
                    url=url,
                    attempts_exhausted=MAX_RETRIES,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                return None
    return None


def parse_catalog_page(html: str, base_url: str) -> tuple[list[dict], str | None]:
    """Parse a single catalog page and extract assessment entries.

    Args:
        html: Raw HTML content of the catalog page.
        base_url: The base URL used to resolve relative links.

    Returns:
        A tuple of (list of assessment dicts, next page URL or None).
    """
    soup = BeautifulSoup(html, "html.parser")
    assessments: list[dict] = []

    # The SHL catalog renders assessments in a table structure
    # Look for table rows with assessment data
    table = soup.find("table")
    if table:
        rows = table.find_all("tr")
        for row in rows:
            assessment = _extract_row(row, base_url)
            if assessment:
                assessments.append(assessment)
        logger.info(
            "table_parsed",
            url=base_url,
            rows_found=len(rows),
            assessments_extracted=len(assessments),
        )
    else:
        # Fallback: look for assessment links in other structures (e.g., divs, cards)
        logger.warning("no_table_found", url=base_url, fallback="link_extraction")
        assessments = _extract_from_links(soup, base_url)

    # Find next page link
    next_url = _find_next_page(soup, base_url)

    return assessments, next_url


def _extract_row(row: Tag, base_url: str) -> dict | None:
    """Extract assessment data from a single table row.

    Parses columns for: assessment name (linked), remote testing support,
    adaptive/IRT flag, and test type(s).

    Args:
        row: A BeautifulSoup Tag representing a <tr> element.
        base_url: Base URL for resolving relative links.

    Returns:
        An assessment dict, or None if the row doesn't contain valid assessment data.
    """
    cells = row.find_all("td")
    if not cells:
        return None

    # Find the assessment name and link in the first cell
    link = cells[0].find("a") if cells else None
    if not link:
        return None

    name = link.get_text(strip=True)
    href = link.get("href", "")
    url = urljoin(base_url, href) if href else ""

    if not name or not url:
        return None

    # Filter: exclude Pre-packaged Job Solutions by URL pattern
    # Individual tests use /product-catalog/view/ paths
    # Pre-packaged solutions often contain "solution" in URL slug
    # But we rely primarily on the ?type=1 filter parameter

    # Extract remote_testing from checkmark indicators
    remote_testing = "No"
    adaptive = "No"

    # The SHL catalog table columns are typically:
    # Col 0: Assessment name (with link)
    # Col 1: Remote Testing (checkmark icon or dash)
    # Col 2: Adaptive/IRT (checkmark icon or dash)
    # Col 3: Test Type(s)
    for i, cell in enumerate(cells[1:], start=1):
        # Look for various checkmark indicators SHL uses
        has_check = _cell_has_checkmark(cell)

        if i == 1:
            remote_testing = "Yes" if has_check else "No"
        elif i == 2:
            adaptive = "Yes" if has_check else "No"

    # Extract test type from the appropriate column
    test_type = ""
    if len(cells) > 3:
        test_type = cells[3].get_text(strip=True)
    elif len(cells) > 2:
        # If fewer columns, last cell might be the test type
        last_cell_text = cells[-1].get_text(strip=True)
        # Only use it if it doesn't look like a checkmark cell
        if last_cell_text and last_cell_text not in ("Yes", "No", "✓", "✗", "-"):
            test_type = last_cell_text

    return {
        "name": name,
        "url": url,
        "test_type": test_type or "Unknown",
        "description": "",
        "duration": None,
        "remote_testing": remote_testing,
        "adaptive": adaptive,
    }


def _cell_has_checkmark(cell: Tag) -> bool:
    """Determine if a table cell contains a checkmark/yes indicator.

    Checks for various SHL markup patterns including CSS classes,
    aria labels, and text content.

    Args:
        cell: A BeautifulSoup Tag representing a <td> element.

    Returns:
        True if the cell indicates "Yes" / has a checkmark.
    """
    # Check for span with catalogue circle yes class
    if cell.find("span", class_=re.compile(r"catalogue__circle--yes|icon--yes")):
        return True
    # Check for checkmark character
    if "✓" in cell.get_text():
        return True
    # Check for aria-label "Yes"
    if cell.find(attrs={"aria-label": "Yes"}):
        return True
    # Check for an <i> or <span> with a "check" class
    if cell.find(class_=re.compile(r"check|tick|yes")):
        return True
    # Some catalogs use a simple dot/circle as indicator
    if cell.find("span", class_=re.compile(r"catalogue__circle")):
        return True
    return False


def _extract_from_links(soup: BeautifulSoup, base_url: str) -> list[dict]:
    """Fallback extraction: find assessment links outside of table structure.

    Used when the page doesn't render a table (e.g., JS-heavy rendering).
    Finds all links pointing to individual product view pages.

    Args:
        soup: Parsed BeautifulSoup document.
        base_url: Base URL for resolving relative links.

    Returns:
        A list of assessment dicts with available data.
    """
    assessments: list[dict] = []
    seen_urls: set[str] = set()

    links = soup.find_all("a", href=True)
    for link in links:
        href = link.get("href", "")
        # Only include links that point to individual product/catalog view pages
        if "/product-catalog/view/" not in href and "/products/view/" not in href:
            continue

        url = urljoin(base_url, href)
        normalized = _normalize_url(url)
        name = link.get_text(strip=True)

        if not name or normalized in seen_urls:
            continue

        seen_urls.add(normalized)
        assessments.append({
            "name": name,
            "url": url,
            "test_type": "Unknown",
            "description": "",
            "duration": None,
            "remote_testing": None,
            "adaptive": None,
        })

    logger.info(
        "fallback_extraction",
        url=base_url,
        assessments_found=len(assessments),
    )
    return assessments


def _find_next_page(soup: BeautifulSoup, base_url: str) -> str | None:
    """Find the next page URL from pagination controls.

    Looks for pagination links using multiple strategies:
    1. Explicit "Next" link (aria-label, class, or text)
    2. Pagination nav with numbered/next links
    3. Calculate next page from current URL's start parameter

    Args:
        soup: Parsed BeautifulSoup document.
        base_url: Base URL for resolving relative links.

    Returns:
        The absolute URL of the next page, or None if there is no next page.
    """
    # Strategy 1: Look for a "Next" link by aria-label
    next_link = soup.find("a", {"aria-label": "Next"})
    if next_link and next_link.get("href"):
        return urljoin(base_url, next_link["href"])

    # Strategy 2: Look for a link with "next" class
    next_link = soup.find("a", class_=re.compile(r"\bnext\b", re.IGNORECASE))
    if next_link and next_link.get("href"):
        return urljoin(base_url, next_link["href"])

    # Strategy 3: Look for pagination text indicators (›, », "Next")
    pagination = (
        soup.find("nav", class_=re.compile(r"pagination"))
        or soup.find("div", class_=re.compile(r"pagination"))
        or soup.find("ul", class_=re.compile(r"pagination"))
    )
    if pagination:
        for link in pagination.find_all("a", href=True):
            text = link.get_text(strip=True)
            if text in ("›", "»", "Next", "next", ">"):
                return urljoin(base_url, link["href"])

    # Strategy 4: Look for any link with "next" in its text within the page
    for link in soup.find_all("a", href=True):
        text = link.get_text(strip=True).lower()
        classes = " ".join(link.get("class", []))
        if "next" in text or "next" in classes:
            href = link["href"]
            if href and href != "#":
                return urljoin(base_url, href)

    return None


def _build_page_url(base_url: str, start: int, type_filter: int = 1) -> str:
    """Build a paginated catalog URL with the given start offset.

    Args:
        base_url: The catalog base URL.
        start: The start offset (0, 12, 24, ...).
        type_filter: The type parameter (1 = Individual Test Solutions).

    Returns:
        The full URL with query parameters.
    """
    parsed = urlparse(base_url)
    # Build clean URL without existing query params
    clean_url = urlunparse((
        parsed.scheme,
        parsed.netloc,
        parsed.path,
        "",
        "",
        "",
    ))
    params = urlencode({"type": type_filter, "start": start})
    return f"{clean_url}?{params}"


def _is_prepackaged_solution(assessment: dict) -> bool:
    """Check if an assessment is a Pre-packaged Job Solution.

    Filters by URL patterns and name patterns that indicate
    pre-packaged/bundled solutions rather than individual tests.

    Args:
        assessment: An assessment dict with at least 'url' and 'name' keys.

    Returns:
        True if this appears to be a pre-packaged solution.
    """
    url_lower = assessment.get("url", "").lower()
    name_lower = assessment.get("name", "").lower()

    # Pre-packaged solutions typically have "solution" in the URL slug
    # and are multi-assessment bundles (e.g., "Manager 7.0 Solution")
    # However, when we use type=1 filter, the server already excludes these.
    # This is an extra safety check.
    prepackaged_indicators = [
        "job-solution",
        "pre-packaged",
        "prepackaged",
    ]

    for indicator in prepackaged_indicators:
        if indicator in url_lower or indicator in name_lower:
            return True

    return False


async def scrape_catalog(start_url: str | None = None) -> list[dict]:
    """Scrape all Individual Test Solutions from the SHL catalog.

    Traverses paginated catalog pages using the ?type=1&start=N pattern,
    extracts assessment metadata, filters out Pre-packaged Job Solutions,
    and deduplicates results by normalized URL.

    Args:
        start_url: The starting URL for the catalog. Defaults to the SHL
                   product catalog with Individual Test Solutions filter.

    Returns:
        A list of assessment dicts, each containing:
            - name: Assessment name
            - url: Absolute URL to the assessment page
            - test_type: Category/type of the assessment
            - description: Brief description (if available)
            - duration: Test duration if available
            - remote_testing: "Yes" or "No"
            - adaptive: "Yes" or "No"
    """
    if start_url is None:
        start_url = INDIVIDUAL_TESTS_URL

    all_assessments: list[dict] = []
    seen_urls: set[str] = set()
    page_count = 0
    current_start = 0

    # Parse the initial start offset from the URL if provided
    parsed = urlparse(start_url)
    query_params = parse_qs(parsed.query)
    if "start" in query_params:
        try:
            current_start = int(query_params["start"][0])
        except (ValueError, IndexError):
            current_start = 0

    logger.info(
        "scrape_started",
        start_url=start_url,
        type_filter="Individual Test Solutions",
    )

    async with httpx.AsyncClient(timeout=30.0) as client:
        while True:
            page_count += 1
            current_url = _build_page_url(BASE_URL, current_start, type_filter=1)

            logger.info(
                "scraping_page",
                page=page_count,
                url=current_url,
                start_offset=current_start,
            )

            html = await fetch_page(client, current_url)
            if not html:
                logger.error(
                    "scrape_page_failed",
                    page=page_count,
                    url=current_url,
                    action="stopping_pagination",
                )
                break

            page_assessments, next_url = parse_catalog_page(html, current_url)

            # Filter out Pre-packaged Job Solutions
            filtered_assessments = [
                a for a in page_assessments if not _is_prepackaged_solution(a)
            ]
            filtered_count = len(page_assessments) - len(filtered_assessments)
            if filtered_count > 0:
                logger.info(
                    "prepackaged_filtered",
                    page=page_count,
                    filtered_out=filtered_count,
                )

            # Deduplicate by normalized URL
            new_count = 0
            for assessment in filtered_assessments:
                normalized = _normalize_url(assessment["url"])
                if normalized and normalized not in seen_urls:
                    seen_urls.add(normalized)
                    all_assessments.append(assessment)
                    new_count += 1

            logger.info(
                "page_scraped",
                page=page_count,
                found_on_page=len(page_assessments),
                after_filter=len(filtered_assessments),
                new_unique=new_count,
                total_unique=len(all_assessments),
            )

            # Determine next page
            if next_url:
                # Use the next URL found in pagination controls
                current_url = next_url
                # Extract start offset from next_url
                next_parsed = urlparse(next_url)
                next_params = parse_qs(next_parsed.query)
                if "start" in next_params:
                    try:
                        current_start = int(next_params["start"][0])
                    except (ValueError, IndexError):
                        current_start += PAGE_SIZE
                else:
                    current_start += PAGE_SIZE
            else:
                # No next link found in HTML - use calculated pagination
                # Stop if no assessments were found on this page
                if len(page_assessments) == 0:
                    logger.info(
                        "pagination_exhausted",
                        reason="empty_page",
                        pages_scraped=page_count,
                    )
                    break
                # If we got fewer items than PAGE_SIZE, we've likely hit the last page
                if len(page_assessments) < PAGE_SIZE:
                    logger.info(
                        "pagination_exhausted",
                        reason="partial_page",
                        items_on_last_page=len(page_assessments),
                        pages_scraped=page_count,
                    )
                    break
                # Otherwise advance to next page
                current_start += PAGE_SIZE

            # Safety limit to prevent infinite loops
            if page_count > 50:
                logger.warning(
                    "page_limit_reached",
                    limit=50,
                    total_assessments=len(all_assessments),
                )
                break

            # Polite delay between requests
            await asyncio.sleep(0.5)

    logger.info(
        "scrape_complete",
        total_assessments=len(all_assessments),
        pages_scraped=page_count,
        duplicates_skipped=page_count * PAGE_SIZE - len(all_assessments)
        if page_count > 0
        else 0,
    )
    return all_assessments


async def scrape_individual_tests() -> list[dict]:
    """High-level entry point to scrape Individual Test Solutions.

    This is the main function called by scripts/scrape_catalog.py.
    It scrapes only Individual Test Solutions (excludes Pre-packaged).

    Returns:
        A list of assessment dicts representing Individual Test Solutions.
    """
    logger.info(
        "scrape_individual_tests_started",
        catalog_url=BASE_URL,
        filter="Individual Test Solutions (type=1)",
    )
    assessments = await scrape_catalog()
    logger.info(
        "scrape_individual_tests_complete",
        total_assessments=len(assessments),
    )
    return assessments


async def fetch_assessment_details(
    client: httpx.AsyncClient, assessment: dict
) -> dict:
    """Fetch additional details for a single assessment from its detail page.

    Extracts description, duration, and other metadata from the individual
    assessment page.

    Args:
        client: The httpx async client instance.
        assessment: The assessment dict with at least a 'url' key.

    Returns:
        The assessment dict updated with description and duration if found.
    """
    url = assessment.get("url", "")
    if not url:
        return assessment

    html = await fetch_page(client, url)
    if not html:
        logger.warning(
            "detail_fetch_failed",
            assessment_name=assessment.get("name", ""),
            url=url,
        )
        return assessment

    soup = BeautifulSoup(html, "html.parser")

    # Try to extract description
    desc_elem = soup.find("div", class_=re.compile(r"description|product-description"))
    if desc_elem:
        assessment["description"] = desc_elem.get_text(strip=True)[:500]

    # Try to extract duration/assessment length
    duration_elem = soup.find(string=re.compile(r"Completion Time|Assessment length"))
    if duration_elem:
        parent = duration_elem.find_parent()
        if parent:
            duration_text = parent.get_text(strip=True)
            # Extract minutes from text like "Approximate Completion Time in minutes = 25"
            match = re.search(r"(\d+)\s*(minutes?|mins?)", duration_text)
            if match:
                assessment["duration"] = f"{match.group(1)} minutes"

    # Try to extract test type from detail page if not already set
    if assessment.get("test_type") in ("Unknown", "", None):
        type_elem = soup.find(string=re.compile(r"Test Type:"))
        if type_elem:
            parent = type_elem.find_parent()
            if parent:
                type_text = parent.get_text(strip=True)
                type_text = type_text.replace("Test Type:", "").strip()
                if type_text:
                    assessment["test_type"] = type_text

    # Try to extract remote testing info from detail page
    if assessment.get("remote_testing") is None:
        remote_elem = soup.find(string=re.compile(r"Remote Testing"))
        if remote_elem:
            assessment["remote_testing"] = "Yes"

    return assessment


def save_catalog(assessments: list[dict], path: Path = CATALOG_DATA_PATH) -> None:
    """Save scraped assessments to a JSON file.

    Args:
        assessments: List of assessment dicts to save.
        path: File path for the output JSON. Defaults to the catalog data directory.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert Assessment objects to dicts if needed
    serializable = []
    for a in assessments:
        if hasattr(a, "model_dump"):
            serializable.append(a.model_dump())
        elif isinstance(a, dict):
            serializable.append(a)
        else:
            serializable.append(dict(a))

    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)

    logger.info(
        "catalog_saved",
        path=str(path),
        count=len(serializable),
    )


def load_cached_catalog(path: Path = CATALOG_DATA_PATH) -> list[dict] | None:
    """Load a previously scraped catalog from the JSON cache.

    Args:
        path: Path to the cached catalog JSON file.

    Returns:
        A list of assessment dicts, or None if no cache exists.
    """
    if not path.exists():
        logger.warning("no_cached_catalog", path=str(path))
        return None

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    logger.info("catalog_loaded_from_cache", path=str(path), count=len(data))
    return data
