#!/usr/bin/env python3
"""
Standalone catalog scraping script.

Usage:
    python -m scripts.scrape_catalog [--output path/to/catalog.json]

Scrapes the SHL Individual Test Solutions catalog and saves results to JSON.
Run this periodically to keep the cached catalog up-to-date.
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.catalog.scraper import (
    CATALOG_DATA_PATH,
    save_catalog,
    scrape_catalog,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def main(output_path: Path) -> None:
    """Run the catalog scraper and save results."""
    logger.info("Starting SHL catalog scrape...")
    logger.info(f"Output path: {output_path}")

    try:
        assessments = await scrape_catalog()
    except Exception as exc:
        logger.error(f"Scraping failed with error: {exc}")
        sys.exit(1)

    if not assessments:
        logger.error("No assessments scraped! Check if the SHL website structure has changed.")
        sys.exit(1)

    save_catalog(assessments, output_path)

    # Print summary
    print(f"\n{'='*60}")
    print(f"Scraping Complete")
    print(f"{'='*60}")
    print(f"Total assessments scraped: {len(assessments)}")
    print(f"Output file: {output_path}")
    print(f"\nTest types found:")

    type_counts: dict[str, int] = {}
    for a in assessments:
        tt = a["test_type"] if isinstance(a, dict) else a.test_type
        type_counts[tt] = type_counts.get(tt, 0) + 1

    for test_type, count in sorted(type_counts.items(), key=lambda x: -x[1]):
        print(f"  {test_type}: {count}")

    print(f"\nSample entries:")
    for a in assessments[:5]:
        name = a["name"] if isinstance(a, dict) else a.name
        tt = a["test_type"] if isinstance(a, dict) else a.test_type
        url = a["url"] if isinstance(a, dict) else a.url
        print(f"  - {name} ({tt}) -> {url}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape SHL Product Catalog")
    parser.add_argument(
        "--output",
        type=Path,
        default=CATALOG_DATA_PATH,
        help=f"Output JSON path (default: {CATALOG_DATA_PATH})",
    )
    args = parser.parse_args()

    asyncio.run(main(args.output))
