"""
Catalog loader — loads cached catalog JSON at startup and returns Assessment objects.

This module provides a simple, synchronous interface to load the pre-scraped
SHL catalog data from disk. It is called during application startup to provide
assessment data to the retrieval store for indexing.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.logging_config import get_logger
from app.models import Assessment

logger = get_logger(__name__)

# Default path to the cached catalog JSON file
CATALOG_DATA_PATH = Path(__file__).parent / "data" / "catalog.json"


def load_catalog(path: Path | None = None) -> list[Assessment]:
    """Load the SHL catalog from the cached JSON file.

    Reads catalog.json and parses each entry into an Assessment Pydantic model.
    Invalid entries are skipped with a warning log. If the file does not exist
    or cannot be parsed, returns an empty list and logs an error.

    Args:
        path: Path to the catalog JSON file. Defaults to
              app/catalog/data/catalog.json.

    Returns:
        A list of Assessment objects. Returns an empty list if the file
        is missing or contains invalid JSON.
    """
    if path is None:
        path = CATALOG_DATA_PATH

    if not path.exists():
        logger.error(
            "catalog_file_not_found",
            path=str(path),
            action="returning_empty_list",
        )
        return []

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.error(
            "catalog_file_read_error",
            path=str(path),
            error=str(e),
            action="returning_empty_list",
        )
        return []

    if not isinstance(raw_data, list):
        logger.error(
            "catalog_invalid_format",
            path=str(path),
            expected="list",
            got=type(raw_data).__name__,
            action="returning_empty_list",
        )
        return []

    assessments: list[Assessment] = []
    for i, item in enumerate(raw_data):
        try:
            assessments.append(Assessment(**item))
        except Exception as e:
            logger.warning(
                "catalog_entry_skipped",
                index=i,
                item_name=item.get("name", "unknown") if isinstance(item, dict) else "unknown",
                error=str(e),
            )

    logger.info(
        "catalog_loaded",
        path=str(path),
        total_entries=len(raw_data),
        valid_assessments=len(assessments),
        skipped=len(raw_data) - len(assessments),
    )
    return assessments
