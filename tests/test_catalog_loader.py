"""Tests for app/catalog/loader.py — catalog loading at startup."""

import json
from pathlib import Path

import pytest

from app.catalog.loader import load_catalog, CATALOG_DATA_PATH
from app.models import Assessment


# --- Fixtures ---


@pytest.fixture
def valid_catalog_data():
    """Minimal valid catalog data."""
    return [
        {
            "name": "Verify Calculation",
            "url": "https://www.shl.com/solutions/products/product-catalog/view/verify-calculation",
            "test_type": "Ability & Aptitude",
            "description": "Measures numerical calculation ability.",
            "duration": "25 minutes",
            "remote_testing": "Yes",
            "adaptive": "No",
        },
        {
            "name": "OPQ32",
            "url": "https://www.shl.com/solutions/products/product-catalog/view/opq32",
            "test_type": "Personality & Behavior",
            "description": "Occupational Personality Questionnaire.",
            "duration": "30 minutes",
            "remote_testing": "Yes",
            "adaptive": "No",
        },
    ]


@pytest.fixture
def catalog_json_file(tmp_path, valid_catalog_data):
    """Write valid catalog data to a temp JSON file."""
    file_path = tmp_path / "catalog.json"
    file_path.write_text(json.dumps(valid_catalog_data), encoding="utf-8")
    return file_path


# --- Tests ---


class TestLoadCatalog:
    """Tests for the load_catalog function."""

    def test_loads_valid_catalog(self, catalog_json_file, valid_catalog_data):
        """Should parse all valid entries into Assessment objects."""
        result = load_catalog(path=catalog_json_file)

        assert len(result) == 2
        assert all(isinstance(a, Assessment) for a in result)
        assert result[0].name == "Verify Calculation"
        assert result[0].url == "https://www.shl.com/solutions/products/product-catalog/view/verify-calculation"
        assert result[0].test_type == "Ability & Aptitude"
        assert result[0].description == "Measures numerical calculation ability."
        assert result[0].duration == "25 minutes"
        assert result[0].remote_testing == "Yes"
        assert result[0].adaptive == "No"
        assert result[1].name == "OPQ32"

    def test_returns_empty_list_when_file_missing(self, tmp_path):
        """Should return empty list and not raise when catalog.json doesn't exist."""
        missing_path = tmp_path / "nonexistent" / "catalog.json"
        result = load_catalog(path=missing_path)

        assert result == []

    def test_returns_empty_list_on_invalid_json(self, tmp_path):
        """Should return empty list when file contains invalid JSON."""
        bad_file = tmp_path / "catalog.json"
        bad_file.write_text("not valid json {{{", encoding="utf-8")

        result = load_catalog(path=bad_file)

        assert result == []

    def test_returns_empty_list_when_json_is_not_a_list(self, tmp_path):
        """Should return empty list when JSON root is not an array."""
        bad_file = tmp_path / "catalog.json"
        bad_file.write_text(json.dumps({"key": "value"}), encoding="utf-8")

        result = load_catalog(path=bad_file)

        assert result == []

    def test_skips_invalid_entries(self, tmp_path):
        """Should skip entries that fail Pydantic validation and load the rest."""
        data = [
            {
                "name": "Valid Test",
                "url": "https://www.shl.com/test",
                "test_type": "Ability",
            },
            {
                # Missing required 'name' field
                "url": "https://www.shl.com/broken",
                "test_type": "Ability",
            },
            {
                "name": "Another Valid",
                "url": "https://www.shl.com/another",
                "test_type": "Knowledge",
            },
        ]
        file_path = tmp_path / "catalog.json"
        file_path.write_text(json.dumps(data), encoding="utf-8")

        result = load_catalog(path=file_path)

        assert len(result) == 2
        assert result[0].name == "Valid Test"
        assert result[1].name == "Another Valid"

    def test_handles_empty_list(self, tmp_path):
        """Should return empty list when catalog JSON contains empty array."""
        file_path = tmp_path / "catalog.json"
        file_path.write_text("[]", encoding="utf-8")

        result = load_catalog(path=file_path)

        assert result == []

    def test_default_path_points_to_catalog_data(self):
        """The default CATALOG_DATA_PATH should point to app/catalog/data/catalog.json."""
        assert CATALOG_DATA_PATH.name == "catalog.json"
        assert "catalog" in str(CATALOG_DATA_PATH)
        assert "data" in str(CATALOG_DATA_PATH)

    def test_loads_real_catalog_file(self):
        """Should successfully load the actual committed catalog.json."""
        result = load_catalog(path=CATALOG_DATA_PATH)

        # The real catalog should have assessments
        assert len(result) > 0
        assert all(isinstance(a, Assessment) for a in result)
        # Verify some known fields are populated
        for assessment in result:
            assert assessment.name
            assert assessment.url
            assert assessment.test_type

    def test_optional_fields_default_correctly(self, tmp_path):
        """Should handle entries with only required fields (name, url, test_type)."""
        data = [
            {
                "name": "Minimal Test",
                "url": "https://www.shl.com/minimal",
                "test_type": "Ability",
            }
        ]
        file_path = tmp_path / "catalog.json"
        file_path.write_text(json.dumps(data), encoding="utf-8")

        result = load_catalog(path=file_path)

        assert len(result) == 1
        assert result[0].name == "Minimal Test"
        assert result[0].description == ""
        assert result[0].duration is None
        assert result[0].remote_testing is None
        assert result[0].adaptive is None
