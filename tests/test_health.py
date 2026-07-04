"""Tests for the GET /health endpoint.

Validates:
- Returns 200 with {"status": "ok"} when the store is ready (Requirement 2.1)
- Returns 503 when the store is None or not ready (Requirement 2.3)
"""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.main import app


class TestHealthEndpoint:
    """Tests for the /health readiness endpoint."""

    def test_health_returns_200_when_store_ready(self):
        """GET /health returns 200 with {"status": "ok"} when store is ready."""
        mock_store = MagicMock()
        mock_store.is_ready.return_value = True

        with patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/health")

        assert response.status_code == 200
        assert response.json() == {"status": "ok"}

    def test_health_returns_503_when_store_is_none(self):
        """GET /health returns 503 when store is None (not yet initialized)."""
        with patch("app.main.store", None):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/health")

        assert response.status_code == 503
        assert response.json()["detail"] == "Service initializing"

    def test_health_returns_503_when_store_not_ready(self):
        """GET /health returns 503 when store exists but index is not built."""
        mock_store = MagicMock()
        mock_store.is_ready.return_value = False

        with patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.get("/health")

        assert response.status_code == 503
        assert response.json()["detail"] == "Service initializing"
