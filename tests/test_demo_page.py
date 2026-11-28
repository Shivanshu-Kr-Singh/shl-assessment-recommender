"""Tests for the static demo chat page served at GET /."""
from fastapi.testclient import TestClient

from app.main import app


def test_index_serves_demo_page():
    client = TestClient(app, raise_server_exceptions=False)
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "SHL Assessment Recommender" in response.text
