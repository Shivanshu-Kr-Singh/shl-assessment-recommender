"""Integration tests for the POST /chat endpoint.

Validates:
- Valid requests return 200 with correct schema (Requirements 3.1, 4.1)
- Malformed requests return 422 (Requirement 3.4)
- Invalid message format returns 422 (Requirement 3.4)
- Empty recommendations for clarification responses (Requirement 4.1)
- Populated recommendations when agent provides them (Requirement 4.1)
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture
def mock_agent():
    """Create a mock agent that returns a clarification response by default."""
    agent = AsyncMock()
    agent.process.return_value = {
        "reply": "Could you tell me more about the role you're hiring for?",
        "recommendations": [],
        "end_of_conversation": False,
    }
    return agent


@pytest.fixture
def mock_store():
    """Create a mock store that reports ready."""
    store = MagicMock()
    store.is_ready.return_value = True
    return store


class TestChatEndpointValid:
    """Tests for valid POST /chat requests."""

    def test_chat_valid_request_returns_200(self, mock_agent, mock_store):
        """POST /chat with valid messages returns 200 with correct schema."""
        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "user", "content": "I need an assessment"}
                    ]
                },
            )

        assert response.status_code == 200
        body = response.json()
        assert "reply" in body
        assert "recommendations" in body
        assert "end_of_conversation" in body
        assert isinstance(body["reply"], str)
        assert isinstance(body["recommendations"], list)
        assert isinstance(body["end_of_conversation"], bool)

    def test_chat_returns_empty_recommendations_for_clarification(
        self, mock_agent, mock_store
    ):
        """POST /chat returns empty recommendations when agent asks for clarification."""
        mock_agent.process.return_value = {
            "reply": "What role are you hiring for?",
            "recommendations": [],
            "end_of_conversation": False,
        }

        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "user", "content": "I need an assessment"}
                    ]
                },
            )

        assert response.status_code == 200
        body = response.json()
        assert body["recommendations"] == []
        assert body["end_of_conversation"] is False

    def test_chat_returns_populated_recommendations(self, mock_agent, mock_store):
        """POST /chat returns populated recommendations when agent provides them."""
        mock_agent.process.return_value = {
            "reply": "Here are my top picks for software engineer assessments.",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                },
                {
                    "name": "Numerical Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/numerical-reasoning/",
                    "test_type": "Ability & Aptitude",
                },
            ],
            "end_of_conversation": False,
        }

        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "user", "content": "I need a test for a software engineer role"},
                    ]
                },
            )

        assert response.status_code == 200
        body = response.json()
        assert len(body["recommendations"]) == 2
        rec = body["recommendations"][0]
        assert "name" in rec
        assert "url" in rec
        assert "test_type" in rec
        assert rec["name"] == "Verbal Reasoning"

    def test_chat_multi_turn_conversation(self, mock_agent, mock_store):
        """POST /chat handles multi-turn conversations correctly."""
        mock_agent.process.return_value = {
            "reply": "Based on your needs, here are relevant assessments.",
            "recommendations": [
                {
                    "name": "Programming Skills",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/programming/",
                    "test_type": "Knowledge & Skills",
                },
            ],
            "end_of_conversation": False,
        }

        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "user", "content": "I need an assessment"},
                        {"role": "assistant", "content": "What role is this for?"},
                        {"role": "user", "content": "Software engineer, mid-level"},
                    ]
                },
            )

        assert response.status_code == 200
        body = response.json()
        assert len(body["recommendations"]) == 1


class TestChatEndpointInvalid:
    """Tests for invalid POST /chat requests returning 422."""

    def test_chat_missing_messages_returns_422(self, mock_agent, mock_store):
        """POST /chat with missing messages field returns 422."""
        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/chat", json={})

        assert response.status_code == 422

    def test_chat_empty_messages_returns_422(self, mock_agent, mock_store):
        """POST /chat with empty messages array returns 422."""
        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post("/chat", json={"messages": []})

        assert response.status_code == 422

    def test_chat_invalid_role_returns_422(self, mock_agent, mock_store):
        """POST /chat with invalid message role returns 422."""
        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "system", "content": "Hello"}
                    ]
                },
            )

        assert response.status_code == 422

    def test_chat_missing_content_returns_422(self, mock_agent, mock_store):
        """POST /chat with missing content field returns 422."""
        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "user"}
                    ]
                },
            )

        assert response.status_code == 422

    def test_chat_empty_content_returns_422(self, mock_agent, mock_store):
        """POST /chat with empty content string returns 422."""
        with patch("app.main.agent", mock_agent), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "user", "content": ""}
                    ]
                },
            )

        assert response.status_code == 422


class TestChatEndpointServiceUnavailable:
    """Tests for service unavailable state on /chat."""

    def test_chat_returns_503_when_agent_is_none(self, mock_store):
        """POST /chat returns 503 when agent is not initialized."""
        with patch("app.main.agent", None), patch("app.main.store", mock_store):
            client = TestClient(app, raise_server_exceptions=False)
            response = client.post(
                "/chat",
                json={
                    "messages": [
                        {"role": "user", "content": "Hello"}
                    ]
                },
            )

        assert response.status_code == 503
        assert response.json()["detail"] == "Service initializing"
