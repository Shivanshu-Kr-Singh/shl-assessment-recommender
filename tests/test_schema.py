"""Tests for Pydantic models in app/models.py.

Validates schema enforcement, serialization, and boundary cases for
Message, ChatRequest, Recommendation, and ChatResponse models.

Requirements: 4.1, 4.2
"""

import json

import pytest
from pydantic import ValidationError

from app.models import ChatRequest, ChatResponse, Message, Recommendation


# --- Message tests ---


class TestMessage:
    """Tests for the Message model."""

    def test_valid_user_message(self):
        msg = Message(role="user", content="Hello, I need an assessment")
        assert msg.role == "user"
        assert msg.content == "Hello, I need an assessment"

    def test_valid_assistant_message(self):
        msg = Message(role="assistant", content="How can I help you?")
        assert msg.role == "assistant"
        assert msg.content == "How can I help you?"

    def test_invalid_role_system(self):
        with pytest.raises(ValidationError) as exc_info:
            Message(role="system", content="System prompt")
        assert "role" in str(exc_info.value)

    def test_invalid_role_arbitrary(self):
        with pytest.raises(ValidationError):
            Message(role="admin", content="Some content")

    def test_empty_content_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            Message(role="user", content="")
        assert "content" in str(exc_info.value).lower() or "min_length" in str(exc_info.value).lower()


# --- ChatRequest tests ---


class TestChatRequest:
    """Tests for the ChatRequest model."""

    def test_valid_single_message(self):
        req = ChatRequest(messages=[Message(role="user", content="Hi")])
        assert len(req.messages) == 1
        assert req.messages[0].role == "user"

    def test_valid_multiple_messages(self):
        req = ChatRequest(
            messages=[
                Message(role="user", content="I need an assessment"),
                Message(role="assistant", content="What role are you hiring for?"),
                Message(role="user", content="Software engineer"),
            ]
        )
        assert len(req.messages) == 3

    def test_empty_messages_list_rejected(self):
        with pytest.raises(ValidationError) as exc_info:
            ChatRequest(messages=[])
        assert "messages" in str(exc_info.value).lower() or "min_length" in str(exc_info.value).lower()


# --- Recommendation tests ---


class TestRecommendation:
    """Tests for the Recommendation model."""

    def test_valid_recommendation_https(self):
        rec = Recommendation(
            name="Verbal Reasoning",
            url="https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
            test_type="Ability & Aptitude",
        )
        assert rec.name == "Verbal Reasoning"
        assert rec.url.startswith("https://")
        assert rec.test_type == "Ability & Aptitude"

    def test_valid_recommendation_http(self):
        rec = Recommendation(
            name="Numerical Reasoning",
            url="http://www.shl.com/solutions/products/productcatalog/view/numerical-reasoning/",
            test_type="Ability & Aptitude",
        )
        assert rec.url.startswith("http://")

    def test_invalid_url_no_scheme(self):
        with pytest.raises(ValidationError) as exc_info:
            Recommendation(
                name="Test Assessment",
                url="www.shl.com/some-path",
                test_type="Personality",
            )
        assert "url" in str(exc_info.value).lower()

    def test_invalid_url_ftp_scheme(self):
        with pytest.raises(ValidationError):
            Recommendation(
                name="Test Assessment",
                url="ftp://files.shl.com/catalog",
                test_type="Personality",
            )


# --- ChatResponse tests ---


class TestChatResponse:
    """Tests for the ChatResponse model."""

    def test_valid_response_zero_recommendations_clarification(self):
        """Clarification case: reply present, no recommendations."""
        resp = ChatResponse(
            reply="What role are you hiring for?",
            recommendations=[],
            end_of_conversation=False,
        )
        assert resp.reply == "What role are you hiring for?"
        assert resp.recommendations == []
        assert resp.end_of_conversation is False

    def test_valid_response_with_recommendations(self):
        """Normal recommendation case with 1-10 items."""
        recs = [
            Recommendation(
                name=f"Assessment {i}",
                url=f"https://www.shl.com/products/{i}/",
                test_type="Ability",
            )
            for i in range(1, 6)
        ]
        resp = ChatResponse(
            reply="Here are my recommendations.",
            recommendations=recs,
            end_of_conversation=False,
        )
        assert len(resp.recommendations) == 5

    def test_valid_response_max_10_recommendations(self):
        """Boundary: exactly 10 recommendations is valid."""
        recs = [
            Recommendation(
                name=f"Assessment {i}",
                url=f"https://www.shl.com/products/{i}/",
                test_type="Cognitive",
            )
            for i in range(10)
        ]
        resp = ChatResponse(
            reply="Top 10 recommendations.",
            recommendations=recs,
            end_of_conversation=True,
        )
        assert len(resp.recommendations) == 10

    def test_invalid_response_more_than_10_recommendations(self):
        """Boundary: >10 recommendations must be rejected."""
        recs = [
            Recommendation(
                name=f"Assessment {i}",
                url=f"https://www.shl.com/products/{i}/",
                test_type="Cognitive",
            )
            for i in range(11)
        ]
        with pytest.raises(ValidationError) as exc_info:
            ChatResponse(
                reply="Too many recommendations.",
                recommendations=recs,
                end_of_conversation=False,
            )
        error_str = str(exc_info.value).lower()
        assert "recommendations" in error_str or "max_length" in error_str

    def test_defaults_empty_recommendations_and_false_eoc(self):
        """Verify defaults: recommendations=[], end_of_conversation=False."""
        resp = ChatResponse(reply="Just a reply.")
        assert resp.recommendations == []
        assert resp.end_of_conversation is False

    def test_invalid_empty_reply(self):
        """Reply must not be empty (min_length=1)."""
        with pytest.raises(ValidationError) as exc_info:
            ChatResponse(reply="", recommendations=[])
        error_str = str(exc_info.value).lower()
        assert "reply" in error_str or "min_length" in error_str

    def test_serialization_to_dict_roundtrip(self):
        """Serialization to dict and back produces identical model."""
        recs = [
            Recommendation(
                name="Verbal Reasoning",
                url="https://www.shl.com/products/verbal-reasoning/",
                test_type="Ability & Aptitude",
            )
        ]
        original = ChatResponse(
            reply="Here you go.",
            recommendations=recs,
            end_of_conversation=True,
        )
        data = original.model_dump()
        restored = ChatResponse(**data)
        assert restored == original

    def test_serialization_to_json_roundtrip(self):
        """Serialization to JSON string and back produces identical model."""
        recs = [
            Recommendation(
                name="Programming Skills",
                url="https://www.shl.com/products/programming/",
                test_type="Technical",
            ),
            Recommendation(
                name="Logical Reasoning",
                url="https://www.shl.com/products/logical/",
                test_type="Cognitive",
            ),
        ]
        original = ChatResponse(
            reply="Two great options for you.",
            recommendations=recs,
            end_of_conversation=False,
        )
        json_str = original.model_dump_json()
        restored = ChatResponse.model_validate_json(json_str)
        assert restored == original

    def test_json_output_field_names(self):
        """Ensure JSON output has exactly the expected field names."""
        resp = ChatResponse(
            reply="Hello",
            recommendations=[],
            end_of_conversation=False,
        )
        data = json.loads(resp.model_dump_json())
        assert set(data.keys()) == {"reply", "recommendations", "end_of_conversation"}
