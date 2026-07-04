"""Tests for the prompt builder function in app/llm/prompts.py."""

from app.llm.prompts import build_system_prompt, _format_assessments, _format_conversation_history
from app.models import Assessment


def _make_assessment(**overrides) -> Assessment:
    """Factory helper to create Assessment instances for testing."""
    defaults = {
        "name": "Verbal Reasoning",
        "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
        "test_type": "Ability & Aptitude",
        "description": "Measures the ability to understand written passages.",
        "duration": "25 minutes",
        "remote_testing": "Yes",
        "adaptive": "No",
    }
    defaults.update(overrides)
    return Assessment(**defaults)


class TestFormatAssessments:
    """Tests for _format_assessments helper."""

    def test_empty_list_returns_placeholder(self):
        result = _format_assessments([])
        assert result == "No assessments retrieved yet."

    def test_single_assessment_with_all_fields(self):
        assessment = _make_assessment()
        result = _format_assessments([assessment])
        assert "- Name: Verbal Reasoning" in result
        assert "  URL: https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/" in result
        assert "  Test Type: A" in result
        assert "  Description: Measures the ability to understand written passages." in result
        assert "  Duration: 25 minutes" in result

    def test_assessment_without_optional_fields(self):
        assessment = _make_assessment(description="", duration=None, remote_testing=None, adaptive=None)
        result = _format_assessments([assessment])
        assert "- Name: Verbal Reasoning" in result
        assert "  URL:" in result
        assert "  Test Type:" in result
        assert "Description" not in result
        assert "Duration" not in result
        assert "Remote" not in result
        assert "Adaptive" not in result

    def test_multiple_assessments_separated_by_blank_line(self):
        a1 = _make_assessment(name="Assessment One")
        a2 = _make_assessment(name="Assessment Two")
        result = _format_assessments([a1, a2])
        assert "- Name: Assessment One" in result
        assert "- Name: Assessment Two" in result
        # Two blocks separated by double newline
        assert "\n\n" in result


class TestFormatConversationHistory:
    """Tests for _format_conversation_history helper."""

    def test_none_returns_placeholder(self):
        result = _format_conversation_history(None)
        assert result == "No prior conversation."

    def test_empty_list_returns_placeholder(self):
        result = _format_conversation_history([])
        assert result == "No prior conversation."

    def test_single_message(self):
        history = [{"role": "user", "content": "I need an assessment for developers"}]
        result = _format_conversation_history(history)
        assert result == "User: I need an assessment for developers"

    def test_multiple_messages(self):
        history = [
            {"role": "user", "content": "I need an assessment for developers"},
            {"role": "assistant", "content": "What level of developer are you hiring for?"},
        ]
        result = _format_conversation_history(history)
        assert "User: I need an assessment for developers" in result
        assert "Assistant: What level of developer are you hiring for?" in result


class TestBuildSystemPrompt:
    """Tests for build_system_prompt function."""

    def test_basic_output_contains_key_sections(self):
        assessment = _make_assessment()
        result = build_system_prompt(
            retrieved_assessments=[assessment],
            turn_count=3,
            conversation_history=[{"role": "user", "content": "Hello"}],
        )
        # Contains role definition
        assert "SHL Assessment Recommendation Agent" in result
        # Contains turn count
        assert "Current turn count: 3/8" in result
        # Contains formatted assessment
        assert "Verbal Reasoning" in result
        # Contains conversation history
        assert "User: Hello" in result

    def test_empty_assessments_and_no_history(self):
        result = build_system_prompt(
            retrieved_assessments=[],
            turn_count=0,
            conversation_history=None,
        )
        assert "No assessments retrieved yet." in result
        assert "No prior conversation." in result
        assert "Current turn count: 0/8" in result

    def test_turn_count_zero(self):
        result = build_system_prompt(
            retrieved_assessments=[],
            turn_count=0,
        )
        assert "Current turn count: 0/8" in result

    def test_high_turn_count(self):
        result = build_system_prompt(
            retrieved_assessments=[],
            turn_count=7,
        )
        assert "Current turn count: 7/8" in result

    def test_response_format_json_intact(self):
        """Ensure the JSON example in RESPONSE_FORMAT is not broken by .format()."""
        result = build_system_prompt(
            retrieved_assessments=[],
            turn_count=1,
        )
        # The double braces in RESPONSE_FORMAT should render as single braces
        assert '"reply"' in result
        assert '"recommendations"' in result
        assert '"end_of_conversation"' in result

    def test_multiple_assessments_all_present(self):
        assessments = [
            _make_assessment(name="Test A", url="https://shl.com/a"),
            _make_assessment(name="Test B", url="https://shl.com/b"),
            _make_assessment(name="Test C", url="https://shl.com/c"),
        ]
        result = build_system_prompt(
            retrieved_assessments=assessments,
            turn_count=2,
        )
        assert "Test A" in result
        assert "Test B" in result
        assert "Test C" in result
