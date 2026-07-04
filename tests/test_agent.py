"""Tests for the Agent orchestration class."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.agent import Agent, _DEFAULT_RESPONSE
from app.models import Assessment


@pytest.fixture
def mock_store():
    """Create a mock AssessmentStore."""
    store = MagicMock()
    catalog_assessments = [
        Assessment(
            name="Verbal Reasoning",
            url="https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
            test_type="Ability & Aptitude",
            description="Measures verbal reasoning ability.",
        ),
        Assessment(
            name="Numerical Reasoning",
            url="https://www.shl.com/solutions/products/productcatalog/view/numerical-reasoning/",
            test_type="Ability & Aptitude",
            description="Measures numerical reasoning ability.",
        ),
    ]
    store._assessments = catalog_assessments
    store.search.return_value = catalog_assessments
    # OPQ32r not in this mock catalog, so get_by_name returns None
    store.get_by_name.return_value = None
    return store


@pytest.fixture
def mock_llm_client():
    """Create a mock LLMClient."""
    client = MagicMock()
    client.generate = AsyncMock()
    return client


@pytest.fixture
def agent(mock_store, mock_llm_client):
    """Create an Agent with mocked dependencies."""
    return Agent(store=mock_store, llm_client=mock_llm_client)


class TestAgentInit:
    """Tests for Agent initialization."""

    def test_init_stores_dependencies(self, mock_store, mock_llm_client):
        agent = Agent(store=mock_store, llm_client=mock_llm_client)
        assert agent.store is mock_store
        assert agent.llm_client is mock_llm_client


class TestAgentProcess:
    """Tests for the Agent.process() method."""

    @pytest.mark.asyncio
    async def test_process_returns_valid_response(self, agent, mock_llm_client):
        """process() returns dict with reply, recommendations, end_of_conversation."""
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "Here are some assessments for you.",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                }
            ],
            "end_of_conversation": False,
        })

        messages = [{"role": "user", "content": "I need a verbal reasoning test"}]
        result = await agent.process(messages)

        assert "reply" in result
        assert "recommendations" in result
        assert "end_of_conversation" in result
        assert result["reply"] == "Here are some assessments for you."
        assert len(result["recommendations"]) == 1
        assert result["end_of_conversation"] is False

    @pytest.mark.asyncio
    async def test_process_calls_store_search_with_combined_user_messages(
        self, agent, mock_store, mock_llm_client
    ):
        """process() searches the store using combined recent user messages (with expansions)."""
        mock_llm_client.generate.return_value = json.dumps(_DEFAULT_RESPONSE)

        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi, how can I help?"},
            {"role": "user", "content": "I need a coding test"},
        ]
        await agent.process(messages)

        # _build_search_query concatenates user messages and adds expansions for "coding"
        mock_store.search.assert_called_once()
        call_args = mock_store.search.call_args
        query = call_args[0][0]
        assert "Hello" in query
        assert "I need a coding test" in query
        assert "coding" in query

    @pytest.mark.asyncio
    async def test_process_calls_llm_with_messages_and_system_prompt(
        self, agent, mock_llm_client
    ):
        """process() calls llm_client.generate with messages and system prompt."""
        mock_llm_client.generate.return_value = json.dumps(_DEFAULT_RESPONSE)

        messages = [{"role": "user", "content": "Help me find an assessment"}]
        await agent.process(messages)

        mock_llm_client.generate.assert_called_once()
        call_kwargs = mock_llm_client.generate.call_args
        assert call_kwargs.kwargs["messages"] == messages
        assert "system_prompt" in call_kwargs.kwargs
        assert len(call_kwargs.kwargs["system_prompt"]) > 0

    @pytest.mark.asyncio
    async def test_process_handles_json_parse_failure(self, agent, mock_llm_client):
        """process() returns safe default on invalid JSON from LLM."""
        mock_llm_client.generate.return_value = "This is not valid JSON at all"

        messages = [{"role": "user", "content": "test"}]
        result = await agent.process(messages)

        assert result["reply"] == _DEFAULT_RESPONSE["reply"]
        assert result["recommendations"] == []
        assert result["end_of_conversation"] is False

    @pytest.mark.asyncio
    async def test_process_handles_markdown_wrapped_json(self, agent, mock_llm_client):
        """process() strips markdown code fences around JSON."""
        json_body = json.dumps({
            "reply": "Found some tests for you.",
            "recommendations": [],
            "end_of_conversation": False,
        })
        mock_llm_client.generate.return_value = f"```json\n{json_body}\n```"

        messages = [{"role": "user", "content": "test"}]
        result = await agent.process(messages)

        assert result["reply"] == "Found some tests for you."
        assert result["recommendations"] == []

    @pytest.mark.asyncio
    async def test_process_handles_empty_reply_in_llm_response(
        self, agent, mock_llm_client
    ):
        """process() uses default reply when LLM returns empty reply field."""
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "",
            "recommendations": [],
            "end_of_conversation": False,
        })

        messages = [{"role": "user", "content": "test"}]
        result = await agent.process(messages)

        assert result["reply"] == _DEFAULT_RESPONSE["reply"]

    @pytest.mark.asyncio
    async def test_process_handles_end_of_conversation_true(
        self, agent, mock_llm_client
    ):
        """process() correctly passes through end_of_conversation=true."""
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "Glad I could help!",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                }
            ],
            "end_of_conversation": True,
        })

        messages = [{"role": "user", "content": "Thanks, that's perfect"}]
        result = await agent.process(messages)

        assert result["end_of_conversation"] is True


class TestExtractLastUserMessage:
    """Tests for _extract_last_user_message helper."""

    def test_returns_last_user_message(self, agent):
        messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "second"},
        ]
        assert agent._extract_last_user_message(messages) == "second"

    def test_returns_empty_string_when_no_user_messages(self, agent):
        messages = [{"role": "assistant", "content": "hello"}]
        assert agent._extract_last_user_message(messages) == ""

    def test_returns_empty_string_for_empty_list(self, agent):
        assert agent._extract_last_user_message([]) == ""


class TestParseLlmResponse:
    """Tests for _parse_llm_response helper."""

    def test_parses_valid_json(self, agent):
        response = json.dumps({
            "reply": "Hello",
            "recommendations": [],
            "end_of_conversation": False,
        })
        result = agent._parse_llm_response(response)
        assert result["reply"] == "Hello"

    def test_returns_default_on_invalid_json(self, agent):
        result = agent._parse_llm_response("not json")
        assert result == _DEFAULT_RESPONSE

    def test_normalizes_non_bool_end_of_conversation(self, agent):
        response = json.dumps({
            "reply": "Hello",
            "recommendations": [],
            "end_of_conversation": "yes",
        })
        result = agent._parse_llm_response(response)
        assert result["end_of_conversation"] is False

    def test_normalizes_non_list_recommendations(self, agent):
        response = json.dumps({
            "reply": "Hello",
            "recommendations": "not a list",
            "end_of_conversation": False,
        })
        result = agent._parse_llm_response(response)
        assert result["recommendations"] == []


class TestBuildSearchQuery:
    """Tests for _build_search_query context extraction."""

    def test_single_user_message(self, agent):
        """Single user message becomes the search query as-is."""
        messages = [{"role": "user", "content": "I need an assessment"}]
        result = agent._build_search_query(messages)
        assert result == "I need an assessment"

    def test_multiple_user_messages_concatenated(self, agent):
        """Multiple user messages are concatenated with spaces."""
        messages = [
            {"role": "user", "content": "I need an assessment"},
            {"role": "assistant", "content": "What role?"},
            {"role": "user", "content": "for a software engineer"},
            {"role": "assistant", "content": "What level?"},
            {"role": "user", "content": "mid-level"},
        ]
        result = agent._build_search_query(messages)
        assert result == "I need an assessment for a software engineer mid-level"

    def test_limits_to_last_4_user_messages(self, agent):
        """Only the last 4 user messages are included in the query."""
        messages = [
            {"role": "user", "content": "first"},
            {"role": "user", "content": "second"},
            {"role": "user", "content": "third"},
            {"role": "user", "content": "fourth"},
            {"role": "user", "content": "fifth"},
        ]
        result = agent._build_search_query(messages)
        assert result == "second third fourth fifth"
        assert "first" not in result

    def test_skips_empty_user_messages(self, agent):
        """Empty or whitespace-only user messages are excluded."""
        messages = [
            {"role": "user", "content": "I need a test"},
            {"role": "user", "content": ""},
            {"role": "user", "content": "   "},
            {"role": "user", "content": "for coding skills"},
        ]
        result = agent._build_search_query(messages)
        assert "I need a test" in result
        assert "for coding skills" in result

    def test_ignores_assistant_messages(self, agent):
        """Assistant messages are not included in the search query."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "I can help with assessments"},
            {"role": "user", "content": "I want a verbal test"},
        ]
        result = agent._build_search_query(messages)
        assert "I can help" not in result
        assert result == "Hello I want a verbal test"

    def test_empty_messages_returns_empty_string(self, agent):
        """Empty message list returns empty string."""
        result = agent._build_search_query([])
        assert result == ""

    def test_no_user_messages_returns_empty_string(self, agent):
        """Messages with no user role returns empty string."""
        messages = [{"role": "assistant", "content": "Hello"}]
        result = agent._build_search_query(messages)
        assert result == ""


class TestDetectIntent:
    """Tests for _detect_intent heuristic logic."""

    def test_compare_intent_with_compare_keyword(self, agent):
        """Messages with 'compare' trigger compare intent."""
        messages = [{"role": "user", "content": "Compare Verbal Reasoning and Numerical Reasoning"}]
        assert agent._detect_intent(messages) == "compare"

    def test_compare_intent_with_versus(self, agent):
        """Messages with 'versus' trigger compare intent."""
        messages = [{"role": "user", "content": "Verbal Reasoning versus Numerical Reasoning"}]
        assert agent._detect_intent(messages) == "compare"

    def test_compare_intent_with_vs(self, agent):
        """Messages with ' vs ' trigger compare intent."""
        messages = [{"role": "user", "content": "Verbal Reasoning vs Numerical Reasoning"}]
        assert agent._detect_intent(messages) == "compare"

    def test_compare_intent_with_difference_between(self, agent):
        """Messages with 'difference between' trigger compare intent."""
        messages = [{"role": "user", "content": "What is the difference between these two tests?"}]
        assert agent._detect_intent(messages) == "compare"

    def test_compare_intent_with_which_is_better(self, agent):
        """Messages with 'which is better' trigger compare intent."""
        messages = [{"role": "user", "content": "Which is better for my use case?"}]
        assert agent._detect_intent(messages) == "compare"

    def test_refine_intent_with_shorter_after_recommendations(self, agent):
        """Refine intent when user says 'shorter' after receiving recommendations."""
        messages = [
            {"role": "user", "content": "I need an assessment for engineers"},
            {"role": "assistant", "content": "Here are my top picks: recommend assessment X"},
            {"role": "user", "content": "I need something shorter"},
        ]
        assert agent._detect_intent(messages) == "refine"

    def test_refine_intent_with_different_after_recommendations(self, agent):
        """Refine intent when user says 'different' after recommendations."""
        messages = [
            {"role": "user", "content": "Need a test for sales"},
            {"role": "assistant", "content": "I recommend these assessments from the shortlist"},
            {"role": "user", "content": "Can you suggest something different?"},
        ]
        assert agent._detect_intent(messages) == "refine"

    def test_refine_intent_with_instead_after_recommendations(self, agent):
        """Refine intent when user says 'instead' after recommendations."""
        messages = [
            {"role": "user", "content": "Assessment for developer"},
            {"role": "assistant", "content": "Here are my recommendations for assessment..."},
            {"role": "user", "content": "Give me personality tests instead"},
        ]
        assert agent._detect_intent(messages) == "refine"

    def test_no_refine_without_prior_recommendations(self, agent):
        """Refine keywords don't trigger refine if no prior recommendations exist."""
        messages = [
            {"role": "user", "content": "I need something shorter"},
        ]
        # No prior assistant messages with recommendations, so it won't be "refine"
        assert agent._detect_intent(messages) != "refine"

    def test_recommend_intent_with_role_mention(self, agent):
        """Messages mentioning specific roles trigger recommend intent."""
        messages = [{"role": "user", "content": "I need an assessment for a software engineer"}]
        assert agent._detect_intent(messages) == "recommend"

    def test_recommend_intent_with_skill_mention(self, agent):
        """Messages mentioning specific skills trigger recommend intent."""
        messages = [{"role": "user", "content": "I want to test numerical reasoning"}]
        assert agent._detect_intent(messages) == "recommend"

    def test_recommend_intent_with_high_turn_count(self, agent):
        """High turn count (>=4) triggers recommend intent."""
        messages = [
            {"role": "user", "content": "I need a test"},
            {"role": "assistant", "content": "What role?"},
            {"role": "user", "content": "marketing"},
            {"role": "assistant", "content": "What level?"},
            {"role": "user", "content": "senior"},
        ]
        # turn_count is 5, which is >= 4
        assert agent._detect_intent(messages) == "recommend"

    def test_clarify_intent_for_vague_query(self, agent):
        """Vague queries with no role/skill and low turn count return clarify."""
        messages = [{"role": "user", "content": "I need a test"}]
        assert agent._detect_intent(messages) == "clarify"

    def test_clarify_intent_for_short_greeting(self, agent):
        """Short greetings return clarify intent."""
        messages = [{"role": "user", "content": "Hello"}]
        assert agent._detect_intent(messages) == "clarify"

    def test_compare_takes_priority_over_recommend(self, agent):
        """Compare intent takes priority even with role/skill keywords present."""
        messages = [
            {"role": "user", "content": "Compare Verbal Reasoning vs Numerical for engineers"},
        ]
        assert agent._detect_intent(messages) == "compare"

    def test_compare_takes_priority_over_refine(self, agent):
        """Compare intent takes priority over refine even with prior recommendations."""
        messages = [
            {"role": "user", "content": "I need a test for developers"},
            {"role": "assistant", "content": "Here are my recommendations"},
            {"role": "user", "content": "Can you compare these different ones?"},
        ]
        assert agent._detect_intent(messages) == "compare"


class TestHasPriorRecommendations:
    """Tests for _has_prior_recommendations helper."""

    def test_detects_recommendations_in_assistant_message(self, agent):
        """Returns True when assistant message contains recommendation indicators."""
        messages = [
            {"role": "user", "content": "I need a test"},
            {"role": "assistant", "content": "Here are my top picks for assessment recommendations."},
        ]
        assert agent._has_prior_recommendations(messages) is True

    def test_detects_shl_url_in_assistant_message(self, agent):
        """Returns True when assistant message contains shl.com URL."""
        messages = [
            {"role": "user", "content": "I need a test"},
            {"role": "assistant", "content": "Check out https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/"},
        ]
        assert agent._has_prior_recommendations(messages) is True

    def test_returns_false_with_no_assistant_messages(self, agent):
        """Returns False when there are no assistant messages."""
        messages = [{"role": "user", "content": "Hello"}]
        assert agent._has_prior_recommendations(messages) is False

    def test_returns_false_with_generic_assistant_messages(self, agent):
        """Returns False when assistant messages don't contain recommendation indicators."""
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi! How can I help you today?"},
        ]
        assert agent._has_prior_recommendations(messages) is False

    def test_ignores_user_messages(self, agent):
        """Only checks assistant messages, not user messages."""
        messages = [
            {"role": "user", "content": "Can you recommend something?"},
        ]
        assert agent._has_prior_recommendations(messages) is False


class TestTurnAwareness:
    """Tests for turn-awareness logic (Requirements 11.1, 11.2)."""

    @pytest.mark.asyncio
    async def test_turn_count_passed_to_system_prompt_at_6(
        self, agent, mock_llm_client
    ):
        """When turn_count >= 6, system prompt includes turn count for convergence."""
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "Based on what you've told me, here are my recommendations.",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                }
            ],
            "end_of_conversation": False,
        })

        # 6 messages: 3 user + 3 assistant
        messages = [
            {"role": "user", "content": "I need an assessment"},
            {"role": "assistant", "content": "What role are you hiring for?"},
            {"role": "user", "content": "Software engineer"},
            {"role": "assistant", "content": "What skills do you want to test?"},
            {"role": "user", "content": "Problem solving and coding"},
            {"role": "assistant", "content": "What seniority level?"},
        ]
        result = await agent.process(messages)

        # Verify system prompt contains the turn count
        call_kwargs = mock_llm_client.generate.call_args
        system_prompt = call_kwargs.kwargs["system_prompt"]
        assert "6" in system_prompt
        # The prompt should reference turn count for convergence
        assert "turn count" in system_prompt.lower() or "turn" in system_prompt.lower()

    @pytest.mark.asyncio
    async def test_warns_when_no_convergence_at_turn_6(
        self, agent, mock_llm_client
    ):
        """Logs a warning when turn_count >= 6 but LLM returns no recommendations."""
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "What else can you tell me about the role?",
            "recommendations": [],
            "end_of_conversation": False,
        })

        # 6 messages total
        messages = [
            {"role": "user", "content": "I need an assessment"},
            {"role": "assistant", "content": "What role?"},
            {"role": "user", "content": "Some role"},
            {"role": "assistant", "content": "What skills?"},
            {"role": "user", "content": "Some skills"},
            {"role": "assistant", "content": "What level?"},
        ]

        with patch("app.agent.logger") as mock_logger:
            result = await agent.process(messages)

        # Should have logged a warning about non-convergence
        mock_logger.warning.assert_any_call(
            "agent_turn_awareness_no_convergence",
            turn_count=6,
            message="LLM did not provide recommendations despite turn count >= 6",
        )
        # The response should still be valid
        assert result["recommendations"] == []
        assert result["reply"] == "What else can you tell me about the role?"

    @pytest.mark.asyncio
    async def test_no_warning_when_converged_at_turn_6(
        self, agent, mock_llm_client
    ):
        """No warning logged when turn_count >= 6 and LLM provides recommendations."""
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "Here are my best recommendations for you.",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                }
            ],
            "end_of_conversation": False,
        })

        # 7 messages total
        messages = [
            {"role": "user", "content": "I need an assessment"},
            {"role": "assistant", "content": "What role?"},
            {"role": "user", "content": "Software engineer"},
            {"role": "assistant", "content": "What skills?"},
            {"role": "user", "content": "Coding"},
            {"role": "assistant", "content": "What level?"},
            {"role": "user", "content": "Senior"},
        ]

        with patch("app.agent.logger") as mock_logger:
            result = await agent.process(messages)

        # Should NOT have logged the non-convergence warning
        warning_calls = [
            call for call in mock_logger.warning.call_args_list
            if call.args and call.args[0] == "agent_turn_awareness_no_convergence"
        ]
        assert len(warning_calls) == 0
        assert len(result["recommendations"]) == 1

    @pytest.mark.asyncio
    async def test_no_warning_when_below_turn_6(self, agent, mock_llm_client):
        """No warning logged when turn_count < 6 even with empty recommendations."""
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "What role are you hiring for?",
            "recommendations": [],
            "end_of_conversation": False,
        })

        # Only 3 messages, below threshold
        messages = [
            {"role": "user", "content": "I need an assessment"},
            {"role": "assistant", "content": "What role?"},
            {"role": "user", "content": "Not sure yet"},
        ]

        with patch("app.agent.logger") as mock_logger:
            result = await agent.process(messages)

        # Should NOT have logged the non-convergence warning
        warning_calls = [
            call for call in mock_logger.warning.call_args_list
            if call.args and call.args[0] == "agent_turn_awareness_no_convergence"
        ]
        assert len(warning_calls) == 0


class TestValidUrls:
    """Tests for _valid_urls cached property."""

    def test_valid_urls_contains_catalog_urls(self, agent):
        """_valid_urls set contains all URLs from the store's _assessments."""
        urls = agent._valid_urls
        assert "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/" in urls
        assert "https://www.shl.com/solutions/products/productcatalog/view/numerical-reasoning/" in urls

    def test_valid_urls_is_a_set(self, agent):
        """_valid_urls is a set for O(1) lookup."""
        assert isinstance(agent._valid_urls, set)

    def test_valid_urls_has_correct_count(self, agent):
        """_valid_urls has the same count as catalog assessments."""
        assert len(agent._valid_urls) == 2


class TestPostProcessResponse:
    """Tests for _post_process_response method."""

    def test_removes_recommendations_with_invalid_urls(self, agent):
        """Recommendations with URLs not in catalog are removed."""
        response = {
            "reply": "Here are some tests.",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                },
                {
                    "name": "Fake Assessment",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/fake-test/",
                    "test_type": "Fake Type",
                },
            ],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert len(result["recommendations"]) == 1
        assert result["recommendations"][0]["name"] == "Verbal Reasoning"

    def test_removes_recommendations_with_empty_name(self, agent):
        """Recommendations with empty name are removed."""
        response = {
            "reply": "Here are some tests.",
            "recommendations": [
                {
                    "name": "",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                },
            ],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert len(result["recommendations"]) == 0

    def test_removes_recommendations_with_empty_url(self, agent):
        """Recommendations with empty url are removed."""
        response = {
            "reply": "Here are some tests.",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "",
                    "test_type": "Ability & Aptitude",
                },
            ],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert len(result["recommendations"]) == 0

    def test_removes_recommendations_with_empty_test_type(self, agent):
        """Recommendations with empty test_type are removed."""
        response = {
            "reply": "Here are some tests.",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "",
                },
            ],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert len(result["recommendations"]) == 0

    def test_removes_recommendations_missing_required_fields(self, agent):
        """Recommendations missing required fields are removed."""
        response = {
            "reply": "Here are some tests.",
            "recommendations": [
                {"name": "Verbal Reasoning"},  # missing url and test_type
            ],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert len(result["recommendations"]) == 0

    def test_clamps_recommendations_to_10(self, mock_llm_client):
        """More than 10 recommendations are truncated to 10."""
        # Create a store with 12 assessments for valid URLs
        assessments = [
            Assessment(
                name=f"Test {i}",
                url=f"https://www.shl.com/solutions/products/productcatalog/view/test-{i}/",
                test_type="Ability & Aptitude",
                description=f"Test {i} description.",
            )
            for i in range(12)
        ]
        store = MagicMock()
        store._assessments = assessments
        store.search.return_value = assessments[:10]
        agent = Agent(store=store, llm_client=mock_llm_client)

        response = {
            "reply": "Here are many tests.",
            "recommendations": [
                {
                    "name": f"Test {i}",
                    "url": f"https://www.shl.com/solutions/products/productcatalog/view/test-{i}/",
                    "test_type": "Ability & Aptitude",
                }
                for i in range(12)
            ],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert len(result["recommendations"]) == 10

    def test_preserves_valid_recommendations(self, agent):
        """Valid recommendations with catalog URLs are preserved."""
        response = {
            "reply": "Here are some tests.",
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
        result = agent._post_process_response(response, [])
        assert len(result["recommendations"]) == 2

    def test_ensures_reply_non_empty(self, agent):
        """Empty reply is replaced with default."""
        response = {
            "reply": "",
            "recommendations": [],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert result["reply"] == _DEFAULT_RESPONSE["reply"]

    def test_ensures_reply_whitespace_only_replaced(self, agent):
        """Whitespace-only reply is replaced with default."""
        response = {
            "reply": "   ",
            "recommendations": [],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert result["reply"] == _DEFAULT_RESPONSE["reply"]

    def test_ensures_end_of_conversation_is_bool(self, agent):
        """Non-boolean end_of_conversation is normalized to False."""
        response = {
            "reply": "Hello",
            "recommendations": [],
            "end_of_conversation": "yes",
        }
        result = agent._post_process_response(response, [])
        assert result["end_of_conversation"] is False

    def test_handles_non_dict_recommendations_in_list(self, agent):
        """Non-dict items in recommendations list are removed."""
        response = {
            "reply": "Here are some tests.",
            "recommendations": [
                "not a dict",
                123,
                None,
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                },
            ],
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert len(result["recommendations"]) == 1
        assert result["recommendations"][0]["name"] == "Verbal Reasoning"

    def test_handles_non_list_recommendations(self, agent):
        """Non-list recommendations field is normalized to empty list."""
        response = {
            "reply": "Hello",
            "recommendations": "not a list",
            "end_of_conversation": False,
        }
        result = agent._post_process_response(response, [])
        assert result["recommendations"] == []

    @pytest.mark.asyncio
    async def test_post_process_called_in_process_pipeline(
        self, agent, mock_llm_client
    ):
        """_post_process_response is called as part of the process() pipeline."""
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "Here are some tests for you.",
            "recommendations": [
                {
                    "name": "Verbal Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
                    "test_type": "Ability & Aptitude",
                },
                {
                    "name": "Hallucinated Test",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/hallucinated/",
                    "test_type": "Fake",
                },
            ],
            "end_of_conversation": False,
        })

        messages = [{"role": "user", "content": "I need a verbal reasoning test"}]
        result = await agent.process(messages)

        # Hallucinated URL should be filtered out
        assert len(result["recommendations"]) == 1
        assert result["recommendations"][0]["name"] == "Verbal Reasoning"



class TestBehavioralPaths:
    """End-to-end behavioral path tests with mocked LLM.

    These tests exercise the full process() pipeline for each intent path,
    verifying that representative conversation histories produce the expected
    flow (scope check → intent detection → retrieval → LLM → response).

    Validates: Requirements 5.1, 6.1, 7.1, 8.1, 9.1
    """

    @pytest.mark.asyncio
    async def test_clarify_path_vague_input(self, agent, mock_store, mock_llm_client):
        """Vague 'I need a test' triggers clarify behavior: LLM asked, empty recs returned.

        Validates: Requirement 5.1 - vague query returns clarifying question with empty recs.
        """
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "I'd be happy to help! Could you tell me what role you're hiring for and what skills you want to assess?",
            "recommendations": [],
            "end_of_conversation": False,
        })

        messages = [{"role": "user", "content": "I need a test"}]
        result = await agent.process(messages)

        # Should call store and LLM (not short-circuited by scope check)
        mock_store.search.assert_called_once()
        mock_llm_client.generate.assert_called_once()

        # Response should be a clarifying question with no recommendations
        assert "role" in result["reply"].lower() or "skill" in result["reply"].lower() or "help" in result["reply"].lower()
        assert result["recommendations"] == []
        assert result["end_of_conversation"] is False

    @pytest.mark.asyncio
    async def test_recommend_path_specific_role(self, agent, mock_store, mock_llm_client):
        """Specific role/skill query triggers recommend behavior: retrieval + recommendations.

        Validates: Requirement 6.1 - sufficient context yields 1-10 assessment recommendations.
        """
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "Based on your need for a software engineer assessment focusing on problem-solving, here are my recommendations:",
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
        })

        messages = [
            {"role": "user", "content": "I need assessments for a software engineer role focusing on problem-solving"}
        ]
        result = await agent.process(messages)

        # Retrieval should be called with the user's message context
        mock_store.search.assert_called_once()
        mock_llm_client.generate.assert_called_once()

        # Response should have non-empty recommendations
        assert len(result["recommendations"]) == 2
        assert result["recommendations"][0]["name"] == "Verbal Reasoning"
        assert result["reply"] != ""
        assert result["end_of_conversation"] is False

    @pytest.mark.asyncio
    async def test_refine_path_changed_constraint(self, agent, mock_store, mock_llm_client):
        """User changes constraints after recommendations → updated shortlist.

        Validates: Requirement 7.1 - changed constraints produce updated recommendations.
        """
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "I've updated the recommendations based on your preference for shorter assessments. Here are tests under 20 minutes:",
            "recommendations": [
                {
                    "name": "Numerical Reasoning",
                    "url": "https://www.shl.com/solutions/products/productcatalog/view/numerical-reasoning/",
                    "test_type": "Ability & Aptitude",
                },
            ],
            "end_of_conversation": False,
        })

        # Conversation history shows prior recommendations, then user refines
        messages = [
            {"role": "user", "content": "I need assessments for a data analyst"},
            {"role": "assistant", "content": "Here are my top recommendations for a data analyst role: Verbal Reasoning and Numerical Reasoning assessments."},
            {"role": "user", "content": "I need something shorter, under 20 minutes"},
        ]
        result = await agent.process(messages)

        # Should call store with combined user context and LLM for refined response
        mock_store.search.assert_called_once()
        mock_llm_client.generate.assert_called_once()

        # The system prompt should reflect the full conversation context
        call_kwargs = mock_llm_client.generate.call_args
        assert call_kwargs.kwargs["messages"] == messages

        # Response should have updated recommendations reflecting refinement
        assert len(result["recommendations"]) == 1
        assert result["recommendations"][0]["name"] == "Numerical Reasoning"
        assert result["end_of_conversation"] is False

    @pytest.mark.asyncio
    async def test_compare_path_assessment_comparison(self, agent, mock_store, mock_llm_client):
        """User asks to compare assessments → comparison response provided.

        Validates: Requirement 8.1 - comparison request returns grounded comparison.
        """
        mock_llm_client.generate.return_value = json.dumps({
            "reply": "Here's a comparison: Verbal Reasoning measures understanding of written passages (25 min), while Numerical Reasoning focuses on mathematical data interpretation (25 min). Both are Ability & Aptitude tests.",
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
        })

        messages = [
            {"role": "user", "content": "Compare Verbal Reasoning and Numerical Reasoning"}
        ]
        result = await agent.process(messages)

        # Should proceed through full pipeline (not blocked by scope check)
        mock_store.search.assert_called_once()
        mock_llm_client.generate.assert_called_once()

        # Response should include both assessments being compared
        assert len(result["recommendations"]) == 2
        names = [r["name"] for r in result["recommendations"]]
        assert "Verbal Reasoning" in names
        assert "Numerical Reasoning" in names
        # Reply should contain comparison content
        assert "comparison" in result["reply"].lower() or "verbal" in result["reply"].lower()
        assert result["end_of_conversation"] is False

    @pytest.mark.asyncio
    async def test_out_of_scope_path_weather_question(self, agent, mock_store, mock_llm_client):
        """Out-of-scope 'weather' question → immediate refusal, no LLM call.

        Validates: Requirement 9.1 - off-topic questions are refused with redirect.
        """
        messages = [{"role": "user", "content": "What's the weather forecast for tomorrow?"}]
        result = await agent.process(messages)

        # Should NOT call store or LLM — short-circuited by scope classifier
        mock_store.search.assert_not_called()
        mock_llm_client.generate.assert_not_called()

        # Response is the standard out-of-scope refusal
        assert "SHL assessment" in result["reply"]
        assert result["recommendations"] == []
        assert result["end_of_conversation"] is False
