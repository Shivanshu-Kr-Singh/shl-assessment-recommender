"""Tests for app/llm/client.py LLMClient class."""

import asyncio
import json
import os
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from groq import APIConnectionError, APIStatusError, RateLimitError

from app.llm.client import LLMClient


class TestLLMClientInit:
    """Test LLMClient initialization and configuration."""

    def test_default_initialization(self, monkeypatch):
        """LLMClient uses default values when no env vars or args provided."""
        monkeypatch.delenv("PRIMARY_LLM", raising=False)
        monkeypatch.delenv("FALLBACK_LLM", raising=False)
        monkeypatch.delenv("PRIMARY_MODEL", raising=False)
        monkeypatch.delenv("FALLBACK_MODEL", raising=False)

        client = LLMClient()

        assert client.primary == "groq"
        assert client.fallback == "gemini"
        assert client.primary_model == "llama-3.1-8b-instant"
        assert client.fallback_model == "gemini-1.5-flash"

    def test_initialization_from_env_vars(self, monkeypatch):
        """LLMClient reads configuration from environment variables."""
        monkeypatch.setenv("PRIMARY_LLM", "gemini")
        monkeypatch.setenv("FALLBACK_LLM", "groq")
        monkeypatch.setenv("PRIMARY_MODEL", "gemini-1.5-flash")
        monkeypatch.setenv("FALLBACK_MODEL", "llama-3.1-8b-instant")
        monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient()

        assert client.primary == "gemini"
        assert client.fallback == "groq"
        assert client.primary_model == "gemini-1.5-flash"
        assert client.fallback_model == "llama-3.1-8b-instant"
        assert client.groq_api_key == "test-groq-key"
        assert client.gemini_api_key == "test-gemini-key"

    def test_initialization_with_explicit_args(self):
        """LLMClient uses explicit constructor arguments over env vars."""
        client = LLMClient(
            primary="gemini",
            fallback="groq",
            primary_model="gemini-1.5-flash",
            fallback_model="llama-3.1-8b-instant",
        )

        assert client.primary == "gemini"
        assert client.fallback == "groq"
        assert client.primary_model == "gemini-1.5-flash"
        assert client.fallback_model == "llama-3.1-8b-instant"

    def test_api_keys_loaded_from_env(self, monkeypatch):
        """LLMClient loads API keys from environment."""
        monkeypatch.setenv("GROQ_API_KEY", "my-groq-key")
        monkeypatch.setenv("GEMINI_API_KEY", "my-gemini-key")

        client = LLMClient()

        assert client.groq_api_key == "my-groq-key"
        assert client.gemini_api_key == "my-gemini-key"

    def test_missing_api_keys_default_to_empty(self, monkeypatch):
        """LLMClient defaults to empty strings when API keys are missing."""
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        client = LLMClient()

        assert client.groq_api_key == ""
        assert client.gemini_api_key == ""


class TestLLMClientGenerate:
    """Test LLMClient.generate() method with fallback and timeout."""

    @pytest.mark.asyncio
    async def test_generate_primary_success(self, monkeypatch):
        """generate() returns primary provider result on success."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient()

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Primary response"

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            return_value=mock_response
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            result = await client.generate(
                messages=[{"role": "user", "content": "Hello"}],
                system_prompt="You are helpful.",
            )

        assert result == "Primary response"

    @pytest.mark.asyncio
    async def test_generate_primary_fails_fallback_succeeds(self, monkeypatch):
        """generate() falls back to secondary provider when primary raises RateLimitError."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="groq", fallback="gemini")

        # Make groq raise RateLimitError
        mock_http_response = httpx.Response(
            status_code=429,
            request=httpx.Request("POST", "https://api.groq.com/"),
        )
        rate_limit_exc = RateLimitError(
            message="Rate limit exceeded",
            response=mock_http_response,
            body=None,
        )

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            side_effect=rate_limit_exc
        )

        # Make gemini succeed
        mock_gemini_response = MagicMock()
        mock_gemini_response.text = "Fallback response from Gemini"

        def fake_generate_content(messages):
            return mock_gemini_response

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance), \
             patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance):
            result = await client.generate(
                messages=[{"role": "user", "content": "Hello"}],
                system_prompt="You are helpful.",
            )

        assert result == "Fallback response from Gemini"

    @pytest.mark.asyncio
    async def test_generate_primary_5xx_triggers_fallback(self, monkeypatch):
        """generate() falls back on APIStatusError with 5xx status code."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="groq", fallback="gemini")

        # Make groq raise 500 error
        mock_http_response = httpx.Response(
            status_code=500,
            request=httpx.Request("POST", "https://api.groq.com/"),
        )
        api_error = APIStatusError(
            message="Internal server error",
            response=mock_http_response,
            body=None,
        )

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            side_effect=api_error
        )

        # Make gemini succeed
        mock_gemini_response = MagicMock()
        mock_gemini_response.text = "Gemini backup"

        def fake_generate_content(messages):
            return mock_gemini_response

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance), \
             patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance):
            result = await client.generate(
                messages=[{"role": "user", "content": "Hello"}],
                system_prompt="prompt",
            )

        assert result == "Gemini backup"

    @pytest.mark.asyncio
    async def test_generate_primary_4xx_not_429_raises(self, monkeypatch):
        """generate() does NOT fallback on non-5xx, non-429 APIStatusError (e.g., 400)."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient(primary="groq", fallback="gemini")

        mock_http_response = httpx.Response(
            status_code=400,
            request=httpx.Request("POST", "https://api.groq.com/"),
        )
        api_error = APIStatusError(
            message="Bad request",
            response=mock_http_response,
            body=None,
        )

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            side_effect=api_error
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            with pytest.raises(APIStatusError):
                await client.generate(
                    messages=[{"role": "user", "content": "Hello"}],
                    system_prompt="prompt",
                )

    @pytest.mark.asyncio
    async def test_generate_both_fail_returns_graceful_error(self, monkeypatch):
        """generate() returns graceful error JSON when both providers fail."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="groq", fallback="gemini")

        # Make groq raise RateLimitError
        mock_http_response = httpx.Response(
            status_code=429,
            request=httpx.Request("POST", "https://api.groq.com/"),
        )
        rate_limit_exc = RateLimitError(
            message="Rate limit exceeded",
            response=mock_http_response,
            body=None,
        )

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            side_effect=rate_limit_exc
        )

        # Make gemini also fail
        from google.api_core.exceptions import ResourceExhausted

        def fake_generate_content(messages):
            raise ResourceExhausted("Quota exceeded")

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance), \
             patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance):
            result = await client.generate(
                messages=[{"role": "user", "content": "Hello"}],
                system_prompt="prompt",
            )

        import json
        parsed = json.loads(result)
        assert "temporarily unable" in parsed["reply"]
        assert parsed["recommendations"] == []
        assert parsed["end_of_conversation"] is False

    @pytest.mark.asyncio
    async def test_generate_timeout_triggers_fallback(self, monkeypatch):
        """generate() falls back when primary times out after 15s."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="groq", fallback="gemini")

        # Make groq hang indefinitely (simulate timeout)
        async def slow_groq(*args, **kwargs):
            await asyncio.sleep(100)  # Will be cancelled by timeout

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = slow_groq

        # Make gemini succeed
        mock_gemini_response = MagicMock()
        mock_gemini_response.text = "Gemini after timeout"

        def fake_generate_content(messages):
            return mock_gemini_response

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        # Patch the timeout to be very short for test speed
        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance), \
             patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance), \
             patch.object(LLMClient, "_TIMEOUT_SECONDS", 0.1):
            result = await client.generate(
                messages=[{"role": "user", "content": "Hello"}],
                system_prompt="prompt",
            )

        assert result == "Gemini after timeout"

    @pytest.mark.asyncio
    async def test_generate_connection_error_triggers_fallback(self, monkeypatch):
        """generate() falls back when primary raises APIConnectionError."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="groq", fallback="gemini")

        connection_error = APIConnectionError(
            request=httpx.Request("POST", "https://api.groq.com/")
        )

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            side_effect=connection_error
        )

        # Make gemini succeed
        mock_gemini_response = MagicMock()
        mock_gemini_response.text = "Gemini after connection error"

        def fake_generate_content(messages):
            return mock_gemini_response

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance), \
             patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance):
            result = await client.generate(
                messages=[{"role": "user", "content": "Hello"}],
                system_prompt="prompt",
            )

        assert result == "Gemini after connection error"


class TestCallGroq:
    """Test LLMClient._call_groq() method."""

    @pytest.mark.asyncio
    async def test_call_groq_success(self, monkeypatch):
        """_call_groq returns response content on successful API call."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient()

        # Mock the AsyncGroq client
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Hello from Groq!"

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            return_value=mock_response
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            result = await client._call_groq(
                messages=[{"role": "user", "content": "Hi"}],
                system_prompt="You are helpful.",
            )

        assert result == "Hello from Groq!"
        mock_groq_instance.chat.completions.create.assert_awaited_once_with(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hi"},
            ],
        )

    @pytest.mark.asyncio
    async def test_call_groq_prepends_system_message(self, monkeypatch):
        """_call_groq prepends the system prompt as a system message."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient()

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Response"

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            return_value=mock_response
        )

        messages = [
            {"role": "user", "content": "First message"},
            {"role": "assistant", "content": "Reply"},
            {"role": "user", "content": "Second message"},
        ]

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            await client._call_groq(
                messages=messages,
                system_prompt="System instructions here.",
            )

        call_args = mock_groq_instance.chat.completions.create.call_args
        sent_messages = call_args.kwargs["messages"]

        assert sent_messages[0] == {"role": "system", "content": "System instructions here."}
        assert sent_messages[1:] == messages

    @pytest.mark.asyncio
    async def test_call_groq_uses_correct_model_when_primary(self, monkeypatch):
        """_call_groq uses primary_model when groq is the primary provider."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient(primary="groq", primary_model="llama-3.1-8b-instant")

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Response"

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            return_value=mock_response
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            await client._call_groq(
                messages=[{"role": "user", "content": "Hi"}],
                system_prompt="prompt",
            )

        call_args = mock_groq_instance.chat.completions.create.call_args
        assert call_args.kwargs["model"] == "llama-3.1-8b-instant"

    @pytest.mark.asyncio
    async def test_call_groq_uses_fallback_model_when_not_primary(self, monkeypatch):
        """_call_groq uses fallback_model when groq is the fallback provider."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient(
            primary="gemini",
            fallback="groq",
            primary_model="gemini-1.5-flash",
            fallback_model="llama-3.1-8b-instant",
        )

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Response"

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            return_value=mock_response
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            await client._call_groq(
                messages=[{"role": "user", "content": "Hi"}],
                system_prompt="prompt",
            )

        call_args = mock_groq_instance.chat.completions.create.call_args
        assert call_args.kwargs["model"] == "llama-3.1-8b-instant"

    @pytest.mark.asyncio
    async def test_call_groq_raises_rate_limit_error(self, monkeypatch):
        """_call_groq re-raises RateLimitError for fallback logic."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient()

        mock_response = httpx.Response(
            status_code=429,
            request=httpx.Request("POST", "https://api.groq.com/"),
        )
        rate_limit_exc = RateLimitError(
            message="Rate limit exceeded",
            response=mock_response,
            body=None,
        )

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            side_effect=rate_limit_exc
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            with pytest.raises(RateLimitError):
                await client._call_groq(
                    messages=[{"role": "user", "content": "Hi"}],
                    system_prompt="prompt",
                )

    @pytest.mark.asyncio
    async def test_call_groq_raises_api_status_error(self, monkeypatch):
        """_call_groq re-raises APIStatusError for fallback logic."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient()

        mock_response = httpx.Response(
            status_code=500,
            request=httpx.Request("POST", "https://api.groq.com/"),
        )
        api_error = APIStatusError(
            message="Internal server error",
            response=mock_response,
            body=None,
        )

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            side_effect=api_error
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            with pytest.raises(APIStatusError):
                await client._call_groq(
                    messages=[{"role": "user", "content": "Hi"}],
                    system_prompt="prompt",
                )

    @pytest.mark.asyncio
    async def test_call_groq_raises_connection_error(self, monkeypatch):
        """_call_groq re-raises APIConnectionError for fallback logic."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient()

        connection_error = APIConnectionError(request=httpx.Request("POST", "https://api.groq.com/"))

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            side_effect=connection_error
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            with pytest.raises(APIConnectionError):
                await client._call_groq(
                    messages=[{"role": "user", "content": "Hi"}],
                    system_prompt="prompt",
                )

    @pytest.mark.asyncio
    async def test_call_groq_handles_none_content(self, monkeypatch):
        """_call_groq returns empty string when response content is None."""
        monkeypatch.setenv("GROQ_API_KEY", "test-key")

        client = LLMClient()

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = None

        mock_groq_instance = AsyncMock()
        mock_groq_instance.chat.completions.create = AsyncMock(
            return_value=mock_response
        )

        with patch("app.llm.client.AsyncGroq", return_value=mock_groq_instance):
            result = await client._call_groq(
                messages=[{"role": "user", "content": "Hi"}],
                system_prompt="prompt",
            )

        assert result == ""


class TestCallGemini:
    """Test LLMClient._call_gemini() method."""

    @pytest.mark.asyncio
    async def test_call_gemini_success(self, monkeypatch):
        """_call_gemini returns response text on successful API call."""
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="gemini", primary_model="gemini-1.5-flash")

        mock_response = MagicMock()
        mock_response.text = "Hello from Gemini!"

        # Use a real function for generate_content to avoid InvalidSpecError in Python 3.14
        def fake_generate_content(messages):
            return mock_response

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.genai.configure") as mock_configure, \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance) as mock_model_cls:
            result = await client._call_gemini(
                messages=[{"role": "user", "content": "Hi"}],
                system_prompt="You are helpful.",
            )

        assert result == "Hello from Gemini!"
        mock_configure.assert_called_once_with(api_key="test-gemini-key")
        mock_model_cls.assert_called_once_with(
            model_name="gemini-1.5-flash",
            system_instruction="You are helpful.",
        )

    @pytest.mark.asyncio
    async def test_call_gemini_converts_assistant_to_model_role(self, monkeypatch):
        """_call_gemini converts 'assistant' role to 'model' for Gemini format."""
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="gemini", primary_model="gemini-1.5-flash")

        mock_response = MagicMock()
        mock_response.text = "Response"

        captured_messages = []

        def fake_generate_content(messages):
            captured_messages.extend(messages)
            return mock_response

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        messages = [
            {"role": "user", "content": "First message"},
            {"role": "assistant", "content": "Reply"},
            {"role": "user", "content": "Second message"},
        ]

        with patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance):
            await client._call_gemini(
                messages=messages,
                system_prompt="System prompt",
            )

        expected_messages = [
            {"role": "user", "parts": ["First message"]},
            {"role": "model", "parts": ["Reply"]},
            {"role": "user", "parts": ["Second message"]},
        ]
        assert captured_messages == expected_messages

    @pytest.mark.asyncio
    async def test_call_gemini_uses_primary_model_when_primary(self, monkeypatch):
        """_call_gemini uses primary_model when gemini is the primary provider."""
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="gemini", primary_model="gemini-1.5-flash")

        mock_response = MagicMock()
        mock_response.text = "Response"

        def fake_generate_content(messages):
            return mock_response

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance) as mock_model_cls:
            await client._call_gemini(
                messages=[{"role": "user", "content": "Hi"}],
                system_prompt="prompt",
            )

        mock_model_cls.assert_called_once_with(
            model_name="gemini-1.5-flash",
            system_instruction="prompt",
        )

    @pytest.mark.asyncio
    async def test_call_gemini_uses_fallback_model_when_not_primary(self, monkeypatch):
        """_call_gemini uses fallback_model when gemini is the fallback provider."""
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(
            primary="groq",
            fallback="gemini",
            primary_model="llama-3.1-8b-instant",
            fallback_model="gemini-1.5-flash",
        )

        mock_response = MagicMock()
        mock_response.text = "Response"

        def fake_generate_content(messages):
            return mock_response

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance) as mock_model_cls:
            await client._call_gemini(
                messages=[{"role": "user", "content": "Hi"}],
                system_prompt="prompt",
            )

        mock_model_cls.assert_called_once_with(
            model_name="gemini-1.5-flash",
            system_instruction="prompt",
        )

    @pytest.mark.asyncio
    async def test_call_gemini_raises_resource_exhausted(self, monkeypatch):
        """_call_gemini re-raises ResourceExhausted for fallback logic."""
        from google.api_core.exceptions import ResourceExhausted

        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="gemini", primary_model="gemini-1.5-flash")

        def fake_generate_content(messages):
            raise ResourceExhausted("Quota exceeded")

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance):
            with pytest.raises(ResourceExhausted):
                await client._call_gemini(
                    messages=[{"role": "user", "content": "Hi"}],
                    system_prompt="prompt",
                )

    @pytest.mark.asyncio
    async def test_call_gemini_raises_google_api_error(self, monkeypatch):
        """_call_gemini re-raises GoogleAPIError for fallback logic."""
        from google.api_core.exceptions import GoogleAPIError

        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="gemini", primary_model="gemini-1.5-flash")

        def fake_generate_content(messages):
            raise GoogleAPIError("API error")

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance):
            with pytest.raises(GoogleAPIError):
                await client._call_gemini(
                    messages=[{"role": "user", "content": "Hi"}],
                    system_prompt="prompt",
                )

    @pytest.mark.asyncio
    async def test_call_gemini_raises_value_error_on_blocked_response(self, monkeypatch):
        """_call_gemini re-raises ValueError when response is blocked."""
        monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

        client = LLMClient(primary="gemini", primary_model="gemini-1.5-flash")

        def fake_generate_content(messages):
            raise ValueError("Response was blocked due to safety settings")

        mock_model_instance = MagicMock()
        mock_model_instance.generate_content = fake_generate_content

        with patch("app.llm.client.genai.configure"), \
             patch("app.llm.client.genai.GenerativeModel", return_value=mock_model_instance):
            with pytest.raises(ValueError):
                await client._call_gemini(
                    messages=[{"role": "user", "content": "Hi"}],
                    system_prompt="prompt",
                )
