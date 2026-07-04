"""LLM client with automatic fallback between providers.

Provides a unified interface for generating LLM responses using a
configurable primary provider (default: Groq) with automatic fallback
to a secondary provider (default: Gemini) on rate-limit or error.
"""

import asyncio
import os

import google.generativeai as genai
from dotenv import load_dotenv
from google.api_core.exceptions import ResourceExhausted, GoogleAPIError
from groq import AsyncGroq, APIConnectionError, APIStatusError, RateLimitError

from app.logging_config import get_logger

# Load environment variables from .env file
load_dotenv()

logger = get_logger(__name__)


class LLMClient:
    """LLM client with primary/fallback provider support.

    Manages LLM provider calls with automatic fallback when the primary
    provider is rate-limited, returns a server error, or times out.

    Configuration is loaded from environment variables:
        - GROQ_API_KEY: API key for Groq provider
        - GEMINI_API_KEY: API key for Gemini provider
        - PRIMARY_LLM: Primary provider name (default: "groq")
        - FALLBACK_LLM: Fallback provider name (default: "gemini")
        - PRIMARY_MODEL: Model for primary provider (default: "llama-3.1-8b-instant")
        - FALLBACK_MODEL: Model for fallback provider (default: "gemini-1.5-flash")

    Usage:
        client = LLMClient()
        response = await client.generate(
            messages=[{"role": "user", "content": "Hello"}],
            system_prompt="You are a helpful assistant.",
        )
    """

    def __init__(
        self,
        primary: str | None = None,
        fallback: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
    ) -> None:
        """Initialize the LLM client with provider configuration.

        Args:
            primary: Primary provider name. Defaults to PRIMARY_LLM env var or "groq".
            fallback: Fallback provider name. Defaults to FALLBACK_LLM env var or "gemini".
            primary_model: Model for primary provider. Defaults to PRIMARY_MODEL env var
                or "llama-3.1-8b-instant".
            fallback_model: Model for fallback provider. Defaults to FALLBACK_MODEL env var
                or "gemini-1.5-flash".
        """
        self.primary = primary or os.getenv("PRIMARY_LLM", "groq")
        self.fallback = fallback or os.getenv("FALLBACK_LLM", "gemini")
        self.primary_model = primary_model or os.getenv(
            "PRIMARY_MODEL", "llama-3.1-8b-instant"
        )
        self.fallback_model = fallback_model or os.getenv(
            "FALLBACK_MODEL", "gemini-1.5-flash"
        )

        # Load API keys from environment
        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "")

        logger.info(
            "llm_client_initialized",
            primary=self.primary,
            fallback=self.fallback,
            primary_model=self.primary_model,
            fallback_model=self.fallback_model,
        )

    async def _call_groq(self, messages: list[dict], system_prompt: str) -> str:
        """Call the Groq API using the AsyncGroq SDK.

        Constructs a message list with a system message prepended, then calls
        the Groq chat completions endpoint.

        Args:
            messages: List of message dicts with "role" and "content" keys.
            system_prompt: The system prompt to guide LLM behavior.

        Returns:
            The generated response content as a string.

        Raises:
            RateLimitError: When the API returns 429 (rate limit exceeded).
            APIStatusError: When the API returns a non-2xx status code.
            APIConnectionError: When unable to connect to the Groq API.
        """
        model = (
            self.primary_model if self.primary == "groq" else self.fallback_model
        )

        logger.info(
            "groq_call_started",
            provider="groq",
            model=model,
            message_count=len(messages),
        )

        client = AsyncGroq(api_key=self.groq_api_key)

        # Build full messages list with system prompt prepended
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        try:
            response = await client.chat.completions.create(
                model=model,
                messages=full_messages,
            )

            content = response.choices[0].message.content or ""

            logger.info(
                "groq_call_success",
                provider="groq",
                model=model,
                response_length=len(content),
            )

            return content

        except RateLimitError as exc:
            logger.warning(
                "groq_call_rate_limited",
                provider="groq",
                model=model,
                error=str(exc),
            )
            raise

        except APIStatusError as exc:
            logger.error(
                "groq_call_api_error",
                provider="groq",
                model=model,
                status_code=exc.status_code,
                error=str(exc),
            )
            raise

        except APIConnectionError as exc:
            logger.error(
                "groq_call_connection_error",
                provider="groq",
                model=model,
                error=str(exc),
            )
            raise

    async def _call_gemini(self, messages: list[dict], system_prompt: str) -> str:
        """Call the Google Gemini API using the google-generativeai SDK.

        Configures the SDK with the API key, creates a GenerativeModel with
        the system prompt as system_instruction, converts messages to Gemini's
        expected format (user/model roles), and generates a response.

        Since google-generativeai does not support native async, the blocking
        call is wrapped in asyncio.to_thread().

        Args:
            messages: List of message dicts with "role" and "content" keys.
                Roles should be "user" or "assistant" (converted to "model").
            system_prompt: The system prompt passed as system_instruction.

        Returns:
            The generated response content as a string.

        Raises:
            ResourceExhausted: When the API returns 429 (rate limit/quota exceeded).
            GoogleAPIError: When the API returns any other error.
            ValueError: When the response is blocked or has no valid content.
        """
        model_name = (
            self.primary_model if self.primary == "gemini" else self.fallback_model
        )

        logger.info(
            "gemini_call_started",
            provider="gemini",
            model=model_name,
            message_count=len(messages),
        )

        # Configure the SDK with the API key
        genai.configure(api_key=self.gemini_api_key)

        # Create the generative model with system instruction
        model = genai.GenerativeModel(
            model_name=model_name,
            system_instruction=system_prompt,
        )

        # Convert messages to Gemini format:
        # Gemini expects "user" and "model" roles (not "assistant")
        gemini_messages = []
        for msg in messages:
            role = msg["role"]
            if role == "assistant":
                role = "model"
            gemini_messages.append({"role": role, "parts": [msg["content"]]})

        try:
            # Wrap the synchronous SDK call in asyncio.to_thread
            response = await asyncio.to_thread(
                model.generate_content, gemini_messages
            )

            content = response.text

            logger.info(
                "gemini_call_success",
                provider="gemini",
                model=model_name,
                response_length=len(content),
            )

            return content

        except ResourceExhausted as exc:
            logger.warning(
                "gemini_call_rate_limited",
                provider="gemini",
                model=model_name,
                error=str(exc),
            )
            raise

        except GoogleAPIError as exc:
            logger.error(
                "gemini_call_api_error",
                provider="gemini",
                model=model_name,
                error=str(exc),
            )
            raise

        except ValueError as exc:
            logger.error(
                "gemini_call_response_error",
                provider="gemini",
                model=model_name,
                error=str(exc),
            )
            raise

    _TIMEOUT_SECONDS: float = 15.0

    _GRACEFUL_ERROR_RESPONSE: str = (
        '{"reply": "I apologize, but I am temporarily unable to process your '
        'request. Please try again shortly.", "recommendations": [], '
        '"end_of_conversation": false}'
    )

    def _get_provider_method(self, provider: str):
        """Return the async provider method for the given provider name."""
        providers = {
            "groq": self._call_groq,
            "gemini": self._call_gemini,
        }
        return providers.get(provider)

    async def generate(self, messages: list[dict], system_prompt: str) -> str:
        """Generate a response from the LLM.

        Attempts the primary provider first with a 15-second timeout. On
        rate-limit (429), server error (5xx), connection error, or timeout,
        falls back to the secondary provider (also with a 15-second timeout).
        If both fail, returns a graceful error JSON message.

        Args:
            messages: List of message dicts with "role" and "content" keys.
                Example: [{"role": "user", "content": "Hello"}]
            system_prompt: The system prompt to guide LLM behavior.

        Returns:
            The generated response text from the LLM, or a graceful error
            JSON string if both providers fail.
        """
        logger.info(
            "llm_generate_called",
            primary=self.primary,
            fallback=self.fallback,
            primary_model=self.primary_model,
            message_count=len(messages),
        )

        # Determine provider methods
        primary_method = self._get_provider_method(self.primary)
        fallback_method = self._get_provider_method(self.fallback)

        # Exceptions that should trigger fallback
        retriable_exceptions = (
            RateLimitError,
            APIConnectionError,
            ResourceExhausted,
            GoogleAPIError,
            asyncio.TimeoutError,
        )

        # Try primary provider
        try:
            result = await asyncio.wait_for(
                primary_method(messages, system_prompt),
                timeout=self._TIMEOUT_SECONDS,
            )
            logger.info(
                "llm_generate_success",
                provider=self.primary,
                fallback_used=False,
            )
            return result
        except RateLimitError as exc:
            logger.warning(
                "llm_primary_failed",
                provider=self.primary,
                error_type="RateLimitError",
                error=str(exc),
            )
        except APIStatusError as exc:
            # Only fallback on 5xx server errors
            if exc.status_code >= 500:
                logger.warning(
                    "llm_primary_failed_5xx",
                    provider=self.primary,
                    status_code=exc.status_code,
                    error=str(exc),
                )
            else:
                raise
        except retriable_exceptions as exc:
            logger.warning(
                "llm_primary_failed",
                provider=self.primary,
                error_type=type(exc).__name__,
                error=str(exc),
            )

        # Try fallback provider
        logger.info(
            "llm_fallback_attempting",
            fallback_provider=self.fallback,
        )
        try:
            result = await asyncio.wait_for(
                fallback_method(messages, system_prompt),
                timeout=self._TIMEOUT_SECONDS,
            )
            logger.info(
                "llm_generate_success",
                provider=self.fallback,
                fallback_used=True,
            )
            return result
        except (
            RateLimitError,
            APIStatusError,
            APIConnectionError,
            ResourceExhausted,
            GoogleAPIError,
            asyncio.TimeoutError,
            ValueError,
        ) as exc:
            logger.error(
                "llm_both_providers_failed",
                primary=self.primary,
                fallback=self.fallback,
                error_type=type(exc).__name__,
                error=str(exc),
            )

        # Both providers failed — return graceful error
        return self._GRACEFUL_ERROR_RESPONSE
