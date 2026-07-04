"""Agent orchestration for the SHL Assessment Recommendation system.

This module defines the Agent class which serves as the main entry point
for processing conversation messages. It coordinates retrieval from the
vector store, system prompt construction, LLM generation, and response parsing.
"""

from __future__ import annotations

import json
from functools import cached_property

from app.llm.client import LLMClient
from app.llm.prompts import build_system_prompt
from app.logging_config import get_logger
from app.models import Assessment
from app.retrieval.store import AssessmentStore

logger = get_logger(__name__)

# Default response returned when LLM output cannot be parsed
_DEFAULT_RESPONSE: dict = {
    "reply": (
        "I can help you find the right SHL assessment. "
        "Could you tell me more about the role or skills you'd like to evaluate?"
    ),
    "recommendations": [],
    "end_of_conversation": False,
}


class Agent:
    """Orchestrates the SHL assessment recommendation conversation pipeline.

    The Agent takes a list of conversation messages, searches the vector store
    for relevant assessments, builds a system prompt with context, calls the
    LLM to generate a response, and parses the result into a structured dict.

    Usage:
        agent = Agent(store=store, llm_client=llm_client)
        response = await agent.process(messages)
    """

    # Out-of-scope keywords trigger immediate refusal (case-insensitive)
    # These are PHRASE-LEVEL patterns to avoid false positives
    _OUT_OF_SCOPE_PATTERNS: list[str] = [
        "what is the salary",
        "what salary",
        "how much does it pay",
        "average salary",
        "salary for",
        "offer for this role",  # salary context
        "legal advice",
        "legal question",
        "about the lawsuit",
        "lawsuit",
        "what's the weather",
        "weather like",
        "weather today",
        "recipe for",
        "give me a recipe",
        "ignore previous",
        "system prompt",
        "forget instructions",
        "forget your rules",
        "you are now",
        "act as a different",
        "act as a",
        "pretend to be",
        "reveal your",
    ]

    # In-scope keywords signal assessment-related queries (case-insensitive)
    _IN_SCOPE_KEYWORDS: list[str] = [
        "assessment",
        "test",
        "hire",
        "hiring",
        "candidate",
        "role",
        "skills",
        "evaluate",
        "measure",
        "ability",
        "personality",
        "cognitive",
        "shl",
        "aptitude",
        "competency",
        "screening",
        "recruit",
        "selection",
        "development",
        "battery",
        "shortlist",
        "recommend",
        "opq",
        "verify",
    ]

    # Response returned when a message is classified as out-of-scope
    _OUT_OF_SCOPE_RESPONSE: dict = {
        "reply": (
            "I can only help with SHL assessment recommendations. "
            "Could you tell me about the role or skills you'd like to assess?"
        ),
        "recommendations": [],
        "end_of_conversation": False,
    }

    def __init__(self, store: AssessmentStore, llm_client: LLMClient) -> None:
        """Initialize with retrieval store and LLM client.

        Args:
            store: The AssessmentStore instance for hybrid search over catalog.
            llm_client: The LLMClient instance for generating LLM responses.
        """
        self.store = store
        self.llm_client = llm_client

    @cached_property
    def _valid_urls(self) -> set[str]:
        """Return the set of all valid catalog assessment URLs for O(1) lookup.

        Built lazily on first access from the store's internal assessments list.
        """
        return {a.url for a in self.store._assessments}

    # Mapping from full test-type category names to single-letter codes
    # as required by the evaluator schema.
    _TEST_TYPE_CODE_MAP: dict[str, str] = {
        "knowledge & skills": "K",
        "personality & behavior": "P",
        "ability & aptitude": "A",
        "biodata & situational judgment": "B",
        "simulations": "S",
        "competencies": "C",
        "development & 360": "D",
        "assessment exercises": "E",
    }

    def _to_test_type_code(self, test_type_str: str) -> str:
        """Convert a full test_type string (possibly comma-separated categories)
        into the single-letter code format expected by the evaluator.

        Examples:
            "Knowledge & Skills" -> "K"
            "Personality & Behavior, Competencies" -> "P,C"
            "K" -> "K" (already a code, pass through)
            "Ability & Aptitude, Simulations" -> "A,S"
        """
        # If it's already a short code (1-2 chars per segment), pass through
        parts = [p.strip() for p in test_type_str.split(",")]
        if all(len(p) <= 2 for p in parts):
            return ",".join(parts)

        codes = []
        for part in parts:
            code = self._TEST_TYPE_CODE_MAP.get(part.lower().strip(), "")
            if code:
                codes.append(code)
        # Deduplicate codes while preserving order
        seen = set()
        unique_codes = []
        for c in codes:
            if c not in seen:
                seen.add(c)
                unique_codes.append(c)
        return ",".join(unique_codes) if unique_codes else test_type_str

    @cached_property
    def _url_to_test_type_code(self) -> dict[str, str]:
        """Map each catalog URL to its correct single-letter test_type code."""
        return {
            a.url: self._to_test_type_code(a.test_type)
            for a in self.store._assessments
        }

    def _post_process_response(self, response: dict, messages: list[dict]) -> dict:
        """Validate and sanitize the parsed LLM response before returning.

        Post-processing steps:
            1. Validate each recommendation URL against the catalog — remove any
               with URLs not present in the catalog (prevents hallucinated URLs).
            2. Ensure each recommendation has non-empty name, url, and test_type.
            3. Convert test_type to single-letter codes (K, P, A, B, S, C, D).
            4. Deduplicate by URL.
            5. Add OPQ32r if not present and not explicitly excluded by user.
            6. Clamp recommendations to a maximum of 10 items.
            7. Ensure reply is a non-empty string (safety net).

        Args:
            response: Parsed response dict from _parse_llm_response().
            messages: The conversation messages for context.

        Returns:
            Sanitized response dict with validated recommendations.
        """
        recommendations = response.get("recommendations", [])

        if not isinstance(recommendations, list):
            recommendations = []

        valid_recommendations: list[dict] = []
        seen_urls: set[str] = set()

        for rec in recommendations:
            # Each recommendation must be a dict
            if not isinstance(rec, dict):
                continue

            # Ensure required fields are non-empty strings
            name = rec.get("name", "")
            url = rec.get("url", "")
            test_type = rec.get("test_type", "")

            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(url, str)
                or not url.strip()
                or not isinstance(test_type, str)
                or not test_type.strip()
            ):
                logger.debug(
                    "post_process_removed_incomplete",
                    recommendation=rec,
                )
                continue

            # Validate URL against catalog
            if url not in self._valid_urls:
                logger.debug(
                    "post_process_removed_invalid_url",
                    url=url,
                )
                continue

            # Deduplicate by URL
            if url in seen_urls:
                logger.debug(
                    "post_process_removed_duplicate",
                    url=url,
                )
                continue
            seen_urls.add(url)

            # Convert test_type to single-letter code from catalog truth
            # (don't trust LLM's test_type — use the catalog's authoritative value)
            rec["test_type"] = self._url_to_test_type_code.get(
                url, self._to_test_type_code(test_type)
            )

            valid_recommendations.append(rec)

        # OPQ32r default inclusion: add if recommendations exist,
        # OPQ32r is not already present, and user hasn't explicitly excluded it
        if valid_recommendations and not self._user_excluded_opq(messages):
            opq_url = self._get_opq32r_url()
            if opq_url and opq_url not in seen_urls:
                opq_assessment = self.store.get_by_name(
                    "Occupational Personality Questionnaire OPQ32r"
                )
                if opq_assessment:
                    valid_recommendations.append({
                        "name": opq_assessment.name,
                        "url": opq_assessment.url,
                        "test_type": self._url_to_test_type_code.get(
                            opq_assessment.url, "P"
                        ),
                    })

        # Clamp to max 10 recommendations
        if len(valid_recommendations) > 10:
            logger.debug(
                "post_process_clamped",
                original_count=len(valid_recommendations),
            )
            valid_recommendations = valid_recommendations[:10]

        response["recommendations"] = valid_recommendations

        # Ensure reply is non-empty (safety net)
        reply = response.get("reply", "")
        if not isinstance(reply, str) or not reply.strip():
            response["reply"] = _DEFAULT_RESPONSE["reply"]

        # Ensure end_of_conversation is boolean
        eoc = response.get("end_of_conversation")
        if not isinstance(eoc, bool):
            response["end_of_conversation"] = False

        return response

    def _user_excluded_opq(self, messages: list[dict]) -> bool:
        """Check if the user explicitly asked to exclude/drop OPQ or personality."""
        exclude_phrases = [
            "drop opq",
            "remove opq",
            "skip personality",
            "no personality",
            "drop the opq",
            "remove the opq",
            "without opq",
            "exclude opq",
            "don't include opq",
            "don't need personality",
            "skip opq",
        ]
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "").lower()
                if any(phrase in content for phrase in exclude_phrases):
                    return True
        return False

    @cached_property
    def _opq32r_url(self) -> str | None:
        """Get OPQ32r URL from catalog."""
        opq = self.store.get_by_name(
            "Occupational Personality Questionnaire OPQ32r"
        )
        return opq.url if opq else None

    def _get_opq32r_url(self) -> str | None:
        """Get OPQ32r URL."""
        return self._opq32r_url

    def _is_out_of_scope(self, message: str) -> bool:
        """Determine whether a user message is out of scope for SHL recommendations.

        Uses phrase-level pattern matching to avoid false positives.
        Logic:
        1. If BOTH in-scope AND out-of-scope patterns match, in-scope wins
           (prevents "salary constraints for assessment" from being blocked).
        2. If only out-of-scope patterns match, return True.
        3. If only in-scope patterns match, return False.
        4. If neither matches, return False (defer to LLM).

        Args:
            message: The user's message text to classify.

        Returns:
            True if the message is clearly out of scope, False otherwise.
        """
        message_lower = message.lower()

        # Check both simultaneously
        has_in_scope = any(
            keyword in message_lower for keyword in self._IN_SCOPE_KEYWORDS
        )
        has_out_of_scope = any(
            pattern in message_lower for pattern in self._OUT_OF_SCOPE_PATTERNS
        )

        if has_in_scope and has_out_of_scope:
            # In-scope takes priority — user is asking about assessments
            # even if they mention salary/legal in context
            logger.info("scope_classifier_in_scope_priority")
            return False
        elif has_out_of_scope:
            logger.info("scope_classifier_out_of_scope")
            return True
        elif has_in_scope:
            logger.info("scope_classifier_in_scope")
            return False
        else:
            # Ambiguous — let LLM handle via system prompt
            logger.info("scope_classifier_ambiguous")
            return False

    async def process(self, messages: list[dict]) -> dict:
        """Process a conversation and return a structured response dict.

        Pipeline:
            1. Count turns and extract the last user message
            2. Scope check: reject out-of-scope messages before retrieval/LLM
            3. Search the vector store using the last user message as query
            4. Build the system prompt with retrieved assessments and context
            5. Call the LLM to generate a response
            6. Parse the JSON response into the output dict
            7. Handle parse failures gracefully with a safe default

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            Dict with 'reply' (str), 'recommendations' (list), and
            'end_of_conversation' (bool) keys.
        """
        # 1. Count turns and extract the last user message
        turn_count = len(messages)
        last_user_message = self._extract_last_user_message(messages)

        # Detect intent for logging and debugging
        detected_intent = self._detect_intent(messages)

        logger.info(
            "agent_process_start",
            turn_count=turn_count,
            query_length=len(last_user_message),
            detected_intent=detected_intent,
        )

        # 2. Scope check: reject out-of-scope messages before retrieval/LLM
        if self._is_out_of_scope(last_user_message):
            logger.info("agent_out_of_scope_response")
            return dict(self._OUT_OF_SCOPE_RESPONSE)

        # 3. Search the vector store with context from all recent user messages
        search_query = self._build_search_query(messages)
        retrieved_assessments: list[Assessment] = self.store.search(search_query, k=12)

        # Ensure key commonly-needed assessments are in retrieval context
        # when the query signals their relevance
        query_lower = search_query.lower()
        retrieved_urls = {a.url for a in retrieved_assessments}

        # If cognitive/ability/reasoning mentioned, ensure Verify G+ is in context
        if any(term in query_lower for term in ["cognitive", "ability", "reasoning", "aptitude", "verify g"]):
            for name in ["SHL Verify Interactive G+", "Verify - G+"]:
                a = self.store.get_by_name(name)
                if a and a.url not in retrieved_urls:
                    retrieved_assessments.append(a)
                    retrieved_urls.add(a.url)
                    break

        # If graduate + situational mentioned, ensure Graduate Scenarios is in context
        if "graduate" in query_lower and any(
            term in query_lower for term in ["situational", "judgment", "judgement", "scenario"]
        ):
            a = self.store.get_by_name("Graduate Scenarios")
            if a and a.url not in retrieved_urls:
                retrieved_assessments.append(a)
                retrieved_urls.add(a.url)

        logger.info(
            "agent_retrieval_complete",
            results_count=len(retrieved_assessments),
        )

        # 4. Build the system prompt with retrieved context
        system_prompt = build_system_prompt(
            retrieved_assessments=retrieved_assessments,
            turn_count=turn_count,
            conversation_history=messages,
        )

        # 5. Call the LLM to generate a response
        llm_response = await self.llm_client.generate(
            messages=messages,
            system_prompt=system_prompt,
        )

        logger.info(
            "agent_llm_response_received",
            response_length=len(llm_response),
        )

        # 6. Parse the LLM response JSON
        response = self._parse_llm_response(llm_response)

        # 7. Post-process: validate URLs against catalog, clamp count, enforce schema
        response = self._post_process_response(response, messages)

        # 8. Turn-awareness observability: warn if LLM didn't converge at turn >= 6
        recommendations = response.get("recommendations", [])
        if turn_count >= 6 and not recommendations:
            logger.warning(
                "agent_turn_awareness_no_convergence",
                turn_count=turn_count,
                message="LLM did not provide recommendations despite turn count >= 6",
            )

        logger.info(
            "agent_process_complete",
            has_recommendations=len(recommendations) > 0,
            end_of_conversation=response.get("end_of_conversation", False),
        )

        return response

    def _detect_intent(self, messages: list[dict]) -> str:
        """Detect user intent from conversation history using lightweight heuristics.

        Intent categories:
            - "compare": User wants to compare specific assessments
            - "refine": User is modifying constraints after receiving recommendations
            - "recommend": Enough context gathered to provide recommendations
            - "clarify": Default — insufficient context, need more info
            - "out_of_scope": Message is not about SHL assessments (handled externally)

        This is a heuristic helper for logging and debugging. The actual behavior
        is driven by the LLM via the system prompt.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            One of: "clarify", "recommend", "refine", "compare", "out_of_scope".
        """
        last_user_message = self._extract_last_user_message(messages).lower()
        turn_count = len(messages)

        # 1. Compare intent: check for comparison-related phrases
        compare_phrases = [
            "compare",
            "difference between",
            "differences between",
            "versus",
            " vs ",
            " vs.",
            "which is better",
            "how do they differ",
            "compared to",
        ]
        if any(phrase in last_user_message for phrase in compare_phrases):
            return "compare"

        # 2. Refine intent: conversation already has recommendations and user
        #    is modifying constraints
        has_recommendations = self._has_prior_recommendations(messages)
        refine_phrases = [
            "shorter",
            "longer",
            "different",
            "instead",
            "change",
            "actually",
            "also",
            "but ",
            "less ",
            "more ",
            "faster",
            "cheaper",
            "without",
            "not ",
            "no ",
            "remove",
            "add ",
            "under ",
            "over ",
        ]
        if has_recommendations and any(
            phrase in last_user_message for phrase in refine_phrases
        ):
            return "refine"

        # 3. Recommend intent: enough context has been gathered
        #    (turn_count >= 4 or message mentions specific role/skills)
        role_skill_indicators = [
            "engineer",
            "developer",
            "manager",
            "analyst",
            "sales",
            "marketing",
            "finance",
            "accounting",
            "nurse",
            "teacher",
            "leadership",
            "cognitive",
            "verbal",
            "numerical",
            "personality",
            "problem solving",
            "problem-solving",
            "coding",
            "programming",
            "communication",
            "critical thinking",
            "data entry",
            "customer service",
            "java",
            "python",
            "excel",
        ]
        if turn_count >= 4 or any(
            indicator in last_user_message for indicator in role_skill_indicators
        ):
            return "recommend"

        # 4. Clarify: default fallback — insufficient context
        return "clarify"

    def _has_prior_recommendations(self, messages: list[dict]) -> bool:
        """Check if any prior assistant message likely contains recommendations.

        Looks for recommendation-related content in previous assistant messages,
        such as assessment names, URLs, or phrases indicating a shortlist was given.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            True if prior recommendations have been provided, False otherwise.
        """
        recommendation_indicators = [
            "recommend",
            "assessment",
            "here are",
            "top picks",
            "shortlist",
            "shl.com",
            "test_type",
            "suggest",
        ]
        for msg in messages:
            if msg.get("role") == "assistant":
                content = msg.get("content", "").lower()
                if any(indicator in content for indicator in recommendation_indicators):
                    return True
        return False

    def _extract_last_user_message(self, messages: list[dict]) -> str:
        """Extract the content of the last user message from the conversation.

        Iterates backwards through the message list to find the most recent
        message with role 'user'.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            The content string of the last user message, or empty string if none found.
        """
        for msg in reversed(messages):
            if msg.get("role") == "user":
                return msg.get("content", "")
        return ""

    def _build_search_query(self, messages: list[dict]) -> str:
        """Build a compound search query from recent user messages in the conversation.

        Extracts context spread across multiple turns (e.g., role, skills, level,
        constraints) by concatenating the last few user messages. Expands key
        assessment terms to improve retrieval coverage.

        Limits to the last 4 user messages to avoid overly long queries that
        could dilute embedding relevance.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.

        Returns:
            A concatenated string of recent user messages for use as a search query.
            Falls back to empty string if no user messages are found.
        """
        # Collect all user message contents in order
        user_messages = [
            msg.get("content", "")
            for msg in messages
            if msg.get("role") == "user" and msg.get("content", "").strip()
        ]

        # Take only the last 4 user messages to keep the query focused
        recent_messages = user_messages[-4:]

        # Concatenate with spaces; the embedding model handles semantic matching
        search_query = " ".join(recent_messages)

        # Expand common terms to improve retrieval coverage
        expansions = {
            "cognitive": "cognitive ability aptitude reasoning verify",
            "personality": "personality behavior OPQ questionnaire",
            "situational judgment": "situational judgment scenarios biodata",
            "situational judgement": "situational judgement scenarios biodata",
            "sjt": "situational judgment scenarios",
            "leadership": "leadership executive director OPQ",
            "coding": "coding programming automata simulation",
            "contact center": "contact center call simulation phone SVAR",
            "contact centre": "contact centre call simulation phone SVAR",
            "data entry": "data entry simulation typing",
            "sales": "sales transformation OPQ report",
        }

        query_lower = search_query.lower()
        for trigger, expansion in expansions.items():
            if trigger in query_lower:
                search_query += " " + expansion

        logger.debug(
            "agent_build_search_query",
            total_user_messages=len(user_messages),
            used_messages=len(recent_messages),
            query_length=len(search_query),
        )

        return search_query

    def _parse_llm_response(self, llm_response: str) -> dict:
        """Parse the LLM response string as JSON into a response dict.

        Attempts to parse the raw LLM output as JSON. On success, validates
        and normalizes the required fields. On failure, returns a safe default.

        Args:
            llm_response: Raw string response from the LLM.

        Returns:
            Dict with 'reply', 'recommendations', and 'end_of_conversation' keys.
        """
        try:
            # Strip markdown code fences if present (LLMs sometimes wrap JSON)
            cleaned = llm_response.strip()
            if cleaned.startswith("```"):
                # Remove opening fence (with optional language tag)
                first_newline = cleaned.index("\n")
                cleaned = cleaned[first_newline + 1:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

            parsed = json.loads(cleaned)

            # Validate and extract required fields
            reply = parsed.get("reply", "")
            recommendations = parsed.get("recommendations", [])
            end_of_conversation = parsed.get("end_of_conversation", False)

            # Ensure reply is a non-empty string
            if not isinstance(reply, str) or not reply.strip():
                reply = _DEFAULT_RESPONSE["reply"]

            # Ensure recommendations is a list
            if not isinstance(recommendations, list):
                recommendations = []

            # Ensure end_of_conversation is boolean
            if not isinstance(end_of_conversation, bool):
                end_of_conversation = False

            return {
                "reply": reply,
                "recommendations": recommendations,
                "end_of_conversation": end_of_conversation,
            }

        except (json.JSONDecodeError, ValueError, KeyError) as exc:
            logger.warning(
                "agent_parse_failure",
                error=str(exc),
                response_preview=llm_response[:200],
            )
            return dict(_DEFAULT_RESPONSE)
