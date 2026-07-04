"""Pydantic models for request/response schemas and internal data."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


# --- Internal data models ---


class Assessment(BaseModel):
    """A single assessment from the SHL catalog."""

    name: str
    url: str
    test_type: str
    description: str = ""
    duration: str | None = None
    remote_testing: str | None = None
    adaptive: str | None = None
    job_levels: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)


# --- API request/response models ---


class Message(BaseModel):
    """A single message in conversation history."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    """POST /chat request body."""

    messages: list[Message] = Field(..., min_length=1)


class Recommendation(BaseModel):
    """A single assessment recommendation in the response."""

    name: str
    url: str
    test_type: str

    @field_validator("url")
    @classmethod
    def url_must_be_valid(cls, v: str) -> str:
        """Validate that url has a valid URL format (starts with http:// or https://)."""
        if not v.startswith(("http://", "https://")):
            raise ValueError("URL must start with http:// or https://")
        return v


class ChatResponse(BaseModel):
    """POST /chat response body — non-negotiable schema."""

    reply: str = Field(..., min_length=1)
    recommendations: list[Recommendation] = Field(default_factory=list, max_length=10)
    end_of_conversation: bool = False
