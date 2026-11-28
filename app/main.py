"""FastAPI application with startup lifecycle, health check, and chat endpoint.

This module defines the FastAPI app instance, CORS middleware configuration,
the startup/shutdown lifecycle, and the two API endpoints:
- GET /health: readiness check
- POST /chat: conversation processing
- GET /: static demo chat page
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.agent import Agent
from app.catalog.loader import load_catalog
from app.llm.client import LLMClient
from app.logging_config import get_logger
from app.models import ChatRequest, ChatResponse, Recommendation
from app.retrieval.store import AssessmentStore

logger = get_logger(__name__)

# Global references for the agent and store
store: AssessmentStore | None = None
agent: Agent | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load catalog, build index, init LLM client, create agent."""
    global store, agent

    logger.info("startup_begin")

    # Load catalog
    assessments = load_catalog()
    logger.info("catalog_loaded", count=len(assessments))

    # Build retrieval store
    store = AssessmentStore(assessments)
    store.build_index()
    logger.info("index_built")

    # Init LLM client
    llm_client = LLMClient()

    # Create agent
    agent = Agent(store=store, llm_client=llm_client)
    logger.info("startup_complete")

    yield

    # Shutdown
    logger.info("shutdown")


app = FastAPI(title="SHL Assessment Recommender", lifespan=lifespan)

# CORS middleware — allow all origins for evaluation access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


_INDEX_FILE = Path(__file__).parent / "static" / "index.html"


@app.get("/", include_in_schema=False)
async def index():
    """Serve the demo chat page."""
    return FileResponse(_INDEX_FILE)


@app.get("/health")
async def health():
    """Health check endpoint — returns 200 when ready, 503 when initializing."""
    if store is None or not store.is_ready():
        raise HTTPException(status_code=503, detail="Service initializing")
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a conversation and return assessment recommendations."""
    if agent is None:
        raise HTTPException(status_code=503, detail="Service initializing")

    messages = [{"role": msg.role, "content": msg.content} for msg in request.messages]
    result = await agent.process(messages)

    recommendations = [
        Recommendation(**rec)
        for rec in result.get("recommendations", [])
        if isinstance(rec, dict)
    ]

    return ChatResponse(
        reply=result.get("reply", ""),
        recommendations=recommendations,
        end_of_conversation=result.get("end_of_conversation", False),
    )
