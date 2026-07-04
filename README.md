# SHL Assessment Recommender

A Conversational AI Agent that recommends SHL assessments from the Individual Test Solutions catalog. The agent is exposed as a stateless FastAPI service, carries full conversation history in each request, gathers context through clarifying questions, and returns structured recommendations grounded exclusively in the scraped SHL product catalog.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                   FastAPI Service                         │
│                                                          │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────┐  │
│  │  /health │    │  /chat       │    │  Startup      │  │
│  │  endpoint│    │  endpoint    │    │  Lifecycle    │  │
│  └──────────┘    └──────┬───────┘    └───────┬───────┘  │
│                         │                     │          │
│                  ┌──────▼───────┐     ┌───────▼───────┐  │
│                  │  Agent Core  │     │ Catalog Loader│  │
│                  │  (Orchestr.) │     │ & Indexer     │  │
│                  └──────┬───────┘     └───────────────┘  │
│                         │                                │
│          ┌──────────────┼──────────────┐                 │
│          │              │              │                 │
│   ┌──────▼──────┐ ┌────▼─────┐ ┌──────▼──────┐         │
│   │  Scope      │ │  Vector  │ │  LLM        │         │
│   │  Classifier │ │  Store   │ │  Client     │         │
│   │             │ │(FAISS+   │ │(Groq/Gemini)│         │
│   └─────────────┘ │  BM25)   │ └─────────────┘         │
│                    └──────────┘                          │
└─────────────────────────────────────────────────────────┘
```

The system uses a **hybrid retrieval** approach combining FAISS (dense semantic search) with BM25 (sparse keyword matching), fused via Reciprocal Rank Fusion (RRF). This ensures both semantic similarity and exact keyword matches are captured when recommending assessments.

## Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Web Framework | FastAPI | Async HTTP API with auto-validation |
| Vector Store | FAISS (faiss-cpu) | Dense semantic similarity search |
| Keyword Search | rank-bm25 | Sparse keyword-based retrieval |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | Local embedding generation |
| Primary LLM | Groq (llama-3.1-8b-instant) | Fast inference, generous free tier |
| Fallback LLM | Google Gemini (gemini-1.5-flash) | Provider redundancy |
| Scraping | httpx + BeautifulSoup4 | Async HTTP + HTML parsing |
| Validation | Pydantic v2 | Request/response schema enforcement |
| Logging | structlog | Structured JSON logging |
| Deployment | Render (free tier) | Docker-based hosting |

## Project Structure

```
shl-assessment-recommender/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, endpoints, startup lifecycle
│   ├── models.py            # Pydantic request/response schemas
│   ├── agent.py             # Agent orchestration logic
│   ├── catalog/
│   │   ├── __init__.py
│   │   ├── scraper.py       # SHL catalog scraper (paginated)
│   │   ├── loader.py        # Load cached JSON, build indexes
│   │   └── data/
│   │       └── catalog.json # Pre-scraped catalog cache
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── client.py        # LLM client with fallback logic
│   │   └── prompts.py       # System prompts and prompt templates
│   └── retrieval/
│       ├── __init__.py
│       └── store.py         # Hybrid FAISS + BM25 retrieval
├── scripts/
│   ├── scrape_catalog.py    # Standalone scraping script
│   └── evaluate.py          # Evaluation: Recall@10, behavior probes
├── tests/
│   ├── __init__.py
│   ├── test_health.py
│   ├── test_chat.py
│   ├── test_agent.py
│   ├── test_schema.py
│   └── test_scope.py
├── Dockerfile
├── render.yaml
├── requirements.txt
├── .env.example
└── README.md
```

## Local Development Setup

### Prerequisites

- Python 3.11+
- pip

### 1. Clone the repository

```bash
git clone <repository-url>
cd shl-assessment-recommender
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate     # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your API keys:

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
```

### 5. Run the server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

The service will be available at `http://localhost:8000`.

### 6. (Optional) Rebuild the catalog

The catalog is committed as `app/catalog/data/catalog.json` — **377 assessments**
derived directly from the official SHL product-catalog PDF
(`shl_product_catalog.pdf`, a 176-page pretty-printed export of SHL's
`shl_product_catalog.json`). Each entry carries `name`, `url`, `test_type`,
`description`, `duration`, `remote_testing`, `adaptive`, `job_levels`, and
`languages`; job levels are folded into the retrieval text so seniority/role
queries match well.

To rebuild it from the PDF (requires `pdfplumber`):

```bash
python -m scripts.build_catalog_from_pdf --pdf /path/to/shl_product_catalog.pdf
```

The script strips per-page headers/footers and the interleaved "Pretty print"
button, rejoins values wrapped across page breaks, and maps the reconstructed
records to the app schema.

Alternatively, the live web scraper can refresh the catalog:

```bash
python scripts/scrape_catalog.py
```

## Docker

### Build the image

```bash
docker build -t shl-assessment-recommender .
```

The build downloads the sentence-transformers embedding model by default. To skip model preloading for faster dev builds:

```bash
docker build --build-arg PRELOAD_MODEL=false -t shl-assessment-recommender .
```

### Run the container

```bash
docker run -p 8000:8000 \
  -e GROQ_API_KEY=your_groq_key \
  -e GEMINI_API_KEY=your_gemini_key \
  shl-assessment-recommender
```

## API Documentation

### GET /health

Health check endpoint to verify the service is running and ready.

**Response (200 OK):**

```json
{
  "status": "ok"
}
```

**Response (503 Service Unavailable):** Returned when the vector store is still initializing.

```json
{
  "detail": "Service initializing"
}
```

---

### POST /chat

Main conversational endpoint. Accepts conversation history and returns an agent response with optional assessment recommendations.

**Request Body:**

```json
{
  "messages": [
    {"role": "user", "content": "I need an assessment for a senior software engineer"}
  ]
}
```

Multi-turn example:

```json
{
  "messages": [
    {"role": "user", "content": "I need an assessment"},
    {"role": "assistant", "content": "What role are you hiring for?"},
    {"role": "user", "content": "A mid-level data analyst who needs strong problem-solving skills"}
  ]
}
```

**Response (200 OK):**

```json
{
  "reply": "Based on your requirements for a mid-level data analyst, here are my recommendations...",
  "recommendations": [
    {
      "name": "Verbal Reasoning",
      "url": "https://www.shl.com/solutions/products/productcatalog/view/verbal-reasoning/",
      "test_type": "Ability & Aptitude"
    }
  ],
  "end_of_conversation": false
}
```

**Response Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `reply` | string | Natural language response from the agent |
| `recommendations` | array | 0-10 assessment objects (empty during clarification) |
| `end_of_conversation` | boolean | `true` when the conversation is complete |

**Recommendation Object:**

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | Assessment name from the SHL catalog |
| `url` | string | Direct URL to the assessment in the SHL catalog |
| `test_type` | string | Category of the assessment (e.g., "Ability & Aptitude") |

**Error Response (422 Unprocessable Entity):** Returned for malformed requests.

```json
{
  "detail": [
    {
      "loc": ["body", "messages"],
      "msg": "field required",
      "type": "value_error.missing"
    }
  ]
}
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GROQ_API_KEY` | Yes | — | API key for Groq LLM provider |
| `GEMINI_API_KEY` | Yes | — | API key for Google Gemini LLM provider |
| `PRIMARY_LLM` | No | `groq` | Primary LLM provider name |
| `FALLBACK_LLM` | No | `gemini` | Fallback LLM provider name |
| `PRIMARY_MODEL` | No | `llama-3.1-8b-instant` | Model name for primary provider |
| `FALLBACK_MODEL` | No | `gemini-1.5-flash` | Model name for fallback provider |
| `EMBEDDING_MODEL` | No | `all-MiniLM-L6-v2` | Sentence-transformers model for embeddings |
| `LOG_LEVEL` | No | `INFO` | Logging level (DEBUG, INFO, WARNING, ERROR) |

## Testing

Run the full test suite:

```bash
pytest
```

Run with verbose output:

```bash
pytest -v
```

Run specific test files:

```bash
pytest tests/test_health.py
pytest tests/test_chat.py
pytest tests/test_schema.py
pytest tests/test_agent.py
pytest tests/test_scope.py
```

### Evaluation Script

Run the evaluation script against a local or deployed instance:

```bash
python scripts/evaluate.py --url http://localhost:8000 --traces traces.json
```

This measures:
- **Recall@10**: Recommendation relevance against ground truth
- **Behavior probes**: Scope enforcement, clarification behavior, refinement handling
- **Schema compliance**: Every response validates against the expected schema

## Deployment (Render)

This project is configured for deployment on Render's free tier using Docker.

### Steps

1. Push the repository to GitHub/GitLab.
2. Create a new **Web Service** on [Render](https://render.com).
3. Connect your repository.
4. Render will auto-detect the `Dockerfile` (or use `render.yaml`).
5. Set environment variables in the Render dashboard:
   - `GROQ_API_KEY`
   - `GEMINI_API_KEY`
6. Deploy.

The service will be available at your Render URL (e.g., `https://shl-assessment-recommender.onrender.com`).

### Notes

- The free tier sleeps after 15 minutes of inactivity. First request after sleep triggers a cold start (~1-2 minutes).
- The embedding model is preloaded during Docker build to minimize cold start time.
- The FAISS + BM25 indexes are built at startup from the committed `catalog.json`.

## License

This project was created as part of the SHL Labs AI Intern take-home assignment.
