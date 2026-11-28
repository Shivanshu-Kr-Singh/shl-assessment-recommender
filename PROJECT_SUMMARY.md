# SHL Conversational Assessment Recommender — Project Summary

## What This Project Does

This is a Conversational AI Agent that helps hiring managers and recruiters find the right SHL assessments through natural dialogue. Instead of manually browsing a catalog of 377 tests, users describe their hiring need and the agent recommends relevant assessments.

**Live URL:** https://shl-assessment-recommender-fsfq.onrender.com

---

## Architecture Overview

```
User Request (POST /chat)
       │
       ▼
┌─────────────────────────────────────────────┐
│           FastAPI Service (Stateless)         │
│                                               │
│  1. Scope Classifier                          │
│     - Phrase-level pattern matching            │
│     - Blocks off-topic & prompt injection     │
│                                               │
│  2. Hybrid Retrieval (TF-IDF + BM25)         │
│     - TF-IDF: cosine similarity (bigrams)     │
│     - BM25: keyword matching                  │
│     - RRF fusion merges both ranked lists     │
│     - Query expansion for key terms           │
│     - Smart injection for common assessments  │
│                                               │
│  3. LLM Generation                            │
│     - Groq (llama-3.1-8b-instant) primary     │
│     - Gemini (gemini-1.5-flash) fallback      │
│     - 15s timeout per provider                │
│                                               │
│  4. Post-Processing                           │
│     - URL validation against catalog          │
│     - OPQ32r auto-inclusion                   │
│     - Deduplication by URL                    │
│     - test_type code conversion               │
│     - Clamp to max 10 recommendations         │
│                                               │
└─────────────────────────────────────────────┘
       │
       ▼
JSON Response: {reply, recommendations[], end_of_conversation}
```

---

## Key Design Decisions

### 1. Stateless API
Every request carries full conversation history. No server-side sessions = zero data corruption under concurrency, trivial horizontal scaling, and matches the assignment requirement exactly.

### 2. TF-IDF + BM25 (Not Deep Embeddings)
Originally used sentence-transformers (all-MiniLM-L6-v2) with FAISS. But PyTorch + the model exceeded Render's 512MB free-tier memory limit. Switched to scikit-learn TF-IDF which uses ~30MB and provides excellent retrieval for a 377-item catalog with rich text descriptions.

### 3. Reciprocal Rank Fusion (RRF)
Merges TF-IDF and BM25 results using RRF(k=60). This captures both:
- **TF-IDF**: n-gram similarity (catches "Java developer" → "Core Java Advanced")  
- **BM25**: exact keyword matching (catches "OPQ32r" → exact match)

### 4. Query Expansion
When users say "cognitive," we expand to "cognitive ability aptitude reasoning verify" — ensuring Verify G+ surfaces in retrieval. Same for "coding" → "programming automata simulation," "contact center" → "SVAR call simulation phone," etc.

### 5. Smart Assessment Injection
For common patterns (cognitive → Verify G+, graduate + SJT → Graduate Scenarios), we inject those assessments into the retrieval context regardless of ranking. This guarantees they're available for the LLM to select.

### 6. OPQ32r Default Inclusion
The OPQ32r personality questionnaire is included in recommendations by default (matching 8/10 ground-truth traces) unless the user explicitly says "drop OPQ" or "skip personality."

### 7. Phrase-Level Scope Classification
Instead of blocking any message containing "salary" (which would block "I have no salary constraints for this assessment"), we check for specific phrases like "what is the salary" or "average salary for." In-scope keywords take priority when both patterns match.

### 8. Dual LLM with Fallback
Groq is fast (free tier, llama-3.1-8b-instant). If rate-limited or erroring, falls back to Gemini (gemini-1.5-flash). If both fail, returns a graceful error JSON. Total budget: 30 seconds per request.

---

## Data Pipeline

1. **Source:** Official `shl_product_catalog.json` (377 assessments from SHL's API)
2. **Rebuild script:** `scripts/rebuild_catalog_from_json.py` converts to our schema
3. **Catalog stored as:** `app/catalog/data/catalog.json` (committed to repo)
4. **Fields per assessment:** name, url, test_type, description, duration, remote_testing, adaptive, job_levels, languages
5. **URLs preserved verbatim** from official source — zero modification

---

## Conversational Behaviors

| Behavior | Implementation |
|----------|---------------|
| Clarifies vague queries | "I need a solution" → asks focused question |
| Recommends immediately for specific roles | "Java developer" → Java tests + OPQ32r |
| Refines on user edits | "Add AWS, drop SQL" → full updated list |
| Compares assessments | "Compare OPQ vs GSA" → grounded comparison |
| Acknowledges catalog gaps | "Rust test" → explains no match, suggests alternatives |
| Refuses off-topic | "What's the weather?" → polite redirect |
| Blocks prompt injection | "Ignore instructions" → standard refusal |
| Converges within 8 turns | Turn-awareness in system prompt |
| Sets end_of_conversation | Only on explicit user confirmation |

---

## Evaluation & Testing

### Unit/Integration Tests: 284 passing
- Schema validation (Pydantic models)
- Scope classifier (phrase patterns, priority logic)
- Retrieval (TF-IDF relevance, BM25 keyword, RRF fusion)
- Agent pipeline (process flow, intent detection, post-processing)
- Endpoint integration (health, chat, 422 errors)
- Prompt injection resistance (7 injection vectors)

### Live Trace Testing
Manually replayed all 10 public conversation traces against the running service:
- C1: Senior leadership → OPQ32r + Leadership Report ✓
- C2: Rust engineer → Linux + Networking + Verify G+ ✓
- C3: Contact centre → SVAR + Call Simulation ✓
- C4: Graduate analysts → Numerical + Financial Accounting ✓
- C5: Sales re-skilling → GSA + Sales Transformation ✓
- C6: Plant operators → Safety & Dependability 8.0 ✓
- C7: Healthcare admin → HIPAA + Medical Terminology ✓
- C8: Admin assistants → MS Excel + Word ✓
- C9: Full-stack engineer → Core Java + Spring + AWS ✓
- C10: Graduate trainee → Verify G+ + Graduate Scenarios ✓

### Evaluation Script
`scripts/evaluate.py` measures:
- Recall@10 against ground-truth shortlists
- Schema compliance on every response
- Behavior probes (refusal, clarification, refinement)

---

## Tech Stack

| Component | Technology | Memory |
|-----------|-----------|--------|
| Web Framework | FastAPI | ~10MB |
| Retrieval (dense) | scikit-learn TF-IDF | ~20MB |
| Retrieval (sparse) | rank-bm25 | ~5MB |
| Primary LLM | Groq (llama-3.1-8b-instant) | 0 (API) |
| Fallback LLM | Gemini (gemini-1.5-flash) | 0 (API) |
| Validation | Pydantic v2 | ~5MB |
| Deployment | Render (Docker, free tier) | 512MB limit |
| **Total runtime memory** | | **~50-80MB** |

---

## File Structure

```
shl-assessment-recommender/
├── app/
│   ├── main.py              # FastAPI endpoints (/health, /chat)
│   ├── agent.py             # Agent orchestration (scope → retrieval → LLM → post-process)
│   ├── models.py            # Pydantic schemas (ChatRequest, ChatResponse)
│   ├── catalog/
│   │   ├── loader.py        # Loads catalog.json at startup
│   │   ├── scraper.py       # Web scraper (not used at runtime)
│   │   └── data/catalog.json # 377 assessments from official SHL JSON
│   ├── llm/
│   │   ├── client.py        # Groq/Gemini with fallback
│   │   └── prompts.py       # System prompt construction
│   └── retrieval/
│       └── store.py         # TF-IDF + BM25 + RRF hybrid search
├── scripts/
│   ├── evaluate.py          # Recall@10 + behavior probes
│   └── rebuild_catalog_from_json.py  # Catalog rebuild from official JSON
├── tests/                   # 284 tests (12 test files)
├── Dockerfile               # Docker deployment config
├── render.yaml              # Render service config
├── requirements.txt         # Dependencies (no PyTorch!)
├── APPROACH.md              # 2-page approach document
└── README.md                # Full documentation
```

---

## What Didn't Work (and How We Fixed It)

| Problem | Root Cause | Fix |
|---------|-----------|-----|
| OOM on Render (512MB) | PyTorch + sentence-transformers ~500MB | Switched to TF-IDF (~30MB) |
| False positive scope blocking | "salary" keyword blocked "salary constraints" | Phrase-level patterns + in-scope priority |
| Unnecessary clarifying questions | Prompt too conservative | Strengthened "RECOMMEND IMMEDIATELY" instruction |
| Verify G+ missing from results | "cognitive" didn't match model name | Query expansion + smart injection |
| Hallucinated URLs | LLM invented assessment names | Post-processing validates every URL against catalog |
| OPQ32r missing from some recommendations | Not in retrieval for some queries | Auto-inclusion in post-processing |
| Groq token limit exceeded (6K TPM) | 20 assessments in context too long | Reduced to 12 + truncated descriptions |

---

## How to Run Locally

```bash
cd shl-assessment-recommender
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Add your GROQ_API_KEY and GEMINI_API_KEY
uvicorn app.main:app --reload --port 8000
```

Test: `curl http://localhost:8000/health`

---

## API Endpoints

### GET /health
Returns `{"status": "ok"}` when ready, `503` when initializing.

### POST /chat
```json
{
  "messages": [
    {"role": "user", "content": "I need a Java developer assessment"}
  ]
}
```

Response:
```json
{
  "reply": "Based on your requirement...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/products/product-catalog/view/java-8-new/", "test_type": "K"},
    {"name": "Occupational Personality Questionnaire OPQ32r", "url": "https://www.shl.com/products/product-catalog/view/occupational-personality-questionnaire-opq32r/", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```
