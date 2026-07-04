# Approach Document — SHL Conversational Assessment Recommender

## 1. Design Choices

**Architecture:** Stateless FastAPI service with a RAG (Retrieval-Augmented Generation) pipeline. Each `/chat` request flows through: Scope Check → Hybrid Retrieval → LLM Generation → Post-Processing → Response.

**Why stateless:** The evaluator sends full conversation history per request. No server-side session state means zero data corruption risk under concurrency and trivial horizontal scaling.

**Agent Pipeline:**
1. **Scope Classifier** — phrase-level pattern matching (not single keywords) rejects off-topic and prompt injection without LLM cost. In-scope takes priority when both patterns match, preventing false positives like "salary constraints for this assessment role."
2. **Retrieval** — hybrid FAISS (dense semantic) + BM25 (sparse keyword), merged via Reciprocal Rank Fusion. Query expansion maps domain terms ("cognitive" → "ability aptitude reasoning verify") to improve recall.
3. **Smart Injection** — when queries signal specific needs (cognitive → Verify G+, graduate+SJT → Graduate Scenarios), those assessments are injected into retrieval context regardless of ranking.
4. **LLM Generation** — Groq (llama-3.1-8b-instant) primary, Gemini (gemini-1.5-flash) fallback. 15s timeout per provider, graceful degradation.
5. **Post-Processing** — validates every URL against the catalog, converts test_type to single-letter codes, deduplicates by URL, auto-includes OPQ32r (unless user excluded), clamps to 10 items.

## 2. Retrieval Setup

**Catalog Source:** Official `shl_product_catalog.json` (377 assessments). URLs are preserved verbatim — no modification from the source `link` field.

**Indexing Text:** `name + test_type + description + job_levels + languages[:5] + duration`. This ensures queries about roles, levels, languages, and assessment categories all contribute to retrieval relevance.

**Hybrid Search:** FAISS with all-MiniLM-L6-v2 embeddings (384-dim, cosine similarity) captures semantic meaning. BM25 catches exact term matches that embeddings miss (e.g., "OPQ32r", "SVAR"). RRF fusion (k=60) merges both ranked lists parameter-free.

**Retrieval k=12** balances context richness vs. token budget (Groq's 6K TPM limit for free tier).

## 3. Prompt Design

The system prompt is structured in sections: Role → Scope Rules → Security → Recommendation Rules → Turn Awareness → Catalog Context → Response Format.

**Key prompt decisions:**
- Explicit "RECOMMEND IMMEDIATELY" instruction when user provides role/skill/level/assessment-type
- Allows 1-2 strategic clarifying questions only for truly vague queries
- Forces full shortlist re-emission on every refinement turn
- Explicit mapping hints: cognitive → Verify G+, graduate SJT → Graduate Scenarios
- OPQ32r default inclusion instruction with explicit exclusion detection

**Turn Awareness:** Graduated pressure — turns 1-2 allow questions, turns 3-4 should have recommendations, turns 5+ must recommend.

## 4. Evaluation Approach

**Unit Tests (284 passing):** Schema validation, scope classification, retrieval correctness, RRF fusion, agent pipeline, endpoint integration, prompt injection resistance.

**Live Trace Testing:** Manually replayed all 10 public conversation traces against the running service. Verified:
- Recall@10: Key ground-truth assessments appear in recommendations for each scenario
- Schema compliance: Every response has correct fields and types
- Behavior probes: Vague → clarification, specific → immediate recs, off-topic → refusal, refinement → honored

**What didn't work initially:**
- Single-keyword scope classifier flagged "salary constraints" as off-topic (fixed with phrase-level matching)
- Prompt was too aggressive ("recommend on turn 2 always") — caused poor Recall because context was insufficient (fixed by allowing strategic clarification)
- Verify G+ and Graduate Scenarios didn't surface in retrieval for common queries (fixed with query expansion + smart injection)
- 20 retrieved assessments exceeded Groq's 6K token limit (fixed by reducing to 12 + truncating descriptions)

**AI Tools Used:** Kiro (AI-powered IDE) for code generation, testing, and iterative prompt engineering. All design decisions and architecture choices are my own — the tool accelerated implementation but didn't drive the solution design.

## 5. Stack Justification

| Component | Choice | Why |
|-----------|--------|-----|
| FastAPI | Assignment requirement + async + auto-validation |
| FAISS + BM25 | Hybrid captures both semantic and keyword matches |
| all-MiniLM-L6-v2 | Free, local, fast, no API key needed |
| Groq (llama-3.1-8b-instant) | Fast inference, free tier, good instruction following |
| Gemini (gemini-1.5-flash) | Different provider for redundancy |
| Render (free tier) | Docker support, auto-sleep, simple deployment |
