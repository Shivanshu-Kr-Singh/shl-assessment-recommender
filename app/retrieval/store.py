"""Hybrid FAISS + BM25 retrieval store for SHL assessments.

This module provides the AssessmentStore class which builds and manages
both a dense FAISS index (using sentence-transformers embeddings) and a
sparse BM25 index for hybrid keyword + semantic retrieval over the
SHL assessment catalog.

Uses the lightweight 'all-MiniLM-L6-v2' model via sentence-transformers
with ONNX backend to minimize memory usage on free-tier deployments.
"""

from __future__ import annotations

import os
import numpy as np
import faiss
from rank_bm25 import BM25Okapi

from app.logging_config import get_logger
from app.models import Assessment

logger = get_logger(__name__)

# Embedding model used for dense retrieval
_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
_EMBEDDING_DIM = 384


def _build_text(assessment: Assessment) -> str:
    """Build the indexable text representation for an assessment.

    Concatenates name, test_type, description, job_levels, and languages
    to form a comprehensive string for both embedding and BM25 tokenization.
    This ensures queries about specific roles, levels, languages, and
    assessment types all contribute to retrieval relevance.
    """
    parts = [assessment.name, assessment.test_type, assessment.description]
    if assessment.job_levels:
        parts.append(" ".join(assessment.job_levels))
    if assessment.languages:
        # Include first few languages for language-aware retrieval
        parts.append(" ".join(assessment.languages[:5]))
    if assessment.duration:
        parts.append(assessment.duration)
    return " ".join(parts)


def _tokenize(text: str) -> list[str]:
    """Simple whitespace + lowercase tokenization for BM25."""
    return text.lower().split()


class AssessmentStore:
    """Hybrid FAISS + BM25 retrieval over SHL catalog assessments.

    Builds a dense FAISS IndexFlatIP index using sentence-transformer
    embeddings and a sparse BM25Okapi index over tokenized assessment
    text. Provides hybrid search using Reciprocal Rank Fusion (RRF) to
    merge results from both retrievers, and case-insensitive exact name lookup.

    Usage:
        from app.catalog.loader import load_catalog
        from app.retrieval.store import AssessmentStore

        assessments = load_catalog()
        store = AssessmentStore(assessments)
        store.build_index()
        results = store.search("verbal reasoning test", k=5)
    """

    def __init__(self, assessments: list[Assessment]) -> None:
        """Initialize the store with a list of assessments.

        Args:
            assessments: List of Assessment objects to index.
        """
        self._assessments = assessments
        self._name_lookup: dict[str, Assessment] = {}

        # Dense retrieval components
        self._embedding_model = None
        self._faiss_index: faiss.IndexFlatIP | None = None

        # Sparse retrieval components
        self._bm25: BM25Okapi | None = None
        self._corpus_texts: list[str] = []

        self._ready = False

    def build_index(self) -> None:
        """Build both FAISS dense index and BM25 sparse index.

        Loads the sentence-transformer model, generates embeddings for all
        assessments, builds a FAISS inner-product index (cosine similarity
        after L2 normalization), and creates a BM25 index over tokenized text.

        This method should be called once at application startup after
        assessments are loaded from the catalog.
        """
        if not self._assessments:
            logger.warning("build_index_empty", msg="No assessments to index")
            self._ready = True
            return

        logger.info(
            "building_index_start",
            assessment_count=len(self._assessments),
            embedding_model=_EMBEDDING_MODEL_NAME,
        )

        # Build name lookup dict (case-insensitive: keys stored lowercase)
        self._name_lookup = {a.name.lower(): a for a in self._assessments}

        # Prepare corpus texts
        self._corpus_texts = [_build_text(a) for a in self._assessments]

        # --- FAISS Dense Index ---
        self._build_faiss_index()

        # --- BM25 Sparse Index ---
        self._build_bm25_index()

        self._ready = True
        logger.info(
            "building_index_complete",
            assessment_count=len(self._assessments),
            faiss_index_size=self._faiss_index.ntotal if self._faiss_index else 0,
        )

    def _build_faiss_index(self) -> None:
        """Build the FAISS dense vector index.

        Uses sentence-transformers (all-MiniLM-L6-v2) to embed each
        assessment's text, normalizes embeddings to unit length, and
        builds a FAISS IndexFlatIP for cosine similarity search.
        """
        logger.info("faiss_index_building", model=_EMBEDDING_MODEL_NAME)

        # Lazy import to control memory — only load when needed
        from sentence_transformers import SentenceTransformer

        self._embedding_model = SentenceTransformer(
            _EMBEDDING_MODEL_NAME,
            backend="onnx",
            model_kwargs={"provider": "CPUExecutionProvider"},
        )

        # Generate embeddings for all assessments
        embeddings = self._embedding_model.encode(
            self._corpus_texts,
            show_progress_bar=False,
            normalize_embeddings=True,  # L2 normalize for cosine similarity via IP
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build FAISS IndexFlatIP (inner product = cosine similarity on normalized vectors)
        self._faiss_index = faiss.IndexFlatIP(_EMBEDDING_DIM)
        self._faiss_index.add(embeddings)

        logger.info(
            "faiss_index_built",
            num_vectors=self._faiss_index.ntotal,
            dimension=_EMBEDDING_DIM,
        )

    def _build_bm25_index(self) -> None:
        """Build the BM25 sparse keyword index.

        Tokenizes each assessment's text using simple whitespace/lowercase
        tokenization and builds a BM25Okapi index for keyword retrieval.
        """
        logger.info("bm25_index_building", corpus_size=len(self._corpus_texts))

        tokenized_corpus = [_tokenize(text) for text in self._corpus_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)

        logger.info("bm25_index_built", corpus_size=len(self._corpus_texts))

    def _rrf_fusion(
        self,
        faiss_results: list[tuple[Assessment, float]],
        bm25_results: list[tuple[Assessment, float]],
        k: int,
    ) -> list[Assessment]:
        """Merge FAISS and BM25 results using Reciprocal Rank Fusion.

        Applies the RRF formula: score(d) = Σ(1 / (k_param + rank_i))
        across both ranked lists to produce a single fused ranking.

        Args:
            faiss_results: Ranked results from FAISS dense retrieval.
            bm25_results: Ranked results from BM25 sparse retrieval.
            k: Maximum number of results to return from the fused list.

        Returns:
            List of Assessment objects sorted by fused RRF score, up to k.
        """
        k_param = 60  # Standard RRF constant

        # Map assessment URL -> fused score (URL is unique identifier)
        scores: dict[str, float] = {}
        # Map URL -> Assessment object
        assessments_by_url: dict[str, Assessment] = {}

        # Score FAISS results
        for rank, (assessment, _) in enumerate(faiss_results, start=1):
            url = assessment.url
            scores[url] = scores.get(url, 0.0) + 1.0 / (k_param + rank)
            assessments_by_url[url] = assessment

        # Score BM25 results
        for rank, (assessment, _) in enumerate(bm25_results, start=1):
            url = assessment.url
            scores[url] = scores.get(url, 0.0) + 1.0 / (k_param + rank)
            assessments_by_url[url] = assessment

        # Sort by fused score descending
        sorted_urls = sorted(scores.keys(), key=lambda u: scores[u], reverse=True)

        # Return top-k assessments
        return [assessments_by_url[url] for url in sorted_urls[:k]]

    def search(self, query: str, k: int = 10) -> list[Assessment]:
        """Hybrid FAISS + BM25 search with Reciprocal Rank Fusion.

        Retrieves candidates from both dense (FAISS) and sparse (BM25)
        indexes, then merges them using RRF to produce a single ranked list.

        Args:
            query: Natural language search query.
            k: Maximum number of results to return. Defaults to 10.

        Returns:
            List of Assessment objects ranked by fused relevance, up to k results.
        """
        if not self._ready or not self._faiss_index or not self._embedding_model:
            logger.warning("search_not_ready", msg="Index not built yet")
            return []

        if not self._assessments:
            return []

        # Clamp k to available assessments
        k = min(k, len(self._assessments))

        # Fetch more candidates than k for better fusion coverage
        fetch_k = min(k * 4, len(self._assessments))

        # Get results from both retrievers
        faiss_results = self.search_faiss(query, k=fetch_k)
        bm25_results = self.search_bm25(query, k=fetch_k)

        # Fuse results using RRF
        return self._rrf_fusion(faiss_results, bm25_results, k)

    def search_bm25(self, query: str, k: int = 10) -> list[tuple[Assessment, float]]:
        """Search using BM25 sparse retrieval only.

        This is exposed for use by the hybrid fusion logic in later tasks.

        Args:
            query: Natural language search query.
            k: Maximum number of results to return.

        Returns:
            List of (Assessment, score) tuples ranked by BM25 score.
        """
        if not self._ready or not self._bm25:
            return []

        if not self._assessments:
            return []

        tokenized_query = _tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Get top-k indices sorted by score descending
        top_indices = np.argsort(scores)[::-1][:k]

        results: list[tuple[Assessment, float]] = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self._assessments[idx], float(scores[idx])))

        return results

    def search_faiss(self, query: str, k: int = 10) -> list[tuple[Assessment, float]]:
        """Search using FAISS dense retrieval only.

        This is exposed for use by the hybrid fusion logic in later tasks.

        Args:
            query: Natural language search query.
            k: Maximum number of results to return.

        Returns:
            List of (Assessment, score) tuples ranked by cosine similarity.
        """
        if not self._ready or not self._faiss_index or not self._embedding_model:
            return []

        if not self._assessments:
            return []

        k = min(k, len(self._assessments))

        query_embedding = self._embedding_model.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        query_embedding = np.array(query_embedding, dtype=np.float32)

        scores, indices = self._faiss_index.search(query_embedding, k)

        results: list[tuple[Assessment, float]] = []
        for i, idx in enumerate(indices[0]):
            if idx >= 0 and idx < len(self._assessments):
                results.append((self._assessments[idx], float(scores[0][i])))

        return results

    def get_by_name(self, name: str) -> Assessment | None:
        """Look up an assessment by name (case-insensitive).

        Args:
            name: The name of the assessment to find.

        Returns:
            The Assessment object if found, None otherwise.
        """
        return self._name_lookup.get(name.lower())

    def is_ready(self) -> bool:
        """Check whether the index has been built and is ready for queries.

        Returns:
            True if build_index() has completed successfully.
        """
        return self._ready

    @property
    def assessment_count(self) -> int:
        """Return the number of indexed assessments."""
        return len(self._assessments)
