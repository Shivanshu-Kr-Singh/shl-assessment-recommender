"""Hybrid TF-IDF + BM25 retrieval store for SHL assessments.

This module provides the AssessmentStore class which builds and manages
both a TF-IDF dense index and a sparse BM25 index for hybrid keyword +
semantic retrieval over the SHL assessment catalog.

Uses scikit-learn TF-IDF (no PyTorch/ONNX) to fit within 512MB memory.
"""

from __future__ import annotations

import os
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.logging_config import get_logger
from app.models import Assessment

logger = get_logger(__name__)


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
    """Hybrid TF-IDF + BM25 retrieval over SHL catalog assessments.

    Uses scikit-learn TF-IDF for dense similarity search and BM25Okapi
    for sparse keyword matching. Results are merged via Reciprocal Rank
    Fusion (RRF). This approach uses ~30MB memory vs ~500MB+ for
    sentence-transformers, making it viable on free-tier hosting.

    Usage:
        from app.catalog.loader import load_catalog
        from app.retrieval.store import AssessmentStore

        assessments = load_catalog()
        store = AssessmentStore(assessments)
        store.build_index()
        results = store.search("verbal reasoning test", k=5)
    """

    def __init__(self, assessments: list[Assessment]) -> None:
        self._assessments = assessments
        self._name_lookup: dict[str, Assessment] = {}

        # Dense retrieval (TF-IDF)
        self._tfidf_vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None

        # Sparse retrieval (BM25)
        self._bm25: BM25Okapi | None = None
        self._corpus_texts: list[str] = []

        self._ready = False

    def build_index(self) -> None:
        """Build both TF-IDF and BM25 indexes."""
        if not self._assessments:
            logger.warning("build_index_empty", msg="No assessments to index")
            self._ready = True
            return

        logger.info(
            "building_index_start",
            assessment_count=len(self._assessments),
            embedding_model="tfidf",
        )

        self._name_lookup = {a.name.lower(): a for a in self._assessments}
        self._corpus_texts = [_build_text(a) for a in self._assessments]

        self._build_tfidf_index()
        self._build_bm25_index()

        self._ready = True
        logger.info(
            "building_index_complete",
            assessment_count=len(self._assessments),
        )

    def _build_tfidf_index(self) -> None:
        """Build TF-IDF matrix for dense-ish similarity search."""
        logger.info("tfidf_index_building")

        self._tfidf_vectorizer = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(self._corpus_texts)

        logger.info("tfidf_index_built", shape=str(self._tfidf_matrix.shape))

    def _build_bm25_index(self) -> None:
        """Build BM25 sparse keyword index."""
        logger.info("bm25_index_building", corpus_size=len(self._corpus_texts))

        tokenized_corpus = [_tokenize(text) for text in self._corpus_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)

        logger.info("bm25_index_built", corpus_size=len(self._corpus_texts))

    def _rrf_fusion(
        self,
        tfidf_results: list[tuple[Assessment, float]],
        bm25_results: list[tuple[Assessment, float]],
        k: int,
    ) -> list[Assessment]:
        """Merge results using Reciprocal Rank Fusion."""
        k_param = 60

        scores: dict[str, float] = {}
        assessments_by_url: dict[str, Assessment] = {}

        for rank, (assessment, _) in enumerate(tfidf_results, start=1):
            url = assessment.url
            scores[url] = scores.get(url, 0.0) + 1.0 / (k_param + rank)
            assessments_by_url[url] = assessment

        for rank, (assessment, _) in enumerate(bm25_results, start=1):
            url = assessment.url
            scores[url] = scores.get(url, 0.0) + 1.0 / (k_param + rank)
            assessments_by_url[url] = assessment

        sorted_urls = sorted(scores.keys(), key=lambda u: scores[u], reverse=True)
        return [assessments_by_url[url] for url in sorted_urls[:k]]

    def search(self, query: str, k: int = 10) -> list[Assessment]:
        """Hybrid TF-IDF + BM25 search with RRF fusion."""
        if not self._ready or self._tfidf_matrix is None:
            logger.warning("search_not_ready")
            return []

        if not self._assessments:
            return []

        k = min(k, len(self._assessments))
        fetch_k = min(k * 4, len(self._assessments))

        tfidf_results = self.search_tfidf(query, k=fetch_k)
        bm25_results = self.search_bm25(query, k=fetch_k)

        return self._rrf_fusion(tfidf_results, bm25_results, k)

    def search_tfidf(self, query: str, k: int = 10) -> list[tuple[Assessment, float]]:
        """Search using TF-IDF cosine similarity."""
        if not self._ready or self._tfidf_vectorizer is None:
            return []

        query_vec = self._tfidf_vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        top_indices = np.argsort(similarities)[::-1][:k]

        results = []
        for idx in top_indices:
            if similarities[idx] > 0:
                results.append((self._assessments[idx], float(similarities[idx])))
        return results

    def search_bm25(self, query: str, k: int = 10) -> list[tuple[Assessment, float]]:
        """Search using BM25 sparse retrieval."""
        if not self._ready or not self._bm25:
            return []

        tokenized_query = _tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        top_indices = np.argsort(scores)[::-1][:k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((self._assessments[idx], float(scores[idx])))
        return results

    # Keep old method names for compatibility with tests
    def search_faiss(self, query: str, k: int = 10) -> list[tuple[Assessment, float]]:
        """Alias for search_tfidf (backward compatibility)."""
        return self.search_tfidf(query, k)

    def get_by_name(self, name: str) -> Assessment | None:
        """Look up an assessment by name (case-insensitive)."""
        return self._name_lookup.get(name.lower())

    def is_ready(self) -> bool:
        """Check whether indexes are built."""
        return self._ready

    @property
    def assessment_count(self) -> int:
        """Return the number of indexed assessments."""
        return len(self._assessments)
