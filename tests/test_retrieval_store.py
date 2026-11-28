"""Tests for the AssessmentStore hybrid retrieval module."""

import pytest

from app.models import Assessment
from app.retrieval.store import AssessmentStore, _build_text, _tokenize


# --- Fixtures ---


@pytest.fixture
def sample_assessments() -> list[Assessment]:
    """A small set of assessments for testing."""
    return [
        Assessment(
            name="Verbal Reasoning",
            url="https://example.com/verbal-reasoning",
            test_type="Ability & Aptitude",
            description="Measures the ability to understand and evaluate written passages.",
        ),
        Assessment(
            name="Numerical Reasoning",
            url="https://example.com/numerical-reasoning",
            test_type="Ability & Aptitude",
            description="Measures numerical problem-solving and data interpretation skills.",
        ),
        Assessment(
            name="Coding Pro",
            url="https://example.com/coding-pro",
            test_type="Skills & Knowledge",
            description="Assesses programming and software development capabilities in multiple languages.",
        ),
        Assessment(
            name="Personality Questionnaire",
            url="https://example.com/personality",
            test_type="Personality & Behavior",
            description="Evaluates workplace personality traits and behavioral tendencies.",
        ),
    ]


@pytest.fixture
def built_store(sample_assessments: list[Assessment]) -> AssessmentStore:
    """An AssessmentStore with indexes already built."""
    store = AssessmentStore(sample_assessments)
    store.build_index()
    return store


# --- Helper function tests ---


class TestBuildText:
    def test_concatenates_fields(self):
        a = Assessment(
            name="Test Name",
            url="https://example.com",
            test_type="Type A",
            description="A description",
        )
        result = _build_text(a)
        assert result == "Test Name Type A A description"

    def test_empty_description(self):
        a = Assessment(
            name="Test",
            url="https://example.com",
            test_type="Type",
            description="",
        )
        result = _build_text(a)
        assert result == "Test Type "


class TestTokenize:
    def test_lowercase_split(self):
        assert _tokenize("Hello World") == ["hello", "world"]

    def test_multiple_spaces(self):
        # split() handles multiple spaces
        assert _tokenize("one   two") == ["one", "two"]

    def test_empty_string(self):
        assert _tokenize("") == []


# --- AssessmentStore lifecycle tests ---


class TestAssessmentStoreLifecycle:
    def test_not_ready_before_build(self, sample_assessments):
        store = AssessmentStore(sample_assessments)
        assert not store.is_ready()

    def test_ready_after_build(self, built_store):
        assert built_store.is_ready()

    def test_assessment_count(self, built_store, sample_assessments):
        assert built_store.assessment_count == len(sample_assessments)

    def test_empty_store_is_ready_after_build(self):
        store = AssessmentStore([])
        store.build_index()
        assert store.is_ready()
        assert store.assessment_count == 0


# --- Search tests ---


class TestTfidfSearch:
    def test_returns_results(self, built_store):
        results = built_store.search("programming test")
        assert len(results) > 0

    def test_top_result_relevant(self, built_store):
        results = built_store.search("programming software development")
        assert results[0].name == "Coding Pro"

    def test_respects_k_limit(self, built_store):
        results = built_store.search("test", k=2)
        assert len(results) <= 2

    def test_search_before_build_returns_empty(self, sample_assessments):
        store = AssessmentStore(sample_assessments)
        results = store.search("anything")
        assert results == []

    def test_empty_store_returns_empty(self):
        store = AssessmentStore([])
        store.build_index()
        assert store.search("query") == []


class TestBm25Search:
    def test_returns_results(self, built_store):
        results = built_store.search_bm25("verbal reasoning")
        assert len(results) > 0

    def test_top_result_relevant(self, built_store):
        results = built_store.search_bm25("verbal reasoning")
        assert results[0][0].name == "Verbal Reasoning"

    def test_returns_scores(self, built_store):
        results = built_store.search_bm25("numerical")
        assert all(score > 0 for _, score in results)

    def test_respects_k_limit(self, built_store):
        results = built_store.search_bm25("test", k=2)
        assert len(results) <= 2

    def test_no_results_for_absent_term(self, built_store):
        results = built_store.search_bm25("xyznonexistent")
        assert results == []


class TestTfidfSearchMethod:
    def test_returns_tuples_with_scores(self, built_store):
        results = built_store.search_tfidf("coding skills")
        assert len(results) > 0
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)

    def test_scores_are_floats(self, built_store):
        results = built_store.search_tfidf("personality traits")
        for _, score in results:
            assert isinstance(score, float)


# --- get_by_name tests ---


class TestGetByName:
    def test_finds_existing(self, built_store):
        result = built_store.get_by_name("Coding Pro")
        assert result is not None
        assert result.url == "https://example.com/coding-pro"

    def test_returns_none_for_missing(self, built_store):
        assert built_store.get_by_name("Nonexistent Assessment") is None

    def test_case_insensitive(self, built_store):
        # Name lookup is case-insensitive
        result = built_store.get_by_name("coding pro")
        assert result is not None
        assert result.name == "Coding Pro"

    def test_case_insensitive_mixed_case(self, built_store):
        result = built_store.get_by_name("VERBAL REASONING")
        assert result is not None
        assert result.name == "Verbal Reasoning"


# --- RRF fusion correctness tests ---


class TestRRFFusionCorrectness:
    """Tests verifying Reciprocal Rank Fusion ranks items correctly."""

    def test_item_ranked_by_both_systems_ranks_higher(self, built_store):
        """An item appearing in both TF-IDF and BM25 results should rank
        higher than one appearing in only one retriever's results."""
        # "Verbal Reasoning" query: both keyword "verbal reasoning" (BM25 exact match)
        # and semantics (TF-IDF) should boost "Verbal Reasoning" to top
        results = built_store.search("verbal reasoning")
        assert len(results) > 0
        assert results[0].name == "Verbal Reasoning"

    def test_rrf_fusion_directly(self):
        """Directly test _rrf_fusion: item in both lists should outrank item in one."""
        a1 = Assessment(
            name="Both Systems",
            url="https://example.com/both",
            test_type="Type",
            description="Found by both",
        )
        a2 = Assessment(
            name="Only TF-IDF",
            url="https://example.com/tfidf-only",
            test_type="Type",
            description="Found by TF-IDF only",
        )
        a3 = Assessment(
            name="Only BM25",
            url="https://example.com/bm25-only",
            test_type="Type",
            description="Found by BM25 only",
        )

        store = AssessmentStore([])

        # a1 appears rank 1 in both lists; a2 only in TF-IDF, a3 only in BM25
        tfidf_results = [(a1, 0.95), (a2, 0.80)]
        bm25_results = [(a1, 5.0), (a3, 3.0)]

        fused = store._rrf_fusion(tfidf_results, bm25_results, k=3)

        # a1 should be ranked first since it appears in both lists
        assert fused[0].name == "Both Systems"
        # a2 and a3 should both appear but after a1
        remaining_names = {a.name for a in fused[1:]}
        assert "Only TF-IDF" in remaining_names
        assert "Only BM25" in remaining_names


# --- Semantic search relevance tests ---


class TestSemanticSearchRelevance:
    """Tests verifying semantic/conceptual matching works."""

    def test_coding_abilities_finds_coding_pro(self, built_store):
        """Semantic query 'coding abilities' should find 'Coding Pro' assessment."""
        results = built_store.search("coding abilities")
        result_names = [r.name for r in results]
        assert "Coding Pro" in result_names

    def test_personality_traits_finds_personality_questionnaire(self, built_store):
        """Semantic query should match conceptually related assessments."""
        results = built_store.search("workplace behavior evaluation")
        result_names = [r.name for r in results]
        assert "Personality Questionnaire" in result_names


# --- Exact keyword match tests ---


class TestExactKeywordMatch:
    """Tests that searching by exact assessment name returns it."""

    def test_exact_name_search_returns_assessment(self, built_store):
        """Searching for an exact assessment name should return it in results."""
        results = built_store.search("Verbal Reasoning")
        result_names = [r.name for r in results]
        assert "Verbal Reasoning" in result_names

    def test_exact_name_search_ranks_highly(self, built_store):
        """Exact name match should rank in top results."""
        results = built_store.search("Coding Pro")
        # Should be in top 2 at minimum
        top_names = [r.name for r in results[:2]]
        assert "Coding Pro" in top_names


# --- Edge case tests ---


class TestSearchEdgeCases:
    """Tests for edge cases in search functionality."""

    def test_empty_query(self, built_store):
        """Empty query should not crash and should return a list."""
        results = built_store.search("")
        assert isinstance(results, list)

    def test_very_long_query(self, built_store):
        """Very long query should not crash."""
        long_query = "assessment " * 500  # 500 repetitions
        results = built_store.search(long_query)
        assert isinstance(results, list)

    def test_single_character_query(self, built_store):
        """Single character query should not crash."""
        results = built_store.search("a")
        assert isinstance(results, list)

    def test_search_with_k_equals_1(self, built_store):
        """Search with k=1 should return at most 1 result."""
        results = built_store.search("reasoning", k=1)
        assert len(results) <= 1
        assert len(results) == 1  # With 4 assessments, should find at least 1

    def test_search_returns_assessment_objects(self, built_store):
        """Hybrid search() should return Assessment objects, not tuples."""
        results = built_store.search("reasoning")
        assert len(results) > 0
        for item in results:
            assert isinstance(item, Assessment)
            assert hasattr(item, "name")
            assert hasattr(item, "url")
            assert hasattr(item, "test_type")
            assert hasattr(item, "description")
