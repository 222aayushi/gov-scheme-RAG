"""
Test Suite for the Government Scheme RAG Chatbot Pipeline.
Tests cover document loading, query processing, retrieval, and post-processing.
"""

import os
import sys
import pytest

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Document Loader Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDocumentLoader:
    """Tests for the document loading and chunking module."""

    def test_csv_loading(self):
        """Test that CSV files are loaded and chunked correctly."""
        from core.document_loader import DocumentLoader
        from config import CSV_DIR

        loader = DocumentLoader()
        csv_path = os.path.join(CSV_DIR, "government_schemes.csv")

        if os.path.exists(csv_path):
            chunks = loader.load_csv(csv_path)
            assert len(chunks) > 0, "Should produce at least one chunk from CSV"
            assert hasattr(chunks[0], "text"), "Chunks should have 'text' attribute"
            assert hasattr(chunks[0], "metadata"), "Chunks should have 'metadata' attribute"
            assert "scheme_name" in chunks[0].metadata, "Metadata should contain scheme_name"

    def test_chunk_size(self):
        """Test that chunks respect the configured size limits."""
        from core.document_loader import DocumentLoader
        from config import CSV_DIR, CHUNK_SIZE

        loader = DocumentLoader()
        csv_path = os.path.join(CSV_DIR, "government_schemes.csv")

        if os.path.exists(csv_path):
            chunks = loader.load_csv(csv_path)
            for chunk in chunks:
                # Allow some tolerance due to splitting heuristics
                assert len(chunk.text) <= CHUNK_SIZE * 1.5, \
                    f"Chunk too large: {len(chunk.text)} chars"

    def test_scheme_names_extracted(self):
        """Test that scheme names are properly extracted from CSV."""
        from core.document_loader import DocumentLoader
        from config import CSV_DIR

        loader = DocumentLoader()
        csv_path = os.path.join(CSV_DIR, "government_schemes.csv")

        if os.path.exists(csv_path):
            loader.load_csv(csv_path)
            assert len(loader.scheme_names) > 0, "Should extract scheme names"
            assert "PM Kisan Samman Nidhi" in loader.scheme_names


# ─────────────────────────────────────────────────────────────────────────────
# 2. Language Detector Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLanguageDetector:
    """Tests for the language detection module."""

    def test_english_detection(self):
        """Test English query detection."""
        from processing.language_detector import LanguageDetector

        detector = LanguageDetector()
        result = detector.detect("What is PM Kisan scheme?")
        assert result["detected_language"] == "en"
        assert result["normalized_query"] == "What is PM Kisan scheme?"

    def test_hindi_detection(self):
        """Test Hindi query detection."""
        from processing.language_detector import LanguageDetector

        detector = LanguageDetector()
        result = detector.detect("आयुष्मान भारत योजना क्या है?")
        assert result["detected_language"] == "hi"
        assert len(result["normalized_query"]) > 0

    def test_hinglish_detection(self):
        """Test Hinglish query detection."""
        from processing.language_detector import LanguageDetector

        detector = LanguageDetector()
        result = detector.detect("pm kisan yojana ke labh batao")
        assert result["detected_language"] in ["hinglish", "en"]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Intent Recognizer Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestIntentRecognizer:
    """Tests for the intent recognition module."""

    def test_eligibility_intent(self):
        """Test eligibility intent detection."""
        from processing.intent_recognizer import IntentRecognizer

        recognizer = IntentRecognizer()
        result = recognizer.recognize("Who is eligible for PM Kisan?")
        assert result["intent"] == "eligibility"

    def test_benefits_intent(self):
        """Test benefits intent detection."""
        from processing.intent_recognizer import IntentRecognizer

        recognizer = IntentRecognizer()
        result = recognizer.recognize("What are the benefits of Ayushman Bharat?")
        assert result["intent"] == "benefits"

    def test_application_intent(self):
        """Test application intent detection."""
        from processing.intent_recognizer import IntentRecognizer

        recognizer = IntentRecognizer()
        result = recognizer.recognize("How to apply for Mudra loan?")
        assert result["intent"] == "application"

    def test_information_intent(self):
        """Test information intent detection."""
        from processing.intent_recognizer import IntentRecognizer

        recognizer = IntentRecognizer()
        result = recognizer.recognize("Tell me about Digital India programme")
        assert result["intent"] == "information"

    def test_empty_query_default(self):
        """Test that empty queries default to information."""
        from processing.intent_recognizer import IntentRecognizer

        recognizer = IntentRecognizer()
        result = recognizer.recognize("")
        assert result["intent"] == "information"


# ─────────────────────────────────────────────────────────────────────────────
# 4. Query Reformulator Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestQueryReformulator:
    """Tests for the query reformulation module."""

    def test_abbreviation_expansion(self):
        """Test that abbreviations are expanded."""
        from processing.query_reformulator import QueryReformulator

        reformulator = QueryReformulator()
        result = reformulator.reformulate("pmkisan eligibility")
        assert "Kisan" in result["reformulated_query"] or "kisan" in result["reformulated_query"]
        assert len(result["expansions_applied"]) > 0

    def test_intent_augmentation(self):
        """Test intent-based augmentation."""
        from processing.query_reformulator import QueryReformulator

        reformulator = QueryReformulator()
        result = reformulator.reformulate("PM Kisan scheme", intent="eligibility")
        assert "eligibility" in result["reformulated_query"].lower()

    def test_query_cleaning(self):
        """Test that queries are cleaned properly."""
        from processing.query_reformulator import QueryReformulator

        reformulator = QueryReformulator()
        result = reformulator.reformulate("  What is  PM_Kisan???  ")
        assert "???" not in result["reformulated_query"]


# ─────────────────────────────────────────────────────────────────────────────
# 5. Scheme Matcher Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSchemeMatcher:
    """Tests for the fuzzy scheme matching module."""

    def test_exact_match(self):
        """Test exact scheme name matching."""
        from processing.scheme_matcher import SchemeMatcher

        matcher = SchemeMatcher(load_existing=False)
        matcher.build_registry(["PM Kisan Samman Nidhi", "Ayushman Bharat"])

        results = matcher.match("PM Kisan Samman Nidhi")
        assert len(results) > 0
        assert results[0]["scheme_name"] == "PM Kisan Samman Nidhi"

    def test_fuzzy_match(self):
        """Test fuzzy scheme name matching."""
        from processing.scheme_matcher import SchemeMatcher

        matcher = SchemeMatcher(load_existing=False)
        matcher.build_registry(["PM Kisan Samman Nidhi", "Ayushman Bharat"])

        results = matcher.match("pm kisan yojna")
        assert len(results) > 0

    def test_alias_generation(self):
        """Test that aliases are generated correctly."""
        from processing.scheme_matcher import SchemeMatcher

        aliases = SchemeMatcher._generate_aliases("Pradhan Mantri Jan Arogya Yojana (PM-JAY)")
        assert any("pm-jay" in a.lower() for a in aliases)

    def test_hindi_aliases_and_expansion(self):
        """Test that Devanagari and Hinglish aliases resolve to canonical names."""
        from processing.scheme_matcher import SchemeMatcher
        matcher = SchemeMatcher(load_existing=False)
        matcher.build_registry(["Pradhan Mantri Kisan Samman Nidhi", "National Agriculture Market (e-NAM)", "Pradhan Mantri Krishi Sinchai Yojana"])
        
        # Test Hindi alias match
        res = matcher.match("पीएम किसान")
        assert len(res) > 0
        assert res[0]["scheme_name"] == "Pradhan Mantri Kisan Samman Nidhi"
        
        # Test alternate alias
        res = matcher.match("ई-नाम")
        assert len(res) > 0
        assert res[0]["scheme_name"] == "National Agriculture Market (e-NAM)"

    def test_short_query_understanding(self):
        """Test that short queries override intent to information."""
        from processing.query_understanding import QueryUnderstandingAssistant as QueryUnderstanding
        qu = QueryUnderstanding()
        
        res = qu.understand("PM Kisan")
        assert res["intent"] == "information"
        assert any(e["type"] == "scheme_name" and "pm kisan" in e["value"].lower() for e in res["entities"])

    def test_section_boundary_enforcement(self):
        """Test that parsing segments text exactly at defined boundary headers."""
        from core.llm import LLMManager
        llm = LLMManager()
        
        chunk_text = "Benefits: The scheme provides premium subsidies.\nExclusions: Farmers who do not own land are excluded."
        sections = llm._parse_chunk_to_sections(chunk_text)
        
        assert "Benefits" in sections
        assert "Exclusions" in sections
        assert "subsid" in sections["Benefits"][0].lower()
        assert "farmers" not in sections["Benefits"][0].lower() # should have stopped at Exclusions:

    def test_category_and_state_intents(self):
        """Test that category and state queries are classified correctly."""
        from processing.query_understanding import QueryUnderstandingAssistant as QueryUnderstanding
        qu = QueryUnderstanding()
        
        res1 = qu.understand("Which category does e-NAM belong to?")
        assert res1["intent"] == "category"
        
        res2 = qu.understand("What state is PM Kisan applicable in?")
        assert res2["intent"] == "state_coverage"

    def test_llm_comparison_formatting(self):
        """Test that comparison intent formats schemes with a divider line."""
        from core.llm import LLMManager
        llm = LLMManager()
        
        context = "[Source 1] (PM Kisan):\nDescription: PM Kisan is a direct benefit transfer scheme.\n[Source 2] (PMFBY):\nDescription: PMFBY is a crop insurance scheme."
        ans = llm._format_context_as_answer(context, "Compare PM Kisan and PMFBY", intent="comparison")
        
        assert "PM Kisan" in ans
        assert "PMFBY" in ans
        assert "----------------------------------------" in ans

    def test_translate_unmask_lowercase_generic_words(self):
        """Test that common generic words in lowercase (like needs, health) are not masked during translation."""
        import app
        from app import translate_text_content
        from processing.scheme_matcher import SchemeMatcher
        
        orig_translate = app.safe_translate_text
        captured_text = None
        
        def mock_translate(text, source, target):
            nonlocal captured_text
            captured_text = text
            return text
            
        app.safe_translate_text = mock_translate
        
        try:
            sm = SchemeMatcher()
            sm.scheme_aliases = {"needs": ["New Scheme"], "health and": ["Health Scheme"]}
            
            res = translate_text_content("Proper crop health and financial needs.", target_lang="hi", scheme_matcher=sm)
            
            assert "Q0Q" not in captured_text
            assert "Q1Q" not in captured_text
            assert "health and" in captured_text
            assert "needs" in captured_text
        finally:
            app.safe_translate_text = orig_translate


# ─────────────────────────────────────────────────────────────────────────────
# 5.5. Context Builder Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestContextBuilder:
    """Tests for the ContextBuilder module, including chunk combining, priority sorting, and deduplication."""

    def test_build_context_deduplication(self):
        """Test that exact and overlapping duplicate chunks are filtered out."""
        from core.context_builder import ContextBuilder
        from core.document_loader import DocumentChunk

        builder = ContextBuilder()
        mock_results = [
            {"chunk": DocumentChunk("Scheme Name: PM Kisan\nDescription: This is description.", {"scheme_name": "PM Kisan", "section": "Description"})},
            {"chunk": DocumentChunk("Scheme Name: PM Kisan\nDescription: This is description.", {"scheme_name": "PM Kisan", "section": "Description"})},  # Exact duplicate
            {"chunk": DocumentChunk("Scheme Name: PM Kisan\nDescription: THIS is DESCRIPTION.", {"scheme_name": "PM Kisan", "section": "Description"})},  # Case duplicate
        ]

        result = builder.build_context(mock_results)
        assert result["num_chunks_used"] == 1
        assert "This is description." in result["context_text"]

    def test_build_context_combining_and_sorting(self):
        """Test that chunks of the same scheme are combined and sorted by section priority."""
        from core.context_builder import ContextBuilder
        from core.document_loader import DocumentChunk

        builder = ContextBuilder()
        mock_results = [
            {"chunk": DocumentChunk("Scheme Name: PM Kisan\nBenefits: Rs 6000 cash.", {"scheme_name": "PM Kisan", "section": "Benefits"})},
            {"chunk": DocumentChunk("Scheme Name: PM Kisan\nDescription: PM Kisan is a scheme.", {"scheme_name": "PM Kisan", "section": "Description"})},
            {"chunk": DocumentChunk("Scheme Name: PM Kisan\nEligibility: Landholding farmers.", {"scheme_name": "PM Kisan", "section": "Eligibility"})},
        ]

        result = builder.build_context(mock_results)
        # Verify combining: there should be only one [Source 1] block
        assert result["context_text"].count("[Source") == 1
        assert "[Source 1] (PM Kisan):" in result["context_text"]
        
        # Verify sorting: Description should come before Benefits, which comes before Eligibility
        desc_idx = result["context_text"].find("Description: PM Kisan is a scheme.")
        benefits_idx = result["context_text"].find("Benefits: Rs 6000 cash.")
        elig_idx = result["context_text"].find("Eligibility: Landholding farmers.")
        
        assert desc_idx != -1
        assert benefits_idx != -1
        assert elig_idx != -1
        assert desc_idx < benefits_idx < elig_idx


# ─────────────────────────────────────────────────────────────────────────────
# 6. Confidence Scorer Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestConfidenceScorer:
    """Tests for the confidence scoring module."""

    def test_empty_results(self):
        """Test confidence scoring with no results."""
        from postprocessing.confidence_scorer import ConfidenceScorer

        scorer = ConfidenceScorer()
        result = scorer.score([])
        assert result["level"] == "low"
        assert result["score"] == 0.0

    def test_score_range(self):
        """Test that confidence scores are within valid range."""
        from postprocessing.confidence_scorer import ConfidenceScorer
        from core.document_loader import DocumentChunk

        scorer = ConfidenceScorer()

        mock_results = [{
            "chunk": DocumentChunk("Test content about PM Kisan", {"scheme_name": "PM Kisan"}),
            "rerank_score": 5.0,
            "rrf_score": 0.03,
        }]

        result = scorer.score(mock_results)
        assert 0 <= result["score"] <= 1
        assert result["level"] in ["high", "medium", "low"]

    def test_field_completeness_signal(self):
        """Test that field completeness signal is computed and affects confidence score."""
        from postprocessing.confidence_scorer import ConfidenceScorer
        from core.document_loader import DocumentChunk

        scorer = ConfidenceScorer()

        # Case 1: Low completeness (only Description)
        low_results = [
            {"chunk": DocumentChunk("Text", {"scheme_name": "PM Kisan", "section": "Description"}), "rerank_score": 5.0, "rrf_score": 0.03}
        ]
        low_score = scorer.score(low_results)

        # Case 2: High completeness (Description, Benefits, Eligibility, Official Website)
        high_results = [
            {"chunk": DocumentChunk("Text", {"scheme_name": "PM Kisan", "section": "Description"}), "rerank_score": 5.0, "rrf_score": 0.03},
            {"chunk": DocumentChunk("Text", {"scheme_name": "PM Kisan", "section": "Benefits"}), "rerank_score": 5.0, "rrf_score": 0.03},
            {"chunk": DocumentChunk("Text", {"scheme_name": "PM Kisan", "section": "Eligibility"}), "rerank_score": 5.0, "rrf_score": 0.03},
            {"chunk": DocumentChunk("Text", {"scheme_name": "PM Kisan", "section": "Official Website"}), "rerank_score": 5.0, "rrf_score": 0.03},
        ]
        high_score = scorer.score(high_results)

        assert "field_completeness" in low_score["signals"]
        assert "field_completeness" in high_score["signals"]
        assert high_score["signals"]["field_completeness"] > low_score["signals"]["field_completeness"]
        assert high_score["score"] > low_score["score"]


# ─────────────────────────────────────────────────────────────────────────────
# 7. Source Verifier Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSourceVerifier:
    """Tests for the source verification module."""

    def test_format_sources(self):
        """Test source formatting for UI."""
        from postprocessing.source_verifier import SourceVerifier

        verifier = SourceVerifier()
        sources = [{
            "scheme_name": "PM Kisan",
            "source_file": "government_schemes.csv",
            "source_type": "csv",
            "category": "Agriculture",
            "url": "https://pmkisan.gov.in/",
            "rerank_score": 3.5,
        }]

        result = verifier.verify_and_format("Answer about PM Kisan", sources)
        assert result["source_count"] == 1
        assert result["formatted_sources"][0]["icon"] == "📊"

    def test_empty_sources(self):
        """Test handling of empty sources."""
        from postprocessing.source_verifier import SourceVerifier

        verifier = SourceVerifier()
        result = verifier.verify_and_format("Some answer", [])
        assert result["source_count"] == 0
        assert result["has_citations"] is False


# ─────────────────────────────────────────────────────────────────────────────
# 8. Hallucination Detector Tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHallucinationDetector:
    """Tests for the hallucination detection module."""

    def test_grounded_answer(self):
        """Test that a grounded answer passes the check."""
        from postprocessing.hallucination_detector import HallucinationDetector
        from core.document_loader import DocumentChunk

        detector = HallucinationDetector()
        answer = "PM Kisan provides Rs 6000 per year to eligible farmers."
        chunks = [DocumentChunk(
            "PM-KISAN provides income support. An amount of Rs 6000 per year "
            "is transferred to eligible farmers.",
            {"scheme_name": "PM Kisan"}
        )]

        result = detector.detect(answer, chunks)
        assert result["grounding_score"] > 0.3

    def test_empty_input(self):
        """Test handling of empty inputs."""
        from postprocessing.hallucination_detector import HallucinationDetector

        detector = HallucinationDetector()
        result = detector.detect("", [])
        assert result["is_grounded"] is True


# ─────────────────────────────────────────────────────────────────────────────
# Run tests
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
