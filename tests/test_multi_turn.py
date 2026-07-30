import os
import sys
import time
import unittest
from unittest.mock import MagicMock

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import app, pipeline
from core.conversation_context import ConversationContextManager

class TestMultiTurnChatbot(unittest.TestCase):
    def setUp(self):
        # Configure app for testing
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        self.client = app.test_client()
        
        # Instantiate a context manager for tests
        self.context_manager = ConversationContextManager()
        pipeline["context_manager"] = self.context_manager
        
        # Clear session / testing context
        self.context_manager.clear_context()
        
        # Mock other pipeline components to avoid loading heavy modules
        self.mock_embeddings = MagicMock()
        self.mock_bm25 = MagicMock()
        self.mock_hybrid = MagicMock()
        self.mock_reranker = MagicMock()
        self.mock_context_builder = MagicMock()
        self.mock_llm = MagicMock()
        self.mock_lang_detector = MagicMock()
        self.mock_intent_recognizer = MagicMock()
        self.mock_query_reformulator = MagicMock()
        self.mock_scheme_matcher = MagicMock()
        self.mock_query_understanding = MagicMock()
        self.mock_category_handler = MagicMock()
        self.mock_confidence_scorer = MagicMock()
        self.mock_hallucination_detector = MagicMock()
        self.mock_source_verifier = MagicMock()
        
        pipeline["embeddings"] = self.mock_embeddings
        pipeline["bm25"] = self.mock_bm25
        pipeline["hybrid"] = self.mock_hybrid
        pipeline["reranker"] = self.mock_reranker
        pipeline["context_builder"] = self.mock_context_builder
        pipeline["llm"] = self.mock_llm
        pipeline["lang_detector"] = self.mock_lang_detector
        pipeline["intent_recognizer"] = self.mock_intent_recognizer
        pipeline["query_reformulator"] = self.mock_query_reformulator
        pipeline["scheme_matcher"] = self.mock_scheme_matcher
        pipeline["query_understanding"] = self.mock_query_understanding
        pipeline["category_handler"] = self.mock_category_handler
        pipeline["confidence_scorer"] = self.mock_confidence_scorer
        pipeline["hallucination_detector"] = self.mock_hallucination_detector
        pipeline["source_verifier"] = self.mock_source_verifier
        pipeline["recommender"] = None
        
        # Set up dynamic mock return for query understanding based on query content
        def mock_understand(q):
            intent = "information"
            q_lower = q.lower()
            if "apply" in q_lower or "अर्ज" in q_lower or "आवेदन" in q_lower or "कसा करायचा" in q_lower:
                intent = "application"
            elif "document" in q_lower or "दस्तावेज़" in q_lower or "कागदपत्रे" in q_lower or "दस्तावेज़?" in q_lower:
                intent = "documents"
            elif "eligible" in q_lower or "पात्र" in q_lower:
                intent = "eligibility"
            elif "benefit" in q_lower or "लाभ" in q_lower or "फायदे" in q_lower or "फायदे?" in q_lower:
                intent = "benefits"
            elif "website" in q_lower or "संकेतस्थळ" in q_lower or "portal" in q_lower:
                intent = "official_website"
            elif "launch" in q_lower or "started" in q_lower:
                intent = "launched_year"
            elif "compare" in q_lower:
                intent = "comparison"
            
            entities = []
            if "pm kisan" in q_lower or "किसान" in q_lower or "kisan" in q_lower:
                entities.append({"type": "scheme_name", "value": "PM Kisan"})
            elif "pmfby" in q_lower or "पीएमएफबीवाय" in q_lower or "fasal bima" in q_lower:
                entities.append({"type": "scheme_name", "value": "PMFBY"})
            elif "e-nam" in q_lower or "enam" in q_lower:
                entities.append({"type": "scheme_name", "value": "e-NAM"})
                
            lang = "English"
            if "काय" in q or "अर्ज" in q or "पात्र" in q or "फायदे" in q:
                lang = "Marathi"
            elif "क्या" in q or "दस्तावेज़" in q or "आवेदन" in q or "लाभ" in q:
                lang = "Hindi"
                
            return {
                "language": lang,
                "intent": intent,
                "normalized_query": q,
                "entities": entities
            }
            
        self.mock_query_understanding.understand.side_effect = mock_understand
        
        # Other defaults
        self.mock_lang_detector.detect.return_value = {"detected_language": "en", "normalized_query": "test query"}
        self.mock_intent_recognizer.classify.return_value = {"intent": "information", "confidence": 0.95}
        self.mock_query_reformulator.reformulate.side_effect = lambda q, intent, scheme_matcher: {"reformulated_query": q}
        self.mock_scheme_matcher.match.return_value = []
        self.mock_category_handler.detect_category.return_value = None
        self.mock_hybrid.search.return_value = []
        self.mock_reranker.rerank.return_value = []
        self.mock_context_builder.build_context.return_value = {"context_text": "Mock context", "sources": [], "num_chunks_used": 0}
        self.mock_llm.generate.return_value = {"answer": "Mock LLM answer", "model_used": "mock-llm"}
        self.mock_confidence_scorer.score.return_value = {"score": 0.95, "level": "high", "explanation": "Mock score"}
        self.mock_hallucination_detector.detect.return_value = {"is_grounded": True, "grounding_score": 1.0, "warnings": []}
        self.mock_source_verifier.verify_and_format.return_value = {"formatted_sources": []}

    def set_session_context(self, scheme_name, intent, attribute, confidence, matched_schemes=None, language="en", is_comparison=False, timestamp=None):
        with self.client.session_transaction() as sess:
            sess["chat_context"] = {
                "last_scheme": scheme_name,
                "last_intent": intent,
                "last_attribute": attribute,
                "confidence": confidence,
                "matched_schemes": matched_schemes or [scheme_name],
                "is_comparison": is_comparison or (matched_schemes is not None and len(matched_schemes) > 1),
                "language": language,
                "timestamp": timestamp or time.time()
            }

    def test_scenario_1_follow_up_retrieval(self):
        """Scenario 1: What is PM Kisan? -> How do I apply? -> Documents? -> Benefits? -> Official website?"""
        self.mock_scheme_matcher.match.side_effect = lambda q: (
            [{"scheme_name": "Pradhan Mantri Kisan Samman Nidhi", "score": 95, "match_type": "alias"}]
            if any(w in q.lower() for w in ["pm kisan", "kisan", "pradhan mantri kisan samman nidhi"]) else []
        )
        self.mock_llm.generate.return_value = {"answer": "PM Kisan provides 6000 rupees to farmers", "model_used": "mock-llm"}
        
        with self.client:
            res = self.client.post("/api/chat", json={"message": "What is PM Kisan?"})
            self.assertEqual(res.status_code, 200)
            
            # Now simulate follow-up "How do I apply?"
            self.mock_llm.generate.return_value = {"answer": "PM Kisan application steps.", "model_used": "mock-llm"}
            res = self.client.post("/api/chat", json={"message": "How do I apply?"})
            self.assertEqual(res.status_code, 200)
            self.assertIn("application", res.json["answer"].lower())

            # Documents?
            self.mock_llm.generate.return_value = {"answer": "Aadhaar Card and Land Records.", "model_used": "mock-llm"}
            res = self.client.post("/api/chat", json={"message": "Documents?"})
            self.assertEqual(res.status_code, 200)
            self.assertIn("aadhaar", res.json["answer"].lower())

    def test_scenario_2_follow_up_pmfby(self):
        """Scenario 2: Tell me about PMFBY -> Who is eligible? -> Premium? -> Claim process?"""
        self.mock_scheme_matcher.match.side_effect = lambda q: (
            [{"scheme_name": "Pradhan Mantri Fasal Bima Yojana", "score": 95, "match_type": "alias"}]
            if any(w in q.lower() for w in ["pmfby", "fasal bima", "pradhan mantri fasal bima yojana"]) else []
        )
        self.mock_llm.generate.return_value = {"answer": "PMFBY is crop insurance.", "model_used": "mock-llm"}
        
        with self.client:
            res = self.client.post("/api/chat", json={"message": "Tell me about PMFBY"})
            self.assertEqual(res.status_code, 200)
            
            # Who is eligible?
            self.mock_llm.generate.return_value = {"answer": "PMFBY eligibility details.", "model_used": "mock-llm"}
            res = self.client.post("/api/chat", json={"message": "Who is eligible?"})
            self.assertEqual(res.status_code, 200)
            self.assertIn("eligibility", res.json["answer"].lower())

    def test_scenario_3_context_update(self):
        """Scenario 3: What is PM Kisan? -> Tell me about e-NAM -> Benefits?"""
        self.mock_scheme_matcher.match.side_effect = lambda q: (
            [{"scheme_name": "Pradhan Mantri Kisan Samman Nidhi", "score": 95, "match_type": "alias"}]
            if "kisan" in q.lower() else (
                [{"scheme_name": "National Agriculture Market (e-NAM)", "score": 95, "match_type": "alias"}]
                if "e-nam" in q.lower() else []
            )
        )
        
        with self.client:
            # 1. PM Kisan
            self.client.post("/api/chat", json={"message": "What is PM Kisan?"})
            # 2. e-NAM
            self.client.post("/api/chat", json={"message": "Tell me about e-NAM"})
            
            # 3. Benefits? -> Should match e-NAM
            self.mock_llm.generate.return_value = {"answer": "e-NAM benefits.", "model_used": "mock-llm"}
            res = self.client.post("/api/chat", json={"message": "Benefits?"})
            self.assertEqual(res.status_code, 200)
            self.assertIn("e-nam", res.json["answer"].lower())

    def test_scenario_4_no_stored_context(self):
        """Scenario 4: How do I apply? (with no context) -> returns please specify"""
        res = self.client.post("/api/chat", json={"message": "How do I apply?"})
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json["answer"], "Please specify which government scheme you are referring to.")

    def test_scenario_5_category_recommendation_clears_context(self):
        """Scenario 5: Show agriculture schemes -> Benefits?"""
        self.set_session_context("Pradhan Mantri Kisan Samman Nidhi", "information", "information", 95)
        
        with self.client:
            # Broad recommendation query clears context
            res1 = self.client.post("/api/chat", json={"message": "Show agriculture schemes"})
            self.assertEqual(res1.status_code, 200)
            
            # Benefits? -> returns Please specify because context was cleared
            res2 = self.client.post("/api/chat", json={"message": "Benefits?"})
            self.assertEqual(res2.status_code, 200)
            self.assertEqual(res2.json["answer"], "Please specify which government scheme you are referring to.")

    def test_scenario_6_comparison_ambiguity(self):
        """Scenario 6: Compare PM Kisan and PMFBY -> Benefits? -> returns comparison ambiguity warning"""
        self.set_session_context(
            scheme_name="Pradhan Mantri Kisan Samman Nidhi",
            intent="comparison",
            attribute="comparison",
            confidence=95,
            matched_schemes=["Pradhan Mantri Kisan Samman Nidhi", "Pradhan Mantri Fasal Bima Yojana"],
            is_comparison=True
        )
        
        with self.client:
            res = self.client.post("/api/chat", json={"message": "Benefits?"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["answer"], "Your previous question involved multiple schemes. Please specify which scheme you are referring to.")

    def test_scenario_7_official_website(self):
        """Scenario 7: PM Kisan -> Official website? (returns website)"""
        self.set_session_context("Pradhan Mantri Kisan Samman Nidhi", "information", "information", 95)
        self.mock_scheme_matcher.match.side_effect = lambda q: (
            [{"scheme_name": "Pradhan Mantri Kisan Samman Nidhi", "score": 95, "match_type": "alias"}]
            if "Pradhan Mantri Kisan Samman Nidhi" in q else []
        )
        self.mock_llm.generate.return_value = {"answer": "https://pmkisan.gov.in", "model_used": "mock-llm"}
        
        with self.client:
            res = self.client.post("/api/chat", json={"message": "Official website?"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["answer"], "https://pmkisan.gov.in")

    def test_scenario_8_language_continuity(self):
        """Scenario 8: Language Continuity (Hindi/Marathi/English swaps)"""
        # Set Hindi context
        self.set_session_context("Pradhan Mantri Kisan Samman Nidhi", "information", "information", 95, language="hi")
        self.mock_scheme_matcher.match.side_effect = lambda q: (
            [{"scheme_name": "Pradhan Mantri Kisan Samman Nidhi", "score": 95, "match_type": "alias"}]
            if "Pradhan Mantri Kisan Samman Nidhi" in q else []
        )
        self.mock_llm.generate.return_value = {"answer": "दस्तावेज़ सूची", "model_used": "mock-llm"}
        
        with self.client:
            # 1. दस्तावेज़? -> Should return Devanagari/Hindi
            res = self.client.post("/api/chat", json={"message": "दस्तावेज़?"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["metadata"]["detected_language"], "hi")

    def test_scenario_9_english_pronoun_resolution(self):
        """Scenario 9: What is PM Kisan? -> When was it launched? (pronoun replacement)"""
        self.set_session_context("Pradhan Mantri Kisan Samman Nidhi", "information", "information", 95, language="en")
        self.mock_scheme_matcher.match.side_effect = lambda q: (
            [{"scheme_name": "Pradhan Mantri Kisan Samman Nidhi", "score": 95, "match_type": "alias"}]
            if "Pradhan Mantri Kisan Samman Nidhi" in q else []
        )
        self.mock_llm.generate.return_value = {"answer": "It was launched in 2019.", "model_used": "mock-llm"}
        
        with self.client:
            res = self.client.post("/api/chat", json={"message": "When was it launched?"})
            self.assertEqual(res.status_code, 200)
            self.assertIn("2019", res.json["answer"])

    def test_scenario_10_hindi_reference_resolution(self):
        """Scenario 10: Hindi pronoun/reference replacement"""
        self.set_session_context("Pradhan Mantri Kisan Samman Nidhi", "information", "information", 95, language="hi")
        self.mock_scheme_matcher.match.side_effect = lambda q: (
            [{"scheme_name": "Pradhan Mantri Kisan Samman Nidhi", "score": 95, "match_type": "alias"}]
            if "Pradhan Mantri Kisan Samman Nidhi" in q else []
        )
        self.mock_llm.generate.return_value = {"answer": "आधार कार्ड चाहिए।", "model_used": "mock-llm"}
        
        with self.client:
            res = self.client.post("/api/chat", json={"message": "इसके लिए कौन से दस्तावेज़ चाहिए?"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["metadata"]["detected_language"], "hi")

    def test_scenario_11_marathi_reference_resolution(self):
        """Scenario 11: Marathi reference resolution"""
        self.set_session_context("Pradhan Mantri Fasal Bima Yojana", "information", "information", 95, language="mr")
        self.mock_scheme_matcher.match.side_effect = lambda q: (
            [{"scheme_name": "Pradhan Mantri Fasal Bima Yojana", "score": 95, "match_type": "alias"}]
            if "Pradhan Mantri Fasal Bima Yojana" in q else []
        )
        self.mock_llm.generate.return_value = {"answer": "सर्व शेतकरी पात्र आहेत.", "model_used": "mock-llm"}
        
        with self.client:
            res = self.client.post("/api/chat", json={"message": "या योजनेसाठी कोण पात्र आहे?"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["metadata"]["detected_language"], "mr")

    def test_scenario_12_context_expiration(self):
        """Scenario 12: Context expires after 30 minutes (mocked timestamp)"""
        # Set context with a timestamp 31 minutes ago (31 * 60 = 1860 seconds ago)
        self.set_session_context(
            "Pradhan Mantri Kisan Samman Nidhi", "information", "information", 95,
            timestamp=time.time() - 1900
        )
        
        with self.client:
            res = self.client.post("/api/chat", json={"message": "Benefits?"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["answer"], "Please specify which government scheme you are referring to.")

if __name__ == "__main__":
    unittest.main()
