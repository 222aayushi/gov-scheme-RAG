"""
Hallucination Detector Module
Verifies that generated answer claims are grounded in the retrieved context.
Flags ungrounded sentences.
"""

import re
import numpy as np


class HallucinationDetector:
    """
    Detects potential hallucinations by checking if each sentence
    in the generated answer is grounded in the retrieved context chunks.
    """

    def __init__(self, embedding_manager=None):
        self.embedding_manager = embedding_manager

    def detect(self, answer: str, context_chunks: list, query: str = None) -> dict:
        """
        Check the answer for potential hallucinations.

        Args:
            answer:         The generated answer text.
            context_chunks: List of DocumentChunk objects used as context.
            query:          The original user query (optional).

        Returns:
            Dict with:
                - "is_grounded": Overall grounding assessment (bool).
                - "grounding_score": Overall grounding score (0-1).
                - "sentence_analysis": Per-sentence grounding analysis.
                - "flagged_sentences": List of potentially hallucinated sentences.
                - "warnings": List of warning messages.
        """
        if not answer or not context_chunks:
            return {
                "is_grounded": True,
                "grounding_score": 1.0,
                "sentence_analysis": [],
                "flagged_sentences": [],
                "warnings": [],
            }

        # Split answer into sentences
        sentences = self._split_into_sentences(answer)
        if not sentences:
            return {
                "is_grounded": True,
                "grounding_score": 1.0,
                "sentence_analysis": [],
                "flagged_sentences": [],
                "warnings": [],
            }

        # Get context texts
        context_texts = [chunk.text if hasattr(chunk, 'text') else str(chunk) 
                        for chunk in context_chunks]
        combined_context = " ".join(context_texts).lower()

        sentence_analysis = []
        flagged = []
        warnings = []

        for sentence in sentences:
            analysis = self._check_sentence(sentence, context_texts, combined_context)
            sentence_analysis.append(analysis)

            if not analysis["is_grounded"]:
                flagged.append(sentence)

        # Overall grounding score
        if sentence_analysis:
            grounding_score = np.mean([s["score"] for s in sentence_analysis])
        else:
            grounding_score = 1.0

        is_grounded = grounding_score >= 0.5 and len(flagged) <= len(sentences) * 0.3

        # Generate warnings
        if not is_grounded:
            warnings.append("⚠️ Some claims in this answer may not be fully supported by the source documents.")
        if len(flagged) > 0:
            warnings.append(f"⚠️ {len(flagged)} out of {len(sentences)} sentences could not be verified against sources.")

        # Check for specific hallucination patterns
        pattern_warnings = self._check_hallucination_patterns(answer, combined_context)
        warnings.extend(pattern_warnings)

        return {
            "is_grounded": is_grounded,
            "grounding_score": round(float(grounding_score), 3),
            "sentence_analysis": sentence_analysis,
            "flagged_sentences": flagged,
            "warnings": warnings,
        }

    def _check_sentence(self, sentence: str, context_texts: list, combined_context: str) -> dict:
        """Check if a single sentence is grounded in the context."""
        sentence_lower = sentence.lower().strip()

        # Skip very short sentences or common phrases
        if len(sentence_lower) < 15 or self._is_filler(sentence_lower):
            return {"sentence": sentence, "is_grounded": True, "score": 1.0, "method": "skip_filler"}

        # Method 1: Keyword overlap
        keyword_score = self._keyword_overlap_score(sentence_lower, combined_context)

        # Method 2: Check if key facts (numbers, names) exist in context
        fact_score = self._fact_check_score(sentence, combined_context)

        # Method 3: Embedding similarity (if available)
        embedding_score = 0.5  # Neutral default
        if self.embedding_manager:
            try:
                sent_emb = self.embedding_manager.encode_text(sentence)
                max_sim = 0
                for ctx_text in context_texts:
                    ctx_emb = self.embedding_manager.encode_text(ctx_text)
                    sim = float(np.dot(sent_emb, ctx_emb))
                    max_sim = max(max_sim, sim)
                embedding_score = max(0, min(1, max_sim))
            except Exception:
                pass

        # Weighted combination
        final_score = (keyword_score * 0.35 + fact_score * 0.35 + embedding_score * 0.30)
        is_grounded = final_score >= 0.4

        return {
            "sentence": sentence,
            "is_grounded": is_grounded,
            "score": round(final_score, 3),
            "method": "multi_signal",
            "keyword_score": round(keyword_score, 3),
            "fact_score": round(fact_score, 3),
        }

    @staticmethod
    def _keyword_overlap_score(sentence: str, context: str) -> float:
        """Calculate keyword overlap between sentence and context."""
        # Extract content words (not stop words)
        stop_words = {"the", "a", "an", "is", "are", "was", "were", "be",
                      "been", "being", "have", "has", "had", "do", "does",
                      "did", "will", "would", "could", "should", "may",
                      "and", "or", "but", "in", "on", "at", "to", "for",
                      "of", "with", "by", "from", "as", "into", "through",
                      "this", "that", "it", "its", "not", "no", "can"}

        words = set(re.findall(r"\b[a-z]{3,}\b", sentence))
        content_words = words - stop_words

        if not content_words:
            return 1.0  # No meaningful content to check

        matched = sum(1 for w in content_words if w in context)
        return matched / len(content_words)

    @staticmethod
    def _fact_check_score(sentence: str, context: str) -> float:
        """Check if specific facts (numbers, proper nouns) in sentence exist in context."""
        # Extract numbers (amounts, percentages, dates)
        numbers = re.findall(r"\b\d[\d,]*\.?\d*\b", sentence)
        # Extract potential proper nouns / scheme names (capitalized words)
        proper_nouns = re.findall(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b", sentence)

        facts = numbers + [p.lower() for p in proper_nouns if len(p) > 3]

        if not facts:
            return 0.8  # No specific facts to verify

        context_lower = context.lower()
        matched = sum(1 for f in facts if f.lower() in context_lower)

        return matched / len(facts) if facts else 1.0

    @staticmethod
    def _is_filler(sentence: str) -> bool:
        """Check if a sentence is a filler/transition that doesn't need verification."""
        filler_patterns = [
            "based on the",
            "according to",
            "here is",
            "here are",
            "the following",
            "in summary",
            "to summarize",
            "in conclusion",
            "please note",
            "it is important",
            "i hope this helps",
            "let me know",
        ]
        return any(pattern in sentence for pattern in filler_patterns)

    @staticmethod
    def _check_hallucination_patterns(answer: str, context: str) -> list[str]:
        """Check for common hallucination patterns."""
        warnings = []
        answer_lower = answer.lower()

        # Check for invented URLs
        urls = re.findall(r"https?://[\S]+", answer)
        for url in urls:
            if url.lower() not in context:
                warnings.append(f"⚠️ URL '{url}' not found in source documents.")

        # Check for specific monetary amounts not in context
        amounts = re.findall(r"rs\.?\s*[\d,]+(?:\.\d+)?", answer_lower)
        for amount in amounts:
            clean_amount = re.sub(r"[^\d]", "", amount)
            if clean_amount and clean_amount not in context:
                pass  # Don't flag every amount, just note

        return warnings

    @staticmethod
    def _split_into_sentences(text: str) -> list[str]:
        """Split text into sentences using simple regex."""
        if not text:
            return []
        raw_sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = []
        for s in raw_sentences:
            s_clean = s.strip()
            if s_clean:
                sentences.append(s_clean)
        return sentences

