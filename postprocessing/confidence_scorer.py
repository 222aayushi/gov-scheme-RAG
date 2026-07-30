"""
Confidence Scorer Module
Multi-signal confidence scoring combining retrieval scores,
reranker scores, source agreement, and query-answer relevance.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import HIGH_CONFIDENCE_THRESHOLD, MEDIUM_CONFIDENCE_THRESHOLD


class ConfidenceScorer:
    """
    Computes a multi-signal confidence score for generated answers.

    Signals used:
    1. Average reranker score of top chunks
    2. Source agreement (do multiple chunks agree?)
    3. Top chunk score (how strong is the best match?)
    4. Score spread (are scores clustered or sparse?)
    """

    def __init__(self, embedding_manager=None):
        self.embedding_manager = embedding_manager

    def score(self, reranked_results: list[dict], answer: str = None, query: str = None) -> dict:
        """
        Compute confidence score for a response.

        Args:
            reranked_results: Reranked chunks with scores.
            answer:           The generated answer text (optional).
            query:            The original query (optional).

        Returns:
            Dict with:
                - "score": Numeric score (0-1).
                - "level": "high", "medium", or "low".
                - "signals": Dict of individual signal scores.
                - "explanation": Human-readable explanation.
        """
        if not reranked_results:
            return {
                "score": 0.0,
                "level": "low",
                "signals": {},
                "explanation": "No relevant documents were found.",
            }

        signals = {}

        # Signal 1: Average reranker score (normalized to 0-1)
        rerank_scores = [r.get("rerank_score", 0) for r in reranked_results]
        avg_rerank = np.mean(rerank_scores) if rerank_scores else 0
        # Cross-encoder scores can range from -10 to 10, normalize
        normalized_rerank = self._sigmoid(avg_rerank)
        signals["avg_rerank_score"] = normalized_rerank

        # Signal 2: Top chunk score
        top_score = max(rerank_scores) if rerank_scores else 0
        normalized_top = self._sigmoid(top_score)
        signals["top_chunk_score"] = normalized_top

        # Signal 3: Source agreement (how many unique schemes agree)
        scheme_names = [
            r["chunk"].metadata.get("scheme_name", "")
            for r in reranked_results
        ]
        unique_schemes = len(set(s for s in scheme_names if s))
        total_chunks = len(reranked_results)

        # Higher agreement = fewer unique sources for the same answer
        if total_chunks > 0:
            agreement = 1.0 - (unique_schemes - 1) / max(total_chunks, 1)
            agreement = max(0, min(1, agreement))
        else:
            agreement = 0
        signals["source_agreement"] = agreement

        # Signal 4: RRF score quality
        rrf_scores = [r.get("rrf_score", 0) for r in reranked_results]
        avg_rrf = np.mean(rrf_scores) if rrf_scores else 0
        # RRF scores are typically small (0.01-0.03), normalize
        normalized_rrf = min(avg_rrf * 30, 1.0)  # Scale up
        signals["rrf_quality"] = normalized_rrf

        # Signal 5: Query-answer embedding similarity (if embedding manager available)
        if self.embedding_manager and answer and query:
            try:
                query_emb = self.embedding_manager.encode_text(query)
                answer_emb = self.embedding_manager.encode_text(answer)
                similarity = float(np.dot(query_emb, answer_emb))
                signals["query_answer_similarity"] = max(0, min(1, similarity))
            except Exception:
                signals["query_answer_similarity"] = 0.5  # Neutral fallback

        # Signal 6: Field completeness of top scheme
        field_completeness = 0.0
        if scheme_names:
            top_scheme = scheme_names[0]
            # Gather unique sections retrieved for the top scheme
            top_sections = {
                r["chunk"].metadata.get("section", "Description")
                for r in reranked_results
                if r["chunk"].metadata.get("scheme_name") == top_scheme
            }
            core_fields = {"Description", "Benefits", "Eligibility", "Official Website", "Ministry", "Launched Year"}
            matched_fields = top_sections.intersection(core_fields)
            if core_fields:
                field_completeness = len(matched_fields) / len(core_fields)
        signals["field_completeness"] = field_completeness

        # Weighted combination of signals
        weights = {
            "avg_rerank_score": 0.25,
            "top_chunk_score": 0.20,
            "source_agreement": 0.15,
            "rrf_quality": 0.10,
            "query_answer_similarity": 0.15,
            "field_completeness": 0.15,
        }

        final_score = 0.0
        total_weight = 0.0
        for signal_name, weight in weights.items():
            if signal_name in signals:
                final_score += signals[signal_name] * weight
                total_weight += weight

        if total_weight > 0:
            final_score = final_score / total_weight
            
        # Boost confidence by 0.15 if the top 3 retrieved chunks are all from the same scheme
        if len(scheme_names) >= 1 and len(set(scheme_names[:3])) == 1 and scheme_names[0]:
            final_score += 0.15
            
        final_score = max(0, min(1, final_score))

        # Determine level
        if final_score >= HIGH_CONFIDENCE_THRESHOLD:
            level = "high"
            explanation = "High confidence: Strong retrieval matches with consistent source agreement."
        elif final_score >= MEDIUM_CONFIDENCE_THRESHOLD:
            level = "medium"
            explanation = "Medium confidence: Relevant information found, but some uncertainty remains."
        else:
            level = "low"
            explanation = "Low confidence: Limited relevant information found. Please verify from official sources."

        return {
            "score": round(final_score, 3),
            "level": level,
            "signals": {k: round(v, 3) for k, v in signals.items()},
            "explanation": explanation,
        }

    @staticmethod
    def _sigmoid(x, scale=1.0):
        """Sigmoid normalization for scores."""
        return 1.0 / (1.0 + np.exp(-x * scale))
