"""
Cross-Encoder Reranker Module
Uses MS MARCO MiniLM cross-encoder to rerank candidate chunks
for maximum relevance precision before context assembly.
"""

import os
import sys
import logging

from sentence_transformers import CrossEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CROSS_ENCODER_MODEL, RERANK_TOP_K
from core.attribute_scorer import calculate_attribute_match_score

logger = logging.getLogger(__name__)

# Shared global cross-encoder instance cache
_SHARED_CROSS_ENCODER = None


def get_shared_cross_encoder():
    """Retrieve or initialize shared CrossEncoder model instance (Singleton)."""
    global _SHARED_CROSS_ENCODER
    if _SHARED_CROSS_ENCODER is None:
        import torch
        device = "cpu"
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        is_offline = os.getenv("HF_HUB_OFFLINE", "0") == "1" or os.getenv("TRANSFORMERS_OFFLINE", "0") == "1"
        logger.info(f"Loading cross-encoder '{CROSS_ENCODER_MODEL}' on device: {device} (offline={is_offline})")
        if is_offline:
            try:
                _SHARED_CROSS_ENCODER = CrossEncoder(
                    CROSS_ENCODER_MODEL, device=device, local_files_only=True
                )
            except TypeError:
                _SHARED_CROSS_ENCODER = CrossEncoder(
                    CROSS_ENCODER_MODEL, device=device, model_kwargs={"local_files_only": True}
                )
        else:
            _SHARED_CROSS_ENCODER = CrossEncoder(CROSS_ENCODER_MODEL, device=device)
    return _SHARED_CROSS_ENCODER





class Reranker:
    """
    Cross-encoder based reranker using MS MARCO MiniLM.
    Processes (query, document) pairs for fine-grained relevance scoring.
    """

    def __init__(self):
        self.model = get_shared_cross_encoder()


    def rerank(self, query: str, candidates: list[dict], top_k: int = None) -> list[dict]:
        """
        Rerank candidate chunks using the cross-encoder.

        Args:
            query:      The user's query string.
            candidates: List of dicts from the hybrid retriever, each containing
                        a "chunk" key with a DocumentChunk.
            top_k:      Number of top results to return after reranking.

        Returns:
            Reranked list of candidate dicts, sorted by cross-encoder score.
        """
        if top_k is None:
            top_k = RERANK_TOP_K

        if not candidates:
            return []

        # Prepare (query, document) pairs for cross-encoder
        pairs = [(query, candidate["chunk"].text) for candidate in candidates]

        # Score all pairs
        scores = self.model.predict(pairs)

        # Attach cross-encoder scores to candidates with attribute-aware boosts
        for candidate, score in zip(candidates, scores):
            boost = calculate_attribute_match_score(candidate["chunk"].text, query)
            # Additive boost to rerank_score
            candidate["rerank_score"] = float(score) + 5.0 * boost

        # Sort by reranker score descending
        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)

        # Return top-K
        top_results = reranked[:top_k]

        # Update ranks
        for i, result in enumerate(top_results):
            result["final_rank"] = i + 1

        return top_results
