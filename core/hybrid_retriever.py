"""
Hybrid Retriever Module
Combines FAISS (semantic) and BM25 (keyword) results using
Reciprocal Rank Fusion (RRF). Supports optional metadata filtering.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RRF_K, FAISS_TOP_K, BM25_TOP_K

from core.embeddings import EmbeddingManager
from core.bm25_retriever import BM25Retriever
from core.attribute_scorer import calculate_attribute_match_score


class HybridRetriever:
    """
    Hybrid retrieval combining dense (FAISS) and sparse (BM25) search
    with Reciprocal Rank Fusion for merging results.
    """

    def __init__(self, embedding_manager: EmbeddingManager, bm25_retriever: BM25Retriever):
        self.embedding_manager = embedding_manager
        self.bm25_retriever = bm25_retriever

    def search(
        self,
        query: str,
        faiss_top_k: int = None,
        bm25_top_k: int = None,
        metadata_filter: dict = None,
    ) -> list[dict]:
        """
        Perform hybrid search combining FAISS and BM25 results via RRF.

        Args:
            query:           The search query string.
            faiss_top_k:     Number of results from FAISS.
            bm25_top_k:      Number of results from BM25.
            metadata_filter: Optional dict of metadata fields to filter on.
                             e.g. {"category": "Healthcare", "state": "All India"}

        Returns:
            List of dicts sorted by fused RRF score (descending).
        """
        faiss_top_k = faiss_top_k or FAISS_TOP_K
        bm25_top_k = bm25_top_k or BM25_TOP_K

        # If a metadata filter on scheme_name is present (exact match), retrieve all chunks of that scheme
        # to ensure 100% recall and prevent any details/benefits chunks from being truncated.
        if metadata_filter and "scheme_name" in metadata_filter:
            matched_val = metadata_filter["scheme_name"]
            matched_schemes = [matched_val] if isinstance(matched_val, str) else matched_val
            scheme_chunks = [
                chunk for chunk in self.embedding_manager.chunks
                if chunk.metadata.get("scheme_name") in matched_schemes
            ]
            # Prioritize updated_data.csv sections and filter out duplicate summary chunks from government_schemes.csv
            rich_sections = set(c.metadata.get("section") for c in scheme_chunks if c.metadata.get("source_file") == "updated_data.csv")
            if rich_sections:
                scheme_chunks = [
                    c for c in scheme_chunks
                    if c.metadata.get("source_file") != "government_schemes.csv" or c.metadata.get("section") not in rich_sections
                ]
            if scheme_chunks:
                # Wrap as candidates with rankings (cross-encoder will score and rank them correctly)
                results = []
                for i, chunk in enumerate(scheme_chunks):
                    results.append({
                        "chunk": chunk,
                        "rrf_score": 1.0 / (RRF_K + i),
                        "faiss_score": 1.0,
                        "bm25_score": 1.0,
                        "faiss_rank": i + 1,
                        "bm25_rank": i + 1,
                        "rank": i + 1,
                        "source": "exact_scheme_match"
                    })
                return results

        # If a metadata filter is present, search a larger pool of candidates first
        # to ensure we don't suffer from retrieval truncation during filtering.
        search_faiss_k = max(800, faiss_top_k) if metadata_filter else faiss_top_k
        search_bm25_k = max(800, bm25_top_k) if metadata_filter else bm25_top_k

        # 1. Get results from both retrievers
        faiss_results = self.embedding_manager.search(query, top_k=search_faiss_k)
        bm25_results = self.bm25_retriever.search(query, top_k=search_bm25_k)

        # 2. Apply metadata filtering if specified
        if metadata_filter:
            faiss_results = self._filter_by_metadata(faiss_results, metadata_filter)[:faiss_top_k]
            bm25_results = self._filter_by_metadata(bm25_results, metadata_filter)[:bm25_top_k]

        # 3. Fuse results using RRF
        fused = self._reciprocal_rank_fusion(faiss_results, bm25_results, query=query)

        return fused

    def _reciprocal_rank_fusion(
        self,
        faiss_results: list[dict],
        bm25_results: list[dict],
        query: str = "",
    ) -> list[dict]:
        """
        Merge results from two retrievers using Reciprocal Rank Fusion.

        RRF score(d) = Σ  1 / (k + rank_i(d))
        where k = RRF_K (default 60) and rank_i is the rank in retriever i.
        """
        # Map chunk text → aggregated data
        # Use chunk text as key for deduplication
        doc_scores = {}

        for result in faiss_results:
            key = result["chunk"].text
            if key not in doc_scores:
                doc_scores[key] = {
                    "chunk": result["chunk"],
                    "rrf_score": 0.0,
                    "faiss_score": 0.0,
                    "bm25_score": 0.0,
                    "faiss_rank": None,
                    "bm25_rank": None,
                }
            doc_scores[key]["rrf_score"] += 1.0 / (RRF_K + result["rank"])
            doc_scores[key]["faiss_score"] = result["score"]
            doc_scores[key]["faiss_rank"] = result["rank"]

        for result in bm25_results:
            key = result["chunk"].text
            if key not in doc_scores:
                doc_scores[key] = {
                    "chunk": result["chunk"],
                    "rrf_score": 0.0,
                    "faiss_score": 0.0,
                    "bm25_score": 0.0,
                    "faiss_rank": None,
                    "bm25_rank": None,
                }
            doc_scores[key]["rrf_score"] += 1.0 / (RRF_K + result["rank"])
            doc_scores[key]["bm25_score"] = result["score"]
            doc_scores[key]["bm25_rank"] = result["rank"]

        # Apply attribute-aware scoring boost to RRF scores
        if query:
            for key, result in doc_scores.items():
                boost = calculate_attribute_match_score(result["chunk"].text, query)
                if boost > 0.0:
                    result["rrf_score"] *= (1.0 + boost)

        # Sort by RRF score descending
        fused_results = sorted(
            doc_scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )

        # Add final rank
        for i, result in enumerate(fused_results):
            result["rank"] = i + 1
            result["source"] = "hybrid"

        return fused_results

    @staticmethod
    def _filter_by_metadata(results: list[dict], metadata_filter: dict) -> list[dict]:
        """
        Filter retrieval results by metadata fields.
        Only keeps results where ALL specified metadata fields match.
        """
        filtered = []
        for result in results:
            chunk_meta = result["chunk"].metadata
            match = True
            for key, value in metadata_filter.items():
                if key in chunk_meta:
                    # If the filter value is a list of scheme names, check if any matches
                    val_list = [value] if isinstance(value, str) else value
                    matched_any = False
                    for val in val_list:
                        if val.lower() in str(chunk_meta[key]).lower():
                            matched_any = True
                            break
                    if not matched_any:
                        match = False
                        break
            if match:
                filtered.append(result)
        return filtered

