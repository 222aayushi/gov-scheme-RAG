"""
BM25 Retriever Module
Provides keyword-based sparse retrieval using BM25Okapi from rank_bm25.
Complements FAISS semantic search for hybrid retrieval.
"""

import os
import re
import pickle
import logging
from pathlib import Path

from rank_bm25 import BM25Okapi

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BM25_INDEX_PATH, INDEX_DIR, BM25_TOP_K

logger = logging.getLogger(__name__)

# Common English stop words to filter out during tokenization
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "and", "but", "or", "nor", "not", "so", "yet", "both", "either",
    "neither", "each", "every", "all", "any", "few", "more", "most",
    "other", "some", "such", "no", "only", "own", "same", "than",
    "too", "very", "just", "because", "as", "until", "while", "of",
    "at", "by", "for", "with", "about", "against", "between", "through",
    "during", "before", "after", "above", "below", "to", "from", "up",
    "down", "in", "out", "on", "off", "over", "under", "again", "further",
    "then", "once", "here", "there", "when", "where", "why", "how",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "i", "me", "my", "myself", "we", "our", "ours", "you", "your",
    "he", "him", "his", "she", "her", "it", "its", "they", "them",
}


class BM25Retriever:
    """
    BM25-based keyword retriever for sparse lexical matching.
    Good at finding exact keyword matches that semantic search may miss.
    """

    def __init__(self, load_existing=True):
        self.bm25 = None
        self.chunks = []
        self.tokenized_corpus = []

        Path(INDEX_DIR).mkdir(parents=True, exist_ok=True)

        if load_existing and Path(BM25_INDEX_PATH).exists():
            self.load_index()

    # ── Tokenization ─────────────────────────────────────────────────────

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Tokenize text: lowercase, remove punctuation, filter stop words."""
        text = text.lower()
        # Keep alphanumeric and spaces
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        tokens = text.split()
        # Filter stop words and very short tokens
        tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
        return tokens

    # ── Index Building ───────────────────────────────────────────────────

    def build_index(self, chunks):
        """Build a BM25 index from a list of DocumentChunk objects."""
        self.chunks = chunks
        self.tokenized_corpus = [self.tokenize(chunk.text) for chunk in chunks]

        self.bm25 = BM25Okapi(self.tokenized_corpus)
        logger.info(f"BM25 index built: {len(self.tokenized_corpus)} documents")

    def save_index(self):
        """Persist the BM25 index and associated data to disk."""
        data = {
            "bm25": self.bm25,
            "chunks": self.chunks,
            "tokenized_corpus": self.tokenized_corpus,
        }
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"BM25 index saved to {BM25_INDEX_PATH}")

    def load_index(self):
        """Load a persisted BM25 index from disk."""
        if not Path(BM25_INDEX_PATH).exists():
            logger.warning("No BM25 index found on disk.")
            return False

        with open(BM25_INDEX_PATH, "rb") as f:
            data = pickle.load(f)

        self.bm25 = data["bm25"]
        self.chunks = data["chunks"]
        self.tokenized_corpus = data["tokenized_corpus"]

        logger.info(f"Loaded BM25 index: {len(self.chunks)} documents")
        return True

    # ── Search ───────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """
        Search the BM25 index for the top-K most relevant chunks.

        Returns:
            List of dicts: [{"chunk": DocumentChunk, "score": float, "rank": int}, ...]
        """
        if self.bm25 is None:
            logger.warning("BM25 index is not loaded.")
            return []

        if top_k is None:
            top_k = BM25_TOP_K

        tokenized_query = self.tokenize(query)
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        # Get top-K indices sorted by score descending
        top_indices = scores.argsort()[::-1][:top_k]

        results = []
        for rank, idx in enumerate(top_indices):
            if scores[idx] <= 0:
                continue
            results.append({
                "chunk": self.chunks[idx],
                "score": float(scores[idx]),
                "rank": rank + 1,
                "source": "bm25"
            })

        return results

