"""
Embeddings & FAISS Index Module
Builds and manages the FAISS vector store using BAAI/bge-small-en-v1.5.
Supports index persistence and cosine similarity search.
"""

import os
import pickle
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    EMBEDDING_MODEL, FAISS_INDEX_PATH,
    CHUNKS_METADATA_PATH, INDEX_DIR, FAISS_TOP_K
)


class EmbeddingManager:
    """
    Manages BAAI/bge-small-en-v1.5 embeddings and FAISS index.
    Uses Inner Product (cosine similarity on normalized vectors).
    """

    def __init__(self, load_existing=True):
        import torch
        device = "cpu"
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        print(f"[INFO] Loading embedding model: {EMBEDDING_MODEL} on device: {device}")
        self.model = SentenceTransformer(EMBEDDING_MODEL, device=device)
        self.index = None
        self.chunks = []  # List of DocumentChunk objects

        os.makedirs(INDEX_DIR, exist_ok=True)

        if load_existing and os.path.exists(FAISS_INDEX_PATH):
            self.load_index()

    # ── Index Building ───────────────────────────────────────────────────

    def build_index(self, chunks):
        """
        Build a FAISS index from a list of DocumentChunk objects in memory-efficient steps.
        Uses normalized embeddings for cosine similarity via Inner Product.
        """
        self.chunks = chunks
        texts = [chunk.text for chunk in chunks]
        num_texts = len(texts)

        print(f"[INFO] Encoding {num_texts} chunks in memory-efficient sub-batches...")

        import gc
        import torch

        all_embeddings = []
        sub_batch_size = 2000

        for i in range(0, num_texts, sub_batch_size):
            sub_texts = texts[i:i + sub_batch_size]
            print(f"  → Processing sub-batch {i // sub_batch_size + 1}/{(num_texts - 1) // sub_batch_size + 1} ({len(sub_texts)} texts)...")

            sub_embeddings = self.model.encode(
                sub_texts,
                normalize_embeddings=True,
                show_progress_bar=False,
                batch_size=64
            )
            all_embeddings.append(sub_embeddings)

            # Free memory and clear cache to prevent memory footprint growth & swapping
            del sub_embeddings
            gc.collect()
            if self.model.device.type == "mps":
                torch.mps.empty_cache()
            elif self.model.device.type == "cuda":
                torch.cuda.empty_cache()

        # Combine all sub-batch embeddings
        embeddings = np.vstack(all_embeddings).astype("float32")
        dimension = embeddings.shape[1]

        # Build IndexFlatIP (Inner Product = cosine sim on normalized vecs)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        print(f"[INFO] FAISS index built: {self.index.ntotal} vectors, dim={dimension}")

    def save_index(self):
        """Persist the FAISS index and chunk metadata to disk."""
        faiss.write_index(self.index, FAISS_INDEX_PATH)

        with open(CHUNKS_METADATA_PATH, "wb") as f:
            pickle.dump(self.chunks, f)

        print(f"[INFO] Index saved to {FAISS_INDEX_PATH}")
        print(f"[INFO] Chunks metadata saved to {CHUNKS_METADATA_PATH}")

    def load_index(self):
        """Load a persisted FAISS index and chunk metadata from disk."""
        if not os.path.exists(FAISS_INDEX_PATH):
            print("[WARN] No FAISS index found on disk.")
            return False

        self.index = faiss.read_index(FAISS_INDEX_PATH)

        with open(CHUNKS_METADATA_PATH, "rb") as f:
            self.chunks = pickle.load(f)

        print(f"[INFO] Loaded FAISS index: {self.index.ntotal} vectors")
        print(f"[INFO] Loaded {len(self.chunks)} chunk metadata entries")
        return True

    # ── Search ───────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = None) -> list[dict]:
        """
        Search the FAISS index for the top-K most similar chunks.

        Returns:
            List of dicts: [{"chunk": DocumentChunk, "score": float, "rank": int}, ...]
        """
        if self.index is None or self.index.ntotal == 0:
            print("[WARN] FAISS index is empty or not loaded.")
            return []

        if top_k is None:
            top_k = FAISS_TOP_K

        # Encode query with normalization
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        )
        query_embedding = np.array(query_embedding, dtype="float32")

        # Search
        scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0 or idx >= len(self.chunks):
                continue
            results.append({
                "chunk": self.chunks[idx],
                "score": float(score),
                "rank": rank + 1,
                "source": "faiss"
            })

        return results

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single text string (for confidence scoring etc.)."""
        return self.model.encode([text], normalize_embeddings=True)[0]
