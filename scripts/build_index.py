"""
Index Builder Script
One-time script to build FAISS and BM25 indexes from the knowledge base.
Run this before starting the Flask application.

Usage:
    python scripts/build_index.py
"""

import os
import sys
import time
import io

# Force UTF-8 output on Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from core.document_loader import DocumentLoader
from core.embeddings import EmbeddingManager
from core.bm25_retriever import BM25Retriever
from processing.scheme_matcher import SchemeMatcher
from config import (
    INDEX_DIR, EMBEDDING_MODEL_DIR, CROSS_ENCODER_MODEL_DIR,
    FAISS_INDEX_PATH, BM25_INDEX_PATH, CHUNKS_METADATA_PATH, SCHEME_REGISTRY_PATH
)
from pathlib import Path


def build_indexes(force=False):
    """Build all indexes from the knowledge base."""
    start_time = time.time()

    print("=" * 60)
    print("  Government Scheme RAG - Index Builder")
    print("=" * 60)

    # Check if pre-built indexes already exist to save build time on Render
    indexes_exist = (
        Path(FAISS_INDEX_PATH).exists() and
        Path(BM25_INDEX_PATH).exists() and
        Path(CHUNKS_METADATA_PATH).exists() and
        Path(SCHEME_REGISTRY_PATH).exists()
    )

    if indexes_exist and not force and "--force" not in sys.argv:
        print("\n[OK] Pre-built indexes found in 'indexes/'. Skipping re-indexing.")
        print("     (To force rebuild indexes, run: python scripts/build_index.py --force)\n")
        return

    # Ensure model folders exist before index construction
    if not EMBEDDING_MODEL_DIR.exists() or not CROSS_ENCODER_MODEL_DIR.exists():
        print("\n[Pre-step] Model folders missing. Pre-downloading HuggingFace models...")
        from scripts.download_models import download_huggingface_models
        download_huggingface_models()

    # Ensure index directory exists
    os.makedirs(INDEX_DIR, exist_ok=True)


    # -- Step 1: Load documents
    print("\n[Step 1] Loading documents...")
    loader = DocumentLoader()

    chunks = loader.load_all()

    if not chunks:
        print("[ERROR] No documents found. Please add CSV/PDF files to the data/ directory.")
        sys.exit(1)

    # -- Step 2: Build FAISS index
    print("\n[Step 2] Building FAISS index...")
    emb_manager = EmbeddingManager(load_existing=False)
    emb_manager.build_index(chunks)
    emb_manager.save_index()

    # -- Step 3: Build BM25 index
    print("\n[Step 3] Building BM25 index...")
    bm25_retriever = BM25Retriever(load_existing=False)
    bm25_retriever.build_index(chunks)
    bm25_retriever.save_index()

    # -- Step 4: Build scheme registry
    print("\n[Step 4] Building scheme registry...")
    scheme_matcher = SchemeMatcher(load_existing=False)
    scheme_matcher.build_registry(loader.schemes_with_slugs)
    scheme_matcher.save_registry()

    # -- Summary
    elapsed = time.time() - start_time

    print("\n" + "=" * 60)
    print("  [OK] Index Building Complete!")
    print("=" * 60)
    print(f"  Total chunks indexed:   {len(chunks)}")
    print(f"  Unique schemes:         {len(loader.scheme_names)}")
    print(f"  FAISS vectors:          {emb_manager.index.ntotal}")
    print(f"  BM25 documents:         {len(bm25_retriever.tokenized_corpus)}")
    print(f"  Scheme aliases:         {len(scheme_matcher.scheme_aliases)}")
    print(f"  Time elapsed:           {elapsed:.1f}s")
    print(f"  Index directory:        {INDEX_DIR}")
    print("=" * 60)
    print("\n  You can now start the Flask app with: python app.py\n")


if __name__ == "__main__":
    build_indexes()
