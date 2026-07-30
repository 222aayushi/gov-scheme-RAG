"""
Pre-download HuggingFace models for offline deployment.
Downloads and caches embedding and reranker models during the build phase.
"""

import os
import sys
import logging

# Ensure online mode during model download step
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("download_models")

from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer, CrossEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMBEDDING_MODEL, CROSS_ENCODER_MODEL


def download_huggingface_models():
    """Download and cache HuggingFace embedding and reranker models."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"

    logger.info("=" * 60)
    logger.info("  HuggingFace Model Pre-Download Step")
    logger.info("=" * 60)

    # 1. Download Embedding Model
    logger.info(f"[1/2] Pre-downloading embedding model: '{EMBEDDING_MODEL}'...")
    try:
        AutoTokenizer.from_pretrained(EMBEDDING_MODEL, local_files_only=False)
        AutoModel.from_pretrained(EMBEDDING_MODEL, local_files_only=False)
        try:
            SentenceTransformer(EMBEDDING_MODEL, local_files_only=False)
        except TypeError:
            SentenceTransformer(EMBEDDING_MODEL)
        logger.info(f"  ✓ Embedding model '{EMBEDDING_MODEL}' successfully cached.")
    except Exception as e:
        logger.error(f"Failed to download embedding model '{EMBEDDING_MODEL}': {e}")
        sys.exit(1)

    # 2. Download Reranker Model
    logger.info(f"[2/2] Pre-downloading reranker model: '{CROSS_ENCODER_MODEL}'...")
    try:
        AutoTokenizer.from_pretrained(CROSS_ENCODER_MODEL, local_files_only=False)
        AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER_MODEL, local_files_only=False)
        try:
            CrossEncoder(CROSS_ENCODER_MODEL, local_files_only=False)
        except TypeError:
            CrossEncoder(CROSS_ENCODER_MODEL)
        logger.info(f"  ✓ Reranker model '{CROSS_ENCODER_MODEL}' successfully cached.")
    except Exception as e:
        logger.error(f"Failed to download reranker model '{CROSS_ENCODER_MODEL}': {e}")
        sys.exit(1)


    logger.info("=" * 60)
    logger.info("  [OK] All HuggingFace models pre-downloaded and cached!")
    logger.info("=" * 60)


if __name__ == "__main__":
    download_huggingface_models()
