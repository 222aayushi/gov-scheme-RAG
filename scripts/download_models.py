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
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

try:
    import huggingface_hub.constants
    huggingface_hub.constants.HF_HUB_OFFLINE = False
except Exception:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("download_models")


from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer, CrossEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    EMBEDDING_MODEL, CROSS_ENCODER_MODEL,
    EMBEDDING_MODEL_DIR, CROSS_ENCODER_MODEL_DIR, MODELS_DIR
)


def download_huggingface_models():
    """Download and save HuggingFace embedding and reranker models locally."""
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"

    logger.info("=" * 60)
    logger.info("  HuggingFace Model Pre-Download & Local Save Step")
    logger.info("=" * 60)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Download & Save Embedding Model
    logger.info(f"[1/2] Pre-downloading embedding model: '{EMBEDDING_MODEL}'...")
    try:
        AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
        AutoModel.from_pretrained(EMBEDDING_MODEL)
        model = SentenceTransformer(EMBEDDING_MODEL)
        model.save(str(EMBEDDING_MODEL_DIR))
        logger.info(f"  ✓ Embedding model '{EMBEDDING_MODEL}' successfully saved to '{EMBEDDING_MODEL_DIR}'.")
    except Exception as e:
        logger.error(f"Failed to download embedding model '{EMBEDDING_MODEL}': {e}")
        sys.exit(1)

    # 2. Download & Save Reranker Model
    logger.info(f"[2/2] Pre-downloading reranker model: '{CROSS_ENCODER_MODEL}'...")
    try:
        AutoTokenizer.from_pretrained(CROSS_ENCODER_MODEL)
        AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER_MODEL)
        reranker = CrossEncoder(CROSS_ENCODER_MODEL)
        reranker.save(str(CROSS_ENCODER_MODEL_DIR))
        logger.info(f"  ✓ Reranker model '{CROSS_ENCODER_MODEL}' successfully saved to '{CROSS_ENCODER_MODEL_DIR}'.")
    except Exception as e:
        logger.error(f"Failed to download reranker model '{CROSS_ENCODER_MODEL}': {e}")
        sys.exit(1)



    logger.info("=" * 60)
    logger.info("  [OK] All HuggingFace models pre-downloaded and cached!")
    logger.info("=" * 60)


if __name__ == "__main__":
    download_huggingface_models()
