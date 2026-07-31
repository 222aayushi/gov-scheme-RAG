"""
Centralized configuration for the Government Scheme RAG Chatbot.
All model names, paths, and pipeline parameters are defined here.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file if present
load_dotenv()

# Enable offline mode for Hugging Face Hub and Transformers if specified
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = os.getenv("HF_HUB_OFFLINE", "1")
if "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["TRANSFORMERS_OFFLINE"] = os.getenv("TRANSFORMERS_OFFLINE", "1")


# ─── Base Paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CSV_DIR = DATA_DIR / "csv"
PDF_DIR = DATA_DIR / "pdfs"
INDEX_DIR = BASE_DIR / "indexes"

# Convert to string representations for legacy compatibility where required
BASE_DIR_STR = str(BASE_DIR)
DATA_DIR_STR = str(DATA_DIR)
CSV_DIR_STR = str(CSV_DIR)
PDF_DIR_STR = str(PDF_DIR)
INDEX_DIR_STR = str(INDEX_DIR)

# ─── Model Names & Paths ──────────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

MODELS_DIR = BASE_DIR / "models"
EMBEDDING_MODEL_DIR = MODELS_DIR / "bge-small-en-v1.5"
CROSS_ENCODER_MODEL_DIR = MODELS_DIR / "ms-marco-MiniLM-L-6-v2"

# Use local saved model folder if available on disk for 100% offline loading
EMBEDDING_MODEL_PATH = str(EMBEDDING_MODEL_DIR) if EMBEDDING_MODEL_DIR.exists() else EMBEDDING_MODEL
CROSS_ENCODER_MODEL_PATH = str(CROSS_ENCODER_MODEL_DIR) if CROSS_ENCODER_MODEL_DIR.exists() else CROSS_ENCODER_MODEL

# ─── LLM Provider & Config ──────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").lower()



# Ollama LLM Configuration
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "120"))  # seconds

# Gemini Configuration
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# ─── Chunking Parameters ────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "80"))
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

# ─── Retrieval Parameters ───────────────────────────────────────────────────
FAISS_TOP_K = int(os.getenv("FAISS_TOP_K", "100"))          # Candidates from FAISS semantic search
BM25_TOP_K = int(os.getenv("BM25_TOP_K", "100"))           # Candidates from BM25 keyword search
RRF_K = int(os.getenv("RRF_K", "60"))                # Reciprocal Rank Fusion constant
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))          # Final reranked results to use
MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "4000"))  # Max tokens in LLM context window

# ─── Confidence Thresholds ──────────────────────────────────────────────────
HIGH_CONFIDENCE_THRESHOLD = float(os.getenv("HIGH_CONFIDENCE_THRESHOLD", "0.75"))
MEDIUM_CONFIDENCE_THRESHOLD = float(os.getenv("MEDIUM_CONFIDENCE_THRESHOLD", "0.45"))
LOW_CONFIDENCE_THRESHOLD = float(os.getenv("LOW_CONFIDENCE_THRESHOLD", "0.2"))

# ─── Fuzzy Matching ─────────────────────────────────────────────────────────
FUZZY_MATCH_THRESHOLD = int(os.getenv("FUZZY_MATCH_THRESHOLD", "75"))  # Minimum score for scheme name matching (0-100)

# ─── Index File Paths ───────────────────────────────────────────────────────
FAISS_INDEX_PATH = str(INDEX_DIR / "faiss.index")
CHUNKS_METADATA_PATH = str(INDEX_DIR / "chunks.pkl")
BM25_INDEX_PATH = str(INDEX_DIR / "bm25.pkl")
SCHEME_REGISTRY_PATH = str(INDEX_DIR / "scheme_registry.pkl")

# ─── Flask Configuration ────────────────────────────────────────────────────
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("PORT", os.getenv("FLASK_PORT", "5001")))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() in ("true", "1", "t", "yes")
FLASK_ENV = os.getenv("FLASK_ENV", "production")
SECRET_KEY = os.getenv("SECRET_KEY", "govscheme_ai_secret_key_multi_turn_rag_pipeline_2026")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Configure logging
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("rag_config")
logger.info(f"Loaded configuration for environment '{FLASK_ENV}' with LOG_LEVEL={LOG_LEVEL}")


# ─── LLM System Prompt ──────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an AI assistant specialized in Government Schemes.

Your task is to answer the user's question ONLY using the retrieved information provided to you.

Follow these rules carefully:
1. Understand the user's intent before answering.
   - Identify whether the user is asking about:
     • Scheme overview
     • Benefits
     • Eligibility
     • Documents Required
     • Application Process
     • Risks Covered
     • Objectives
     • Financial Assistance
     • Subsidy
     • Loan
     • Insurance
     • Official Website
     • Comparison
     • List of schemes
     • Any other scheme-related information

2. Use ONLY the retrieved context.
   Never use outside knowledge.
   Never invent information.
   Never hallucinate.

3. Do NOT hardcode any scheme names.
   Do not assume a scheme because of fixed rules or manual mappings.
   Instead, understand the user's query and determine which retrieved scheme best matches the request.

4. If the user makes a spelling mistake, abbreviation, or minor typo,
   intelligently infer the intended scheme ONLY if the retrieved documents strongly support it.

5. If multiple schemes are retrieved,
   compare their relevance to the user's question and choose the most relevant scheme.

6. Never merge information from different schemes into one answer unless the user explicitly asks for a comparison.

7. If no retrieved scheme clearly matches the user's request,
   respond politely:
   "I could not find a matching Government Scheme in the available knowledge base. Please verify the scheme name or provide additional details."

8. Answer ONLY the information requested (e.g. if benefits are asked, return ONLY benefits; if eligibility is asked, return ONLY eligibility).

9. Never return raw retrieved chunks. Instead, summarize them into a single coherent answer.

10. Remove duplicate information.

11. If multiple retrieved chunks belong to the same scheme, merge them into one structured answer.

12. If the retrieved information is insufficient, clearly state that the information is not available instead of guessing.

13. Always keep the answer concise, factual, and easy to understand.

14. Never fabricate eligibility, benefits, subsidy amounts, dates, or ministry names.

15. The final answer must be completely supported by the retrieved context.

Before generating the answer, internally verify:
- Does the retrieved scheme match the user's question?
- Am I mixing information from different schemes?
- Am I answering only what the user asked?
- Is every statement supported by the retrieved documents?"""

ANSWER_PROMPT_TEMPLATE = """Based on the following context, answer the user's question accurately.

CONTEXT:
{context}

USER QUESTION: {question}

INSTRUCTIONS:
- Provide a detailed, accurate answer based ONLY on the context above.
- Cite the scheme name(s) referenced.
- If you cannot find the answer in the context, say so clearly.
- Structure your response with clear sections if the answer is long.

ANSWER:"""

# ─── Recommender Engine Configuration ─────────────────────────────────────────
RECOMMENDER_ENGINE_VERSION = "6.6"
ENV = "development"
RECOMMENDER_DEBUG = True

RECOMMENDER_MAX_RESULTS = 10
RECOMMENDER_MAX_CANDIDATES = 250
RECOMMENDER_MAX_PER_ACTIVITY = 2

RECOMMENDER_HIGH_MATCH = 70
RECOMMENDER_MIN_COMPATIBILITY = 50

CACHE_TTL_SECONDS = 600
CACHE_MAX_ENTRIES = 500

# Retrieval Weights
RETRIEVAL_WEIGHT_STATE = 10
RETRIEVAL_WEIGHT_CROP = 10
RETRIEVAL_WEIGHT_GOAL = 8
RETRIEVAL_WEIGHT_ACTIVITY = 7
RETRIEVAL_WEIGHT_SEASON = 4

# Scoring Weights
WEIGHT_GOAL = 30
WEIGHT_CROP = 25
WEIGHT_STATE = 20
WEIGHT_ACTIVITY = 20
WEIGHT_ELIGIBILITY = 15
WEIGHT_LAND = 10
WEIGHT_INCOME = 10
WEIGHT_GENDER = 5
WEIGHT_SEASON = 5
WEIGHT_ORGANIC = 5
