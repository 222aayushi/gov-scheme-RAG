# Project Brain — GovScheme AI (RAG & Recommendation Architecture)

This document is the authoritative single source of truth for **GovScheme AI**. It contains a complete blueprint of the codebase architecture, technical stack, execution pipelines, data schemas, API contracts, business logic algorithms, and maintenance guidelines.

---

## 1. Project Purpose
**GovScheme AI** is an enterprise-grade, privacy-first AI platform built to deliver factual, grounded information and personalized scheme recommendations for Indian Government schemes (covering both Central and State welfare programs, agricultural subsidies, credit, crop insurance, and social security).

### Goals
1. **Zero Hallucination RAG**: Provide precise, source-cited responses grounded strictly in indexed official datasets (`government_schemes.csv`, `updated_data.csv`, and official government PDFs).
2. **V6.6 Deterministic Farmer Recommender**: Rank and recommend relevant schemes for farmers using a multi-stage pipeline (*Normalize → Retrieve → Filter → Score → Rank → Validate → Explain → Cache*) without relying on LLMs for recommendations.
3. **Multilingual & Multimodal**: Support multilingual text and voice input/output across major Indian languages (English, Hindi, Marathi, Gujarati, Punjabi, Bengali, Tamil, Telugu, Kannada, Malayalam).

---

## 2. High-Level Architecture

```
                                  +---------------------------------------+
                                  |         Client Web UI (HTML/JS)       |
                                  |  (Text, Web Speech & WAV Fallback)   |
                                  +-------------------+-------------------+
                                                      |
                                       HTTP REST API Calls (JSON / FormData)
                                                      |
                                                      v
                                   +----------------------------------+
                                   |      Flask Server (app.py)       |
                                   +------------------+---------------+
                                                      |
                 +------------------------------------+------------------------------------+
                 |                                                                         |
                 v                                                                         v
  +------------------------------+                                          +------------------------------+
  |    RAG Conversation Engine   |                                          |   V6.6 Farmer Recommender    |
  +--------------+---------------+                                          +--------------+---------------+
                 |                                                                         |
  +--------------+---------------+                                          +--------------+---------------+
  | Query Understanding & Context |                                          | Attribute Inverted Index Search|
  | Language Detect & Translation|                                          | Domain & Group Hard Filters  |
  +--------------+---------------+                                          | Weighted Compatibility Score |
                 |                                          | Ranking & Explanation Payload|
                 v                                          +------------------------------+
  +------------------------------+
  |  Hybrid Retrieval System     |
  | (FAISS Vector + BM25 Lexical)|
  +--------------+---------------+
                 |
                 v
  +------------------------------+
  |   Cross-Encoder Reranker     |
  +--------------+---------------+
                 |
                 v
  +------------------------------+
  |    Ollama LLM (Llama 3)      |
  +--------------+---------------+
                 |
                 v
  +------------------------------+
  | Post-Processing Pipeline     |
  | (Confidence, Grounding,      |
  |  Source Verification)        |
  +------------------------------+
```

---

## 3. Folder Responsibilities

```
/Users/bhavyapatidar/Desktop/Internshala/
├── app.py                      # Main Flask Web Application, route handlers, pipeline assembly
├── config.py                   # Central configuration parameters, paths, model names, weights
├── requirements.txt            # Python dependencies and version specs
├── README.md                   # Setup guide and application introduction
│
├── core/                       # Core AI Engine & Pipeline Modules
│   ├── document_loader.py      # CSV and PDF ingestion, section chunking, metadata creation
│   ├── embeddings.py           # FAISS Vector Indexing & BAAI/bge-small-en-v1.5 embedding manager
│   ├── bm25_retriever.py       # BM25 okapi keyword indexer and retriever
│   ├── hybrid_retriever.py     # Reciprocal Rank Fusion (RRF) combining FAISS & BM25
│   ├── reranker.py             # Cross-Encoder (ms-marco-MiniLM-L-6-v2) candidate reranking
│   ├── context_builder.py      # Context window constructor with chunk deduplication
│   ├── llm.py                  # Ollama Llama 3 integration & template fallback engine
│   ├── recommender.py          # Deterministic V6.6 Farmer Recommendation Pipeline engine
│   ├── attribute_scorer.py      # Fine-grained attribute & ontology scoring helpers
│   └── conversation_context.py # Multi-turn state manager & reference/anaphora resolution
│
├── processing/                 # Query & Pre-processing Pipeline
│   ├── language_detector.py    # Multilingual detector (English, Hindi, Hinglish, Marathi, etc.)
│   ├── intent_recognizer.py    # Scheme query intent classifier (eligibility, benefits, etc.)
│   ├── query_reformulator.py   # Typo correction, expansion, and query normalization
│   ├── scheme_matcher.py       # RapidFuzz-based scheme title matcher & alias expander
│   ├── query_understanding.py  # LLM/rule-based intent parser & structured query extractor
│   └── category_handler.py     # General category & state coverage query handler
│
├── postprocessing/             # Validation & Safety Layer
│   ├── confidence_scorer.py    # Multi-signal confidence calculation (rerank, top match, agreement)
│   ├── hallucination_detector.py # Sentence-level context grounding & hallucination checker
│   └── source_verifier.py      # Citation formatter & source alignment verifier
│
├── data/                       # Ingested Knowledge Base Files
│   ├── csv/                    # Scheme datasets (government_schemes.csv, updated_data.csv)
│   └── pdfs/                   # Official scheme guidelines & document PDFs
│
├── indexes/                    # Pre-computed Artifacts & Vector Stores
│   ├── faiss.index             # Pre-built FAISS dense vector index
│   ├── chunks.pkl              # Chunk metadata registry
│   ├── bm25.pkl                # BM25 serialized index
│   └── scheme_registry.pkl     # Scheme name mapping registry
│
├── scripts/                    # Offline Indexing Tools
│   └── build_index.py          # Builds FAISS, BM25, and registry artifacts from dataset
│
├── static/                     # Frontend UI Static Assets
│   ├── css/style.css           # Modern glassmorphism UI styles & animations
│   └── js/chat.js              # Client UI logic, speech recognition, audio recorder, AJAX handlers
│
├── templates/                  # Frontend HTML Views
│   └── index.html              # Main single-page web app container
│
└── tests/                      # Pytest Automated Test Suite (59 Tests)
    ├── test_cache.py           # TTL/LRU cache behavior tests
    ├── test_candidate_retrieval.py # Recommender inverted index tests
    ├── test_confidence.py      # Post-processing confidence score tests
    ├── test_crop_ontology.py   # Crop group ontology mapping tests
    ├── test_diversity.py       # Result diversification tests
    ├── test_fallback.py        # Smart fallback tests
    ├── test_filters.py         # Hard exclusion filter tests (e.g. wheat exclusions)
    ├── test_goal_matching.py   # Farmer goal ontology matching tests
    ├── test_multi_turn.py      # Multi-turn context tests
    ├── test_payload.py         # Response schema validation tests
    ├── test_pipeline.py        # End-to-end RAG pipeline integration tests
    ├── test_profile.py        # Farmer profile normalization tests
    ├── test_scoring.py         # Attribute scoring tests
    └── test_translation.py     # Multilingual detection & translation tests
```

---

## 4. Technology Stack
* **Language**: Python 3.14+
* **Web Framework**: Flask 3.1.3
* **Vector Store**: FAISS (CPU) `faiss-cpu==1.14.3`
* **Embedding Model**: `BAAI/bge-small-en-v1.5` via `sentence-transformers==5.6.0`
* **Cross-Encoder Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
* **Keyword Search**: `rank-bm25==0.2.2`
* **Fuzzy Matching**: `RapidFuzz==3.14.5`
* **LLM Engine**: Ollama (Llama 3 local model) with template fallback
* **Text Processing**: PyMuPDF (`pymupdf==1.28.0`), `langchain-text-splitters==1.1.2`
* **Translation**: `deep-translator==1.11.4`, `langdetect==1.0.9`
* **Audio Processing**: PyAV (`av==18.0.0`), `SpeechRecognition==3.17.0`, `pydub==0.25.1`
* **Frontend**: HTML5, Vanilla CSS3 (Glassmorphism & animations), Vanilla JS (Web Speech API + MediaRecorder fallback)
* **Test Runner**: Pytest 9.1.1

---

## 5. Execution Flow

1. **Startup (`app.py`)**:
   - Sets offline environment flags: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`.
   - Initializes `EmbeddingManager`, loading pre-built FAISS index (`faiss.index`) and chunk metadata (`chunks.pkl`).
   - Initializes `BM25Retriever`, loading BM25 model (`bm25.pkl`).
   - Assembles `HybridRetriever` (combining FAISS + BM25 via Reciprocal Rank Fusion, $K=60$).
   - Loads `Reranker` (ms-marco-MiniLM-L-6-v2).
   - Initializes `LLMManager` and pings local Ollama service (`http://localhost:11434`).
   - Builds `SchemeMatcher` from `scheme_registry.pkl`.
   - Instantiates `FarmerRecommender` V6.6 engine, indexing schemes for fast inverted lookup.
   - Binds Flask routes and listens on `FLASK_HOST` (0.0.0.0), port `FLASK_PORT` (5001).

---

## 6. Request Lifecycle

### A. RAG Chat Query Flow (`POST /api/chat`)
1. **Language Detection**: Detects query language (e.g. Hindi, Hinglish, Marathi, English) using `LanguageDetector`.
2. **Translation & Query Reformulation**: If non-English, translates query to English via `safe_translate_text()`; corrects typos and expands abbreviations using `QueryReformulator`.
3. **Intent Recognition**: Identifies intent (e.g., `eligibility`, `benefits`, `application`, `official_website`) using `IntentRecognizer`.
4. **Scheme Matching & Multi-Turn Context**:
   - `SchemeMatcher` fuzzy-searches for mentioned scheme titles.
   - If user asks follow-up (e.g., "what are its benefits?"), `ConversationContextManager` resolves pronouns ("its") to the active scheme.
5. **Hybrid Candidate Retrieval**: `HybridRetriever` fetches Top-100 candidates from FAISS dense index and Top-100 candidates from BM25 sparse index, combining them using Reciprocal Rank Fusion (RRF).
6. **Cross-Encoder Reranking**: `Reranker` computes cross-encoder scores for the top candidates and selects the Top-5 most relevant chunks.
7. **Context Assembly & LLM Generation**:
   - `ContextBuilder` deduplicates overlapping text chunks.
   - `LLMManager` invokes Llama 3 via Ollama (or structured template response if Ollama is unavailable) using the strict `SYSTEM_PROMPT`.
8. **Post-Processing Validation**:
   - `ConfidenceScorer` calculates a composite confidence score ($0.0 - 1.0$).
   - `HallucinationDetector` verifies sentence-level grounding against context.
   - `SourceVerifier` validates and formats citation badges.
   - `deduplicate_sentences()` eliminates repeating sentences.
   - If requested in Hindi or regional language, translates final response back preserving scheme titles.

---

### B. Farmer Recommender Flow (`POST /api/recommendations`)
```
 Farmer Profile Input (JSON)
           │
           ▼
 1. Profile Normalization (_normalize_profile)
           │
           ▼
 2. Inverted Candidate Retrieval (_retrieve_candidates)
           │
           ▼
 3. Mandatory Hard Filters (_apply_hard_filters)
    • State Coverage Filter
    • Unrelated Domain Exclusion (Poultry, Spices, Medicinal for Wheat farmers)
    • Land Size & Income Eligibility
           │
           ▼
 4. Pure Profile Compatibility Scoring (_score_candidates)
    • Goal Match (30 pts)     • Crop Match (25 pts)
    • State Match (20 pts)    • Activity Match (20 pts)
    • Eligibility (15 pts)    • Land Size (10 pts)
    • Income (10 pts)         • Organic/Season/Gender (5 pts ea)
           │
           ▼
 5. Result Ranking & Diversification (_rank_candidates & _diversify_results)
    • Deterministic sort: (compatibility, quality_score, exact_state, exact_crop, scheme_name)
    • Limit max schemes per activity type (max 2)
           │
           ▼
 6. Payload Generation & Caching (_validate_payload & LRU/TTL Cache)
```

---

## 7. API Contracts

### 1. RAG Chat Endpoint
* **Endpoint**: `POST /api/chat`
* **Payload**:
```json
{
  "query": "What is PM Kisan scheme eligibility?",
  "language": "auto"
}
```
* **Response**:
```json
{
  "answer": "Under the Pradhan Mantri Kisan Samman Nidhi (PM-KISAN) scheme...",
  "confidence": {
    "score": 0.88,
    "level": "high",
    "explanation": "High reranker relevance and strong scheme agreement."
  },
  "sources": ["📄 PM Kisan Scheme Guidelines (Central)"],
  "metadata": {
    "detected_language": "en",
    "intent": "eligibility",
    "intent_confidence": 0.95,
    "model_used": "llama3",
    "chunks_retrieved": 100,
    "chunks_used": 3,
    "is_grounded": true,
    "grounding_score": 0.96,
    "processing_time_ms": 420
  }
}
```

### 2. Farmer Recommendation Endpoint
* **Endpoint**: `POST /api/recommendations`
* **Payload**:
```json
{
  "state": "Madhya Pradesh",
  "crop_type": "wheat",
  "land_size": 2.5,
  "annual_income": 120000,
  "farming_type": "organic",
  "goal": "credit"
}
```
* **Response**:
```json
{
  "status": "success",
  "metadata": {
    "engine_version": "6.6",
    "candidates_retrieved": 145,
    "scored": 42,
    "returned": 10,
    "is_fallback": false
  },
  "recommendations": [
    {
      "scheme_name": "Kisan Credit Card (KCC)",
      "compatibility_score": 92,
      "match_level": "High Match",
      "compatibility_breakdown": {
        "Goal": 30,
        "Crop": 25,
        "State": 20,
        "Eligibility": 15,
        "Activity": 0
      },
      "explanations": [
        "✓ Matches state coverage (Central / Madhya Pradesh)",
        "✓ Relevant for Wheat cultivation",
        "✓ Fulfills farmer goal of Credit"
      ]
    }
  ]
}
```

### 3. Voice Audio Transcription Endpoint
* **Endpoint**: `POST /api/transcribe`
* **Payload**: `FormData` containing file `audio` (`.webm` or `.wav`) and string `language`.
* **Response**:
```json
{
  "status": "success",
  "transcript": "What is PM Kisan eligibility",
  "language": "en-IN"
}
```

---

## 8. Configuration & Environment Variables

### Key `config.py` Variables
| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `EMBEDDING_MODEL` | `"BAAI/bge-small-en-v1.5"` | HuggingFace embedding model ID |
| `CROSS_ENCODER_MODEL` | `"cross-encoder/ms-marco-MiniLM-L-6-v2"` | Cross-encoder reranker model ID |
| `OLLAMA_BASE_URL` | `"http://localhost:11434"` | Ollama LLM endpoint URL |
| `OLLAMA_MODEL` | `"llama3"` | Target Ollama model name |
| `CHUNK_SIZE` | `800` | Paragraph chunk token size |
| `CHUNK_OVERLAP` | `80` | Overlap window size |
| `FAISS_TOP_K` | `100` | Candidates from dense vector search |
| `BM25_TOP_K` | `100` | Candidates from lexical BM25 search |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `RERANK_TOP_K` | `5` | Final reranked chunks for context |
| `FLASK_HOST` | `"0.0.0.0"` | Web server host binding |
| `FLASK_PORT` | `5001` | Web server listening port |

### Environment Variables
* `HF_HUB_OFFLINE=1`: Enforces HuggingFace model loading from local disk cache.
* `TRANSFORMERS_OFFLINE=1`: Prevents network calls during Transformer model initialization.

---

## 9. Key Algorithms & Business Logic

1. **Reciprocal Rank Fusion (RRF)**:
   $$RRF\_Score(d) = \frac{1}{60 + r_{FAISS}(d)} + \frac{1}{60 + r_{BM25}(d)}$$
2. **Domain & Crop Exclusion Hard Filters**:
   When `crop_type = wheat`, the recommendation pipeline hard-excludes non-relevant domains (such as Poultry, Sericulture, Spices, Medicinal Plants, Fruits/Vegetables) unless explicitly specified in the farmer profile.
3. **Multi-Turn Context Expiration**:
   Session context expires after 10 minutes or when user switches to a completely different scheme category.

---

## 10. Common Developer Commands

```bash
# Activate virtual environment
source .venv/bin/activate

# Build search indexes (FAISS & BM25) from data/
python scripts/build_index.py

# Launch Flask Web Server
python app.py

# Run complete pytest test suite (59 test cases)
pytest tests/ -v
```

---

## 11. Maintenance & Safety Guidelines
* **Do Not Modify Index Formats Directly**: Whenever updating datasets in `data/csv/` or `data/pdfs/`, always re-run `python scripts/build_index.py` to regenerate `indexes/*.pkl` and `indexes/*.index`.
* **Deterministic Recommender Independence**: The recommendation engine (`FarmerRecommender` in `core/recommender.py`) must remain 100% independent of LLM generation. Do not inject LLM calls into the recommendation scoring pipeline.
* **Verification Mandatory**: Always verify code edits by executing `pytest tests/ -v`.
