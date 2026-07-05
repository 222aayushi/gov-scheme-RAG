# Trustful-RAG Framework for Farmers

A local, offline Retrieval-Augmented Generation (RAG) system for government welfare schemes with multilingual support, personalized recommendation, citation-backed responses, and hallucination reduction. Designed as a reliable assistant for Indian farmers.

---

## Architecture to File Mapping

### Fig. 1 — System Flow (Ingestion Pipeline)

| Architecture Box | File / Path | Purpose |
| :--- | :--- | :--- |
| **CSV/PDF Sources** | `data doc/` | Knowledge-base folder for PDFs, CSVs, JSON FAQs, and TXT files. |
| **Preprocessing (Clean & Format)** | [src/preprocessing.py](file:///Users/aayushikale/gov-scheme-RAG/src/preprocessing.py) | White-space collapsing, encoding normalization, and page filtering. |
| **Knowledge Base (Vector DB)** | [src/csv_loader.py](file:///Users/aayushikale/gov-scheme-RAG/src/csv_loader.py) and [src/document_loader.py](file:///Users/aayushikale/gov-scheme-RAG/src/document_loader.py) | Loads all PDF, CSV, JSON, and TXT documents with source metadata. |
| **Text Chunking (Chunk 1..N)** | [src/chunking.py](file:///Users/aayushikale/gov-scheme-RAG/src/chunking.py) | Splitting documents via `RecursiveCharacterTextSplitter` (~700 chars). |
| **Embedding Model** | [src/embeddings.py](file:///Users/aayushikale/gov-scheme-RAG/src/embeddings.py) | Encodes text chunks locally using the SBERT `all-MiniLM-L6-v2` model. |
| **Vector Store (Indexed Embeddings)** | [src/vector_store.py](file:///Users/aayushikale/gov-scheme-RAG/src/vector_store.py) | Saves and builds the FlatIP index to `scheme_index.faiss`. |
| **Pipeline Orchestrator** | [src/main.py](file:///Users/aayushikale/gov-scheme-RAG/src/main.py) | Entry point to rebuild index and run ingestion from scratch. |

### Fig. 2 — System Architecture (Runtime Query Pipeline)

| Architecture Box | File / Path | Purpose |
| :--- | :--- | :--- |
| **User Interface Input / Output** | `index.html`, [src/app.py](file:///Users/aayushikale/gov-scheme-RAG/src/app.py) | Handles web forms, API responses, and routes `/ask` and `/ask-voice`. |
| **Language Detection** | [src/query_processing.py](file:///Users/aayushikale/gov-scheme-RAG/src/query_processing.py) | Detects query language (`en`, `hi`, `mr`) offline via `langdetect`. |
| **Translation Layer** | [src/query_processing.py](file:///Users/aayushikale/gov-scheme-RAG/src/query_processing.py) | Translates query to English and back locally using the NLLB-200 model. |
| **Query Reformulation & Intent** | [src/query_processing.py](file:///Users/aayushikale/gov-scheme-RAG/src/query_processing.py) | Expands scheme abbreviations, maps synonyms, and classifies intent. |
| **Retriever (Similarity Search)** | [src/retrieval.py](file:///Users/aayushikale/gov-scheme-RAG/src/retrieval.py) | Runs FAISS similarity search and returns matched chunks + distances. |
| **LLM (Answer Generation)** | [src/llm_generator.py](file:///Users/aayushikale/gov-scheme-RAG/src/llm_generator.py) | Generates grounded response using local Ollama (Llama 3.2 3B). |
| **Personalization Engine** | [src/recommender.py](file:///Users/aayushikale/gov-scheme-RAG/src/recommender.py) | Crop-to-scheme personalization rules. |
| **Post Processing (Verification)** | [src/post_processing.py](file:///Users/aayushikale/gov-scheme-RAG/src/post_processing.py) | Computes sentence verification, hallucination, and citation mapping. |
| **Voice Processing (STT / TTS)** | [src/voice.py](file:///Users/aayushikale/gov-scheme-RAG/src/voice.py) | Audio transcribing (faster-whisper) and speech synthesis (pyttsx3). |

---

## Setup & Running Guide

### 1. Install Local LLM (Ollama)
1. Install **Ollama**:
   - **macOS**: `brew install ollama` (or download from [Ollama.com](https://ollama.com))
   - **Linux**: `curl -fsSL https://ollama.com/install.sh | sh`
   - **Windows**: Download installer from [Ollama.com](https://ollama.com)
2. Start the Ollama background service:
   - **macOS**: `brew services start ollama`
3. Pull the required Llama 3.2 3B model:
   ```bash
   ollama pull llama3.2:3b
   ```

### 2. Environment Setup & Ingesting Documents
1. Set up the Python virtual environment and install packages:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Build the FAISS database index from PDF guidelines, CSVs, JSON FAQs, and TXT files:
   ```bash
   python src/main.py
   ```
   This will output `chunks.pkl` and `scheme_index.faiss` in the root workspace.

### 3. Run Integration Tests
Verify all offline translation, language detection, QA generation, and voice modules locally:
```bash
python src/test_system.py
```

### 4. Launch the Web Application
1. Start the Flask application server:
   ```bash
   python src/app.py
   ```
   The backend will listen on `http://127.0.0.1:5001`.
2. Open the farmer dashboard UI in your browser:
   Open `http://127.0.0.1:5001/` to chat or test voice capabilities.
