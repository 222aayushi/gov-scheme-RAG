# Trustful-RAG Framework for Farmers

A local, offline Retrieval-Augmented Generation (RAG) system for government welfare schemes with multilingual support, personalized recommendation, citation-backed responses, and hallucination reduction. Designed as a reliable assistant for Indian farmers.

---

## Architecture to File Mapping

### Ingestion Flow (Fig. 1 System Flow)
* **CSV/PDF Sources**: Ingests guidelines stored in the `data doc/` and `data/` directories.
* **Preprocessing (Clean & Format)**: Handled by `src/preprocessing.py` (whitespace compression, encoding normalization, empty page removal).
* **Text Chunking**: Handled by `src/chunking.py` (using `RecursiveCharacterTextSplitter` to yield ~700 char chunks with overlap, preserving metadata).
* **Embedding Model & Generate Embeddings**: Handled by `src/embeddings.py` (encodes using the offline model `all-MiniLM-L6-v2`).
* **Vector Store**: Handled by `src/vector_store.py` (generates and writes the `scheme_index.faiss` FlatIP index).
* **Ingestion Orchestration**: Handled by `src/main.py`.

### Runtime Query Pipeline (Fig. 2 System Architecture)
* **User Interface (Text/Voice Input & Output)**: Served by `index.html` (text interface) and Flask routes in `src/app.py`. Voice recording, transcription (faster-whisper), and text-to-speech synthesis (pyttsx3) are handled by `src/voice.py`.
* **Query Processing & Understanding**: Handled by `src/query_processing.py`:
  * *Language Detection*: Detects English, Hindi, and Marathi offline using `langdetect`.
  * *Intent Recognition*: Classifies queries into categories (benefits, eligibility, documents, recommendations, etc.).
  * *Query Reformulation*: Expands aliases, normalizes scheme names, and maps synonyms.
  * *Translation (Local Offline model)*: Lazily loads NLLB-200 (`distilled-600M`) via HF transformers pipeline to translate Hindi/Marathi to English, and translate LLM response back.
* **Retriever (Similarity Search)**: Handled by `src/retrieval.py` (searches FAISS index, retrieves top-k chunks with metadata).
* **LLM (Answer Generation)**: Handled by `src/llm_generator.py` (queries a local Ollama server running Llama 3.2 3B; includes a local MiniLM-based backup QA search if Ollama is offline).
* **Crop-to-Scheme Recommender**: Handled by `src/recommender.py` (personalization lookup by crop type).
* **Post Processing**: Handled by `src/post_processing.py`:
  * *Source Verification*: Re-embeds response sentences and checks similarity against retrieved context.
  * *Hallucination Check*: Evaluates the fraction of response sentences supported by retrieved chunks.
  * *Confidence Scoring*: Computes a weighted score of retrieval distances and hallucination validation.
  * *Citation Formatting*: Matches cited chunks to original PDF/CSV document page numbers or row IDs.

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
2. Build the FAISS database index from PDF guidelines and CSVs:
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
