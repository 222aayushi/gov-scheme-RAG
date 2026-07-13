# Government Scheme RAG Chatbot

A production-quality AI-powered **Retrieval-Augmented Generation (RAG)** chatbot for Indian government schemes. Built with a **hybrid retrieval pipeline** combining semantic search (FAISS) and keyword search (BM25), cross-encoder reranking, multilingual support, and local LLM generation via Ollama.

---

## ✨ Features

| Feature | Status |
|---------|--------|
| 🔍 Hybrid Retrieval (FAISS + BM25) | ✅ |
| 🎯 Cross-Encoder Reranking (MS MARCO MiniLM) | ✅ |
| 🌐 Multilingual Support (English + Hindi) | ✅ |
| 🧠 Intent Recognition | ✅ |
| 📝 Query Reformulation & Abbreviation Expansion | ✅ |
| 🔗 Fuzzy Scheme Name Matching (RapidFuzz) | ✅ |
| 🤖 LLM Generation (Ollama Llama 3) | ✅ |
| ✅ Confidence Scoring | ✅ |
| ⚠️ Hallucination Detection | ✅ |
| 📋 Source Verification & Citations | ✅ |
| 🎨 Premium Dark Glassmorphism UI | ✅ |
| 📊 30+ Government Schemes Dataset | ✅ |
| 📄 PDF Document Support | ✅ |

---

## 🏗️ Architecture

```
User Query → Language Detection → Intent Recognition → Query Reformulation
     ↓
Hybrid Retrieval (FAISS Semantic + BM25 Keyword → RRF Fusion)
     ↓
Cross-Encoder Reranking (MS MARCO MiniLM)
     ↓
Context Builder → LLM Generation (Ollama Llama 3)
     ↓
Post-Processing (Confidence Scoring + Hallucination Detection + Source Verification)
     ↓
Response with Sources + Confidence Badge
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Build Indexes (First Time Only)

```bash
python scripts/build_index.py
```

This loads the CSV dataset, creates FAISS embeddings and BM25 index.

### 3. (Optional) Start Ollama for LLM

```bash
# Install Ollama from https://ollama.com
ollama pull llama3
ollama serve
```

> If Ollama is not running, the chatbot will use a template-based fallback that still provides accurate answers from retrieved documents.

### 4. Start the Flask Server

```bash
python app.py
```

Visit **http://localhost:5000** in your browser.

---

## 📁 Project Structure

```
├── app.py                          # Flask application entry point
├── config.py                       # Centralized configuration
├── requirements.txt                # Python dependencies
│
├── core/                           # Core RAG pipeline
│   ├── document_loader.py          # PDF & CSV ingestion + chunking
│   ├── embeddings.py               # FAISS index (BAAI/bge-small-en-v1.5)
│   ├── bm25_retriever.py           # BM25 keyword retriever
│   ├── hybrid_retriever.py         # RRF fusion
│   ├── reranker.py                 # Cross-encoder reranking
│   ├── context_builder.py          # Prompt context assembly
│   └── llm.py                      # Ollama LLM interface
│
├── processing/                     # Query processing
│   ├── language_detector.py        # Hindi/English detection
│   ├── intent_recognizer.py        # Intent classification
│   ├── query_reformulator.py       # Query expansion
│   └── scheme_matcher.py           # Fuzzy scheme matching
│
├── postprocessing/                 # Response post-processing
│   ├── confidence_scorer.py        # Multi-signal confidence
│   ├── hallucination_detector.py   # Grounding verification
│   └── source_verifier.py          # Source citations
│
├── data/                           # Knowledge base
│   ├── csv/government_schemes.csv  # 30+ scheme dataset
│   └── pdfs/                       # PDF documents
│
├── templates/index.html            # Chat UI
├── static/css/style.css            # Premium dark theme
├── static/js/chat.js               # Chat logic
│
├── scripts/build_index.py          # Index builder
├── indexes/                        # Persisted indexes
└── tests/test_pipeline.py          # Test suite
```

---

## 🧪 Running Tests

```bash
python -m pytest tests/test_pipeline.py -v
```

---

## 🔧 Configuration

All settings are in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence embedding model |
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `OLLAMA_MODEL` | `llama3` | Local LLM model |
| `CHUNK_SIZE` | `500` | Characters per chunk |
| `FAISS_TOP_K` | `20` | FAISS retrieval candidates |
| `BM25_TOP_K` | `20` | BM25 retrieval candidates |
| `RERANK_TOP_K` | `5` | Final reranked results |
| `RRF_K` | `60` | RRF fusion constant |

---

## 📊 Tech Stack

- **Backend:** Python, Flask
- **Embeddings:** BAAI/bge-small-en-v1.5 (Sentence Transformers)
- **Vector Store:** FAISS (faiss-cpu)
- **Keyword Search:** BM25 (rank_bm25)
- **Reranking:** MS MARCO MiniLM (Cross-Encoder)
- **LLM:** Llama 3 via Ollama
- **Fuzzy Matching:** RapidFuzz
- **PDF Processing:** PyMuPDF (fitz)
- **Data Processing:** Pandas, NumPy
- **Text Splitting:** LangChain Text Splitters
- **Language Detection:** langdetect

---

## 📝 Adding Your Own Data

### CSV Files
Place CSV files in `data/csv/` with these columns:
- `scheme_name`, `ministry`, `description`, `eligibility`, `benefits`, `category`, `state`, `url`

### PDF Files
Place PDF files in `data/pdfs/`. The system extracts text page-by-page.

After adding data, rebuild indexes:
```bash
python scripts/build_index.py
```

---

## 📜 License

This project is for educational and research purposes.
