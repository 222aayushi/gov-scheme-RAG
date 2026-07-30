# Government Scheme RAG Chatbot

A production-ready AI-powered **Retrieval-Augmented Generation (RAG)** chatbot for Indian government schemes. Built with a **hybrid retrieval pipeline** combining semantic search (FAISS) and keyword search (BM25), cross-encoder reranking, multi-LLM provider support (Ollama, Gemini, OpenAI), multilingual support, confidence scoring, hallucination detection, and a production-grade Flask WSGI setup configured for seamless Render and Docker deployment.

---

## ✨ Key Features

- **Hybrid Retrieval:** FAISS semantic search + BM25 keyword search fused via Reciprocal Rank Fusion (RRF).
- **Cross-Encoder Reranking:** Precision reranking using MS MARCO MiniLM cross-encoder.
- **Configurable LLM Providers:** Support for Ollama, Google Gemini, OpenAI, or deterministic template fallback.
- **Lazy Loading & Singletons:** Deep learning models loaded once globally for low memory consumption and high throughput.
- **Multilingual Support:** English, Hindi, Hinglish, and 14 Indic regional script headers.
- **Post-Processing Verification:** Multi-signal confidence scoring, hallucination detection, and source verification.
- **Production Server:** Configured with Gunicorn WSGI server, health endpoint `/health`, and structured logging.
- **Deploy Anywhere:** Ready for Render, Docker, or bare-metal Linux.

---

## 🏗️ Architecture

```
User Query → Language Detection → Intent Recognition → Query Reformulation
     ↓
Hybrid Retrieval (FAISS Semantic + BM25 Keyword → RRF Fusion)
     ↓
Cross-Encoder Reranking (MS MARCO MiniLM)
     ↓
Context Builder → LLM Generation (Ollama / Gemini / OpenAI / Fallback)
     ↓
Post-Processing (Confidence Scoring + Hallucination Detection + Source Verification)
     ↓
Structured Response with Citations + Confidence Badge
```

---

## ⚙️ Environment Variables

Copy `.env.example` to `.env` for local environment configuration:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|----------|---------|-------------|
| `FLASK_ENV` | `production` | Environment mode (`production` / `development`) |
| `FLASK_DEBUG` | `False` | Enable Flask debug mode (`True` / `False`) |
| `FLASK_HOST` | `0.0.0.0` | Host IP address binding |
| `PORT` / `FLASK_PORT` | `5001` | Server port |
| `SECRET_KEY` | *(generated)* | Flask session secret key |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `LLM_PROVIDER` | `gemini` | Choice of LLM backend (`gemini`, `ollama`, `openai`, `fallback`) |

| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama service URL |
| `OLLAMA_MODEL` | `llama3` | Ollama model name |
| `GEMINI_API_KEY` | `""` | Google Gemini API key (when `LLM_PROVIDER=gemini`) |
| `GEMINI_MODEL` | `gemini-1.5-flash` | Gemini model variant |
| `OPENAI_API_KEY` | `""` | OpenAI API key (when `LLM_PROVIDER=openai`) |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model variant |
| `HF_HUB_OFFLINE` | `1` | Force offline HuggingFace Hub operation |
| `TRANSFORMERS_OFFLINE` | `1` | Force offline Transformers operation |

---

## 💻 Local Setup & Development

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Build Knowledge Base Indexes

```bash
python scripts/build_index.py
```

### 3. Run Development Server

```bash
python app.py
```

Visit `http://localhost:5001` in your browser.

---

## 🚀 Deployment on Render

This repository includes a pre-configured `render.yaml` blueprint.

### Automatic Deployment

1. Fork or push this repository to GitHub/GitLab.
2. In the [Render Dashboard](https://dashboard.render.com), click **New +** → **Blueprint**.
3. Connect your repository. Render will automatically detect `render.yaml`.
4. Add any desired environment variables (e.g. `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=your_key`) in the Render environment settings.
5. Click **Apply**.

### Manual Render Setup

If configuring manually on Render:
- **Environment:** `Python 3`
- **Build Command:** `pip install -r requirements.txt && python scripts/build_index.py`
- **Start Command:** `gunicorn app:app`
- **Health Check Path:** `/health`

---

## 🐳 Docker Deployment

### Build Docker Image

```bash
docker build -t gov-scheme-rag .
```

### Run Docker Container

```bash
docker run -d -p 5001:5001 --name rag-service -e LLM_PROVIDER=fallback gov-scheme-rag
```

Check health:

```bash
curl http://localhost:5001/health
```

---

## 🧪 Testing

Run pytest suite:

```bash
pytest tests/ -v
```

---

## 📜 License

This project is maintained for educational and research purposes.

