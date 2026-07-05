import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import json
import pickle
import faiss
import numpy as np
from pathlib import Path
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
from ingestion.chunking import chunk_documents

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED_DOCS_PATH = PROJECT_ROOT / "data" / "processed" / "documents.json"
CHUNKS_PATH = PROJECT_ROOT / "chunks.pkl"
INDEX_PATH = PROJECT_ROOT / "scheme_index.faiss"


def build_index():
    print("Loading processed documents from documents.json...")
    if not PROCESSED_DOCS_PATH.exists():
        raise FileNotFoundError(f"Processed documents not found at {PROCESSED_DOCS_PATH}. Please run python main.py first.")
        
    with open(PROCESSED_DOCS_PATH, "r", encoding="utf-8") as f:
        doc_list = json.load(f)
        
    # Reconstruct LangChain Document list
    documents = []
    for item in doc_list:
        documents.append(Document(
            page_content=item["content"],
            metadata=item["metadata"]
        ))
        
    print(f"Loaded {len(documents)} unified documents.")

    print("Creating chunks...")
    chunks = chunk_documents(documents)
    print(f"Total Chunks: {len(chunks)}")

    # Save chunks for the retrieval step
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
    print(f"Saved chunks to {CHUNKS_PATH}")

    print("Generating embeddings...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    texts = [chunk.page_content for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)

    print("Creating FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings).astype("float32"))

    faiss.write_index(index, str(INDEX_PATH))
    print(f"FAISS index created and saved to {INDEX_PATH}")


if __name__ == "__main__":
    build_index()
