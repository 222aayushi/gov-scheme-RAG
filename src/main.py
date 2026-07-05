import os
# Establish threadpool controls immediately for macOS stability
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from pathlib import Path
import pickle

from document_loader import load_all_documents
from preprocessing import preprocess_documents
from chunking import chunk_documents
from embeddings import create_embeddings
from vector_store import create_faiss_index

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = PROJECT_ROOT / "chunks.pkl"

def main():
    print("=== Step 1: Loading PDF and CSV documents ===")
    docs = load_all_documents()
    
    if not docs:
        print("No documents found. Please place PDF or CSV guidelines under 'data doc/' or 'data/' and rerun.")
        return
        
    print("\n=== Step 2: Preprocessing and Cleaning documents ===")
    preprocessed_docs = preprocess_documents(docs)
    
    print("\n=== Step 3: Text Chunking ===")
    chunks = chunk_documents(preprocessed_docs)
    
    if not chunks:
        print("No chunks created. Aborting.")
        return
        
    print(f"Saving {len(chunks)} chunks to {CHUNKS_PATH}...")
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)
        
    print("\n=== Step 4: Generating Embeddings ===")
    embeddings = create_embeddings(chunks)
    
    print("\n=== Step 5: Creating FAISS Index ===")
    create_faiss_index(embeddings)
    
    print("\nFAISS Index and chunks.pkl Created Successfully!")

if __name__ == "__main__":
    main()
