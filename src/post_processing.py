import re
import numpy as np
from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

_MODEL = None

def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _MODEL

def verify_sources(answer: str, retrieved_chunks: list[Document]) -> list[dict]:
    """
    Split the answer into sentences, embed them, and compute cosine similarities
    against each retrieved chunk. Flags any sentence below 0.5 similarity as unsupported.
    """
    if not answer or not retrieved_chunks:
        return []
        
    # Check for direct 'no information' response
    if "i don't have this information in the scheme documents" in answer.lower():
        return [{"sentence": answer, "supported": True, "score": 1.0}]
        
    # Split text into sentences using simple regex (handles basic period/exclamation/question marks)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if len(s.strip()) > 5]
    if not sentences:
        return [{"sentence": answer, "supported": True, "score": 0.5}]
        
    model = _get_model()
    
    # Generate embeddings
    sentence_embeddings = model.encode(sentences, normalize_embeddings=True)
    chunk_embeddings = model.encode([chunk.page_content for chunk in retrieved_chunks], normalize_embeddings=True)
    
    results = []
    for s_idx, s_text in enumerate(sentences):
        # Compute cosine similarities between this sentence and all chunks
        similarities = np.dot(chunk_embeddings, sentence_embeddings[s_idx].T)
        best_score = float(np.max(similarities))
        
        # Supported if similarity is >= 0.5
        supported = best_score >= 0.5
        
        results.append({
            "sentence": s_text,
            "supported": supported,
            "score": best_score
        })
        
    return results

def hallucination_check(answer: str, retrieved_chunks: list[Document]) -> float:
    """
    Returns the hallucination score as the fraction of sentences that pass verify_sources (0.0 to 1.0).
    A score of 1.0 means 0% hallucination (fully supported).
    """
    results = verify_sources(answer, retrieved_chunks)
    if not results:
        return 1.0
        
    supported_count = sum(1 for r in results if r["supported"])
    return supported_count / len(results)

def confidence_score(retrieval_distances, hallucination_score: float) -> float:
    """
    Combines the FAISS similarity score (top-1 distance) and the hallucination score
    into a single percentage confidence value (0.0 to 100.0).
    """
    # retrieval_distances has shape [[dist1, dist2, ...]]
    if retrieval_distances is not None and len(retrieval_distances) > 0 and len(retrieval_distances[0]) > 0:
        # Since FlatIP returns cosine similarity, the scores are between -1 and 1
        best_similarity = float(retrieval_distances[0][0])
        # Normalize similarity score to 0.0 - 1.0 range
        retrieval_score = max(0.0, min(1.0, best_similarity))
    else:
        retrieval_score = 0.0
        
    # Weighted average: 40% retrieval score, 60% hallucination score
    combined = (retrieval_score * 0.4) + (hallucination_score * 0.6)
    return round(combined * 100.0, 2)

def extract_citations(answer: str, retrieved_chunks: list[Document]) -> list[str]:
    """
    Parses LLM references (e.g. [Chunk 1]) and maps them to human-readable
    source names using original document metadata.
    """
    if not answer or not retrieved_chunks:
        return []
        
    # Find all references like [Chunk 1], (Chunk 1), [Chunk 2], etc.
    matches = re.findall(r"[\[(]Chunk\s+(\d+)[\])]", answer, re.IGNORECASE)

    chunk_indices = sorted(list(set(int(m) for m in matches)))
    
    citations = []
    for idx in chunk_indices:
        # Match index is 1-based, retrieve corresponding chunk (0-based)
        if 1 <= idx <= len(retrieved_chunks):
            chunk = retrieved_chunks[idx - 1]
            meta = chunk.metadata or {}
            
            source_name = meta.get("source") or "Unknown Document"
            # Format page number or row ID
            if "page" in meta:
                page_num = meta["page"] + 1
                citations.append(f"{source_name} (Page {page_num})")
            elif "row_id" in meta:
                row_num = meta["row_id"]
                citations.append(f"{source_name} (Row {row_num})")
            else:
                citations.append(source_name)
                
    return citations
