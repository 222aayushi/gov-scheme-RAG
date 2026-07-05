import ollama
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
import numpy as np

# Re-use MiniLM for embedding fallback matches
_FALLBACK_MODEL = None

def _get_fallback_model():
    global _FALLBACK_MODEL
    if _FALLBACK_MODEL is None:
        _FALLBACK_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    return _FALLBACK_MODEL

def generate_answer(query: str, retrieved_chunks: list[Document], model_name: str = "llama3.2:3b") -> str:
    """
    Generates an answer grounded in the retrieved chunks using a local Ollama LLM.
    If Ollama is unreachable, falls back gracefully to a sentence similarity extractor.
    """
    if not retrieved_chunks:
        return "I don't have this information in the scheme documents."
        
    # Format context chunks labeled by their index
    context_str = ""
    for idx, doc in enumerate(retrieved_chunks):
        context_str += f"[Chunk {idx+1}]\n{doc.page_content}\n\n"
        
    system_prompt = (
        "You are an expert agricultural assistant. Your task is to answer the user's query "
        "honestly and accurately, strictly using the provided context chunks. "
        "Follow these rules:\n"
        "1. Do not use external knowledge or make up facts. If the answer cannot be found in the "
        "provided chunks, reply EXACTLY with: 'I don't have this information in the scheme documents.'\n"
        "2. Keep your answer clear, concise, and professional.\n"
        "3. Cite which chunks you used by writing the chunk reference (e.g., [Chunk 1], [Chunk 2]) "
        "at the end of sentences or at the end of the answer."
    )
    
    user_prompt = f"Context chunks:\n{context_str}\n\nQuery: {query}"
    
    try:
        # Try calling the local Ollama service
        response = ollama.chat(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            options={"temperature": 0.0}  # Keep it deterministic and factual
        )
        return response["message"]["content"].strip()
        
    except Exception as exc:
        print(f"[LLM Generator] Local Ollama service is unreachable. Error: {exc}")
        print("[LLM Generator] Falling back to sentence similarity retrieval logic...")
        return _fallback_generate_answer(query, retrieved_chunks)

def _fallback_generate_answer(query: str, retrieved_chunks: list[Document]) -> str:
    """
    Fallback method that extracts the most semantically relevant sentences
    from the context using SBERT cosine similarity when Ollama is offline.
    """
    # Extract individual sentences from the chunks
    all_sentences = []
    sentence_to_chunk_map = []
    
    for chunk_idx, chunk in enumerate(retrieved_chunks):
        content = chunk.page_content or ""
        # Simple sentence splitter on punctuation
        raw_sentences = [s.strip() for s in content.replace("\n", " ").split(".") if len(s.strip()) > 10]
        for s in raw_sentences:
            all_sentences.append(s)
            sentence_to_chunk_map.append(chunk_idx)
            
    if not all_sentences:
        return "I don't have this information in the scheme documents."
        
    try:
        model = _get_fallback_model()
        query_emb = model.encode([query], normalize_embeddings=True)
        sent_embs = model.encode(all_sentences, normalize_embeddings=True)
        
        similarities = np.dot(sent_embs, query_emb.T).squeeze()
        
        # If single sentence, squeeze makes it a scalar
        if similarities.ndim == 0:
            similarities = np.array([similarities])
            
        best_idx = np.argmax(similarities)
        best_score = float(similarities[best_idx])
        
        if best_score < 0.5:
            return "I don't have this information in the scheme documents."
            
        # Select top 2 sentences matching query
        top_indices = np.argsort(similarities)[::-1][:2]
        selected_parts = []
        cited_chunks = set()
        
        for idx in top_indices:
            if similarities[idx] >= 0.45:
                selected_parts.append(all_sentences[idx])
                cited_chunks.add(sentence_to_chunk_map[idx] + 1)
                
        answer_text = ". ".join(selected_parts) + "."
        citations = ", ".join(f"[Chunk {c}]" for c in sorted(cited_chunks))
        
        return f"{answer_text} {citations}"
        
    except Exception as e:
        print(f"[LLM Generator] Fallback sentence matching failed: {e}")
        return "I don't have this information in the scheme documents."
