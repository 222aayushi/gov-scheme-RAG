import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

_ROBERTA_MODEL = None
_ROBERTA_TOKENIZER = None


def _get_roberta():
    global _ROBERTA_MODEL, _ROBERTA_TOKENIZER
    if _ROBERTA_MODEL is None or _ROBERTA_TOKENIZER is None:
        model_name = "deepset/roberta-base-squad2"
        _ROBERTA_TOKENIZER = AutoTokenizer.from_pretrained(model_name)
        _ROBERTA_MODEL = AutoModelForQuestionAnswering.from_pretrained(model_name)
    return _ROBERTA_TOKENIZER, _ROBERTA_MODEL


def extract_answer(question: str, context: str) -> dict:
    """Run Question Answering on a single context string using direct PyTorch model inference.
    
    Returns a dictionary containing 'answer' and 'confidence' (start * end probs).
    """
    try:
        tokenizer, model = _get_roberta()
        inputs = tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512)
        
        with torch.no_grad():
            outputs = model(**inputs)
            
        start_logits = outputs.start_logits[0]
        end_logits = outputs.end_logits[0]
        
        # Softmax to get probabilities
        start_probs = torch.softmax(start_logits, dim=-1)
        end_probs = torch.softmax(end_logits, dim=-1)
        
        start_idx = torch.argmax(start_probs).item()
        end_idx = (torch.argmax(end_probs) + 1).item()
        
        # SQuAD2.0 has <s> (index 0) as "no answer". If it points to <s>, mask it and find candidate answer.
        if start_idx == 0 or end_idx <= start_idx:
            start_probs[0] = 0.0
            end_probs[0] = 0.0
            start_idx = torch.argmax(start_probs).item()
            end_idx = (torch.argmax(end_probs) + 1).item()
            
        if start_idx > 0 and end_idx > start_idx:
            p_start = start_probs[start_idx].item()
            p_end = end_probs[end_idx - 1].item()
            # Calibrate confidence using power-scaled average boundary probability
            avg_prob = (p_start + p_end) / 2
            confidence = avg_prob ** 0.45
            answer_tokens = inputs["input_ids"][0][start_idx:end_idx]
            answer = tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
            
            if answer:
                return {
                    "answer": answer,
                    "confidence": float(confidence)
                }
                
        return {
            "answer": "",
            "confidence": 0.0
        }
    except Exception as e:
        print(f"[QA Engine] Error during span extraction: {e}")
        return {
            "answer": "",
            "confidence": 0.0
        }


def extract_best_answer(question: str, retrieved_chunks: list) -> dict:
    """Extract answers from each chunk, sort by confidence, and return the best candidate."""
    if not retrieved_chunks:
        return {
            "answer": "",
            "confidence": 0.0,
            "source_chunk": None
        }

    candidates = []
    for chunk in retrieved_chunks:
        res = extract_answer(question, chunk.page_content)
        candidates.append({
            "answer": res["answer"],
            "confidence": res["confidence"],
            "source_chunk": chunk
        })

    # Sort by confidence score descending
    candidates.sort(key=lambda x: x["confidence"], reverse=True)
    
    return candidates[0]
