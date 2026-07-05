import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from query_processing import detect_language, translate_to_english, translate_from_english, reformulate_query, classify_intent
from retrieval import retrieve
from llm_generator import generate_answer
from post_processing import verify_sources, hallucination_check, confidence_score, extract_citations
from voice import synthesize_speech

def run_test_query(query: str, profile: dict = None):
    print("=" * 60)
    print(f"User Query: '{query}'")
    print("-" * 60)
    
    # 1. Language detection
    lang = detect_language(query)
    print(f"Detected Language: {lang}")
    
    # 2. Translation
    query_eng = translate_to_english(query, lang)
    print(f"Translated to English: '{query_eng}'")
    
    # 3. Reformulation
    query_ref = reformulate_query(query_eng)
    print(f"Reformulated: '{query_ref}'")
    
    # 4. Intent classification
    intent = classify_intent(query_ref)
    print(f"Classified Intent: {intent}")
    
    # 5. Retrieval
    k = 5 if intent == "recommendation" else 3
    chunks, distances = retrieve(query_ref, k=k)
    print(f"Retrieved {len(chunks)} chunks from FAISS.")
    
    # 6. LLM Generation
    answer_eng = generate_answer(query_eng, chunks)
    print(f"English Answer generated:\n{answer_eng}")
    
    # 7. Post-Processing
    hallucination_val = hallucination_check(answer_eng, chunks)
    conf = confidence_score(distances, hallucination_val)
    citations = extract_citations(answer_eng, chunks)
    
    print(f"Hallucination Score: {hallucination_val} (1.0 means no hallucination)")
    print(f"Confidence Score: {conf}%")
    print(f"Formatted Citations: {citations}")
    
    # 8. Translation back
    answer_final = translate_from_english(answer_eng, lang)
    print(f"Final Multilingual Answer:\n{answer_final}")
    
    # 9. Voice synthesis (temporary test file)
    temp_wav = "/tmp/test_voice.wav" if os.name != 'nt' else "test_voice.wav"
    synthesized = synthesize_speech(answer_final, temp_wav)
    if synthesized:
        print(f"Voice synthesis test succeeded. Saved to: {temp_wav}")
        try:
            os.remove(temp_wav)
        except Exception:
            pass
            
    print("=" * 60 + "\n")

def main():
    print("Starting Trustful-RAG Pipeline Offline Integration Tests...\n")
    
    # Test 1: PM-KISAN family definition (PDF/TXT)
    run_test_query("What is the definition of family under the PM-KISAN scheme?")
    
    # Test 2: KCC eligibility (PDF)
    run_test_query("Who is eligible for a Kisan Credit Card?")
    
    # Test 3: PMFBY cut-off dates (PDF)
    run_test_query("What is the cut-off date for enrollment under PMFBY?")
    
    # Test 4: e-NAM marketing assistance (PDF)
    run_test_query("How does e-NAM help farmers with marketing?")
    
    # Test 5: PM-KISAN objectives (JSON FAQ / TXT / PDF)
    run_test_query("What is the main objective of the PM-KISAN scheme?")


if __name__ == "__main__":
    main()
