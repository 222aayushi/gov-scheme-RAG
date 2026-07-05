import os
# Establish macOS thread safety settings immediately before importing torch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import uuid
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from query_processing import (
    detect_language,
    translate_to_english,
    translate_from_english,
    reformulate_query,
    classify_intent
)
from retrieval import retrieve
from llm_generator import generate_answer
from recommender import recommend
from post_processing import (
    verify_sources,
    hallucination_check,
    confidence_score,
    extract_citations
)
from voice import transcribe_audio, synthesize_speech

app = Flask(__name__)
CORS(app)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_AUDIO_DIR = PROJECT_ROOT / "static" / "audio"
STATIC_AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------
# Static files serving
# -----------------------------
@app.route("/", methods=["GET"])
def home():
    return send_from_directory(PROJECT_ROOT, "index.html")

@app.route("/audio/<path:filename>", methods=["GET"])
def serve_audio(filename):
    return send_from_directory(STATIC_AUDIO_DIR, filename)

# -----------------------------
# Main Ask Logic Helper
# -----------------------------
def run_pipeline(query: str, profile: dict, voice_output: bool = False) -> dict:
    # 1. Language detection
    lang = detect_language(query)
    
    # 2. Translation to English (if query is hi/mr)
    query_eng = translate_to_english(query, lang)
    
    # 3. Reformulate query
    query_ref = reformulate_query(query_eng)
    
    # 4. Classify intent
    intent = classify_intent(query_ref)
    
    # 5. Determine Retrieval top-K (recommendation intent needs wider pool)
    k = 5 if intent == "recommendation" else 3
    chunks, distances = retrieve(query_ref, k=k)
    
    # 6. Recommendation logic vs open QA
    recommendations = recommend(profile) if profile else []
    
    if intent == "recommendation" and profile:
        crop = (profile.get("crop") or "your crop").lower()
        answer_eng = (
            f"Recommended schemes for {crop} farmers:\n"
            + "\n".join(f"- {s}" for s in recommendations)
        )
    else:
        # Generate Answer (LLM generates in English)
        answer_eng = generate_answer(query_eng, chunks)
        
    # 7. Post-Processing & Hallucination checks
    hallucination_val = hallucination_check(answer_eng, chunks)
    confidence_val = confidence_score(distances, hallucination_val)
    citations = extract_citations(answer_eng, chunks)
    
    # 8. Translate back to farmer's language
    answer_final = translate_from_english(answer_eng, lang)
    
    # 9. Optional Speech Synthesis
    audio_url = None
    if voice_output:
        audio_filename = f"{uuid.uuid4()}.wav"
        audio_path = str(STATIC_AUDIO_DIR / audio_filename)
        synthesized_path = synthesize_speech(answer_final, audio_path)
        if synthesized_path:
            audio_url = f"/audio/{audio_filename}"
            
    # Clean output formatting for HTML display compatibility
    answer_html = answer_final.replace("\n", "<br>")
    
    return {
        "answer": answer_html,
        "confidence": confidence_val,
        "hallucination_score": round(hallucination_val * 100.0, 2),
        "sources": [doc.page_content for doc in chunks],
        "citations": citations,
        "recommendations": recommendations,
        "language": lang,
        "audio_url": audio_url
    }

# -----------------------------
# REST API routes
# -----------------------------
@app.route("/ask", methods=["POST"])
def ask():
    try:
        payload = request.get_json(force=True)
        query = payload.get("query")
        profile = payload.get("profile", {})
        voice_output = payload.get("voice_output", False)
        
        if not query:
            return jsonify({"error": "Missing 'query' in request"}), 400
            
        result = run_pipeline(query, profile, voice_output)
        return jsonify(result)
        
    except Exception as exc:
        print("[App Server] /ask failed:", exc)
        return jsonify({
            "error": str(exc),
            "answer": "Temporary backend issue. Please retry.",
            "confidence": None,
            "sources": [],
            "recommendations": []
        }), 502

@app.route("/ask-voice", methods=["POST"])
def ask_voice():
    try:
        # Check if audio file was uploaded
        if "audio" not in request.files:
            return jsonify({"error": "No 'audio' file in request"}), 400
            
        audio_file = request.files["audio"]
        if audio_file.filename == "":
            return jsonify({"error": "Empty audio file"}), 400
            
        # Save temp audio file
        temp_filename = f"input_{uuid.uuid4()}.wav"
        temp_path = str(STATIC_AUDIO_DIR / temp_filename)
        audio_file.save(temp_path)
        
        # 1. Transcribe audio
        transcribed_query = transcribe_audio(temp_path)
        
        # Clean up temp input file
        try:
            os.remove(temp_path)
        except Exception:
            pass
            
        if not transcribed_query:
            return jsonify({
                "answer": "Sorry, I could not hear or transcribe your audio clearly. Please try again.",
                "confidence": 0.0,
                "hallucination_score": 100.0,
                "sources": [],
                "citations": []
            }), 400
            
        # Parse profile if included as form data
        import json
        profile = {}
        profile_data = request.form.get("profile")
        if profile_data:
            try:
                profile = json.loads(profile_data)
            except Exception:
                pass
                
        # 2. Run the main query pipeline (force voice output back to user)
        result = run_pipeline(transcribed_query, profile, voice_output=True)
        # Add transcribed query to output so frontend can display what it heard
        result["transcription"] = transcribed_query
        
        return jsonify(result)
        
    except Exception as exc:
        print("[App Server] /ask-voice failed:", exc)
        return jsonify({
            "error": str(exc),
            "answer": "Temporary voice processing issue. Please try again.",
            "confidence": None,
            "sources": [],
            "recommendations": []
        }), 502

if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True
    )