"""
Government Scheme RAG Chatbot — Flask Application
Main entry point with API routes for chat, scheme listing, and health checks.
# Orchestrates the full RAG pipeline: query processing → hybrid retrieval →
# reranking → LLM generation → post-processing.
# Triggering reload to load all optimized pipeline logic from disk
"""

import os
import sys
import io
import time
import tempfile
import traceback
import re

# Force UTF-8 output on Windows
if sys.platform.startswith("win"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

from flask import Flask, render_template, request, jsonify

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG, CSV_DIR

# ── Core Pipeline ────────────────────────────────────────────────────────────
from core.embeddings import EmbeddingManager
from core.bm25_retriever import BM25Retriever
from core.hybrid_retriever import HybridRetriever
from core.reranker import Reranker
from core.context_builder import ContextBuilder
from core.llm import LLMManager
from core.recommender import FarmerRecommender
from core.conversation_context import ConversationContextManager

# ── Processing Pipeline ─────────────────────────────────────────────────────
from processing.language_detector import LanguageDetector
from processing.intent_recognizer import IntentRecognizer
from processing.query_reformulator import QueryReformulator
from processing.scheme_matcher import SchemeMatcher
from processing.query_understanding import QueryUnderstandingAssistant
from processing.category_handler import CategoryQueryHandler

# ── Post-Processing Pipeline ────────────────────────────────────────────────
from postprocessing.confidence_scorer import ConfidenceScorer
from postprocessing.hallucination_detector import HallucinationDetector
from postprocessing.source_verifier import SourceVerifier
from core.attribute_scorer import calculate_attribute_match_score


def deduplicate_sentences(text: str) -> str:
    """Remove exact or highly similar duplicate sentences from the text, preserving order."""
    if not text:
        return text
    
    # Split text by line to preserve overall layout (e.g. Scheme Name:\n...)
    lines = text.split("\n")
    seen_sentences = set()
    cleaned_lines = []
    
    for line in lines:
        if not line.strip():
            cleaned_lines.append(line)
            continue
            
        # Split line by sentences (e.g. period/question mark followed by space)
        sentences = re.split(r'(?<=[.!?])\s+', line)
        cleaned_sentences = []
        for s in sentences:
            s_clean = s.strip().lower()
            # Normalize sentence: strip punctuation, numbers, and excess whitespace
            norm_s = re.sub(r"[^\w\s]", "", s_clean).strip()
            # Collapse whitespace
            norm_s = " ".join(norm_s.split())
            if norm_s:
                if norm_s not in seen_sentences:
                    seen_sentences.add(norm_s)
                    cleaned_sentences.append(s)
            else:
                cleaned_sentences.append(s)
        if cleaned_sentences:
            cleaned_lines.append(" ".join(cleaned_sentences))
            
    return "\n".join(cleaned_lines)


# ── Translation Helper ────────────────────────────────────────────────────────
def safe_translate_text(text: str, source: str, target: str) -> str:
    """Translate text, split by paragraphs to avoid deep-translator 5000 character limits."""
    if not text or not text.strip():
        return text
    
    from deep_translator import GoogleTranslator
    try:
        translator = GoogleTranslator(source=source, target=target)
        if len(text) <= 3000:
            return translator.translate(text)
            
        paragraphs = text.split("\n")
        translated_parts = []
        current_chunk = []
        current_length = 0
        
        for para in paragraphs:
            if current_length + len(para) + 1 > 3000:
                if current_chunk:
                    chunk_text = "\n".join(current_chunk)
                    translated_parts.append(translator.translate(chunk_text))
                current_chunk = [para]
                current_length = len(para)
            else:
                current_chunk.append(para)
                current_length += len(para) + 1
                
        if current_chunk:
            chunk_text = "\n".join(current_chunk)
            translated_parts.append(translator.translate(chunk_text))
            
        return "\n".join(translated_parts)
    except Exception as e:
        print(f"[WARN] Translation failed: {str(e)}")
        return text


def make_hinglish(hindi_text: str) -> str:
    """Pre-process Hindi text to replace key terms with English words before Roman script conversion for natural Hinglish."""
    # Only replace structural headers/labels to prevent sentence-level grammar mixing
    replacements = {
        'योजना का नाम': 'Scheme Name',
        'विवरण': 'Description',
        'पात्रता': 'Eligibility',
        'फायदे': 'Benefits',
        'लाभ': 'Benefits',
        'आवश्यक दस्तावेज़': 'Required Documents',
        'आवश्यक दस्तावेज': 'Required Documents',
        'दस्तावेज़': 'Required Documents',
        'dastavez': 'Required Documents',
        'आवेदन प्रक्रिया': 'Application Process',
        'आधिकारिक वेबसाइट': 'Official Website',
        'वेबसाइट': 'Official Website',
    }
    for hindi_word in sorted(replacements.keys(), key=len, reverse=True):
        english_word = replacements[hindi_word]
        hindi_text = hindi_text.replace(hindi_word, english_word)
    return hindi_text


def devanagari_to_roman(text: str) -> str:
    """Transliterate Devanagari Hindi text to Roman script (Hinglish)."""
    consonants = {
        'क': 'k', 'ख': 'kh', 'ग': 'g', 'घ': 'gh', 'ङ': 'n',
        'च': 'ch', 'छ': 'chh', 'ज': 'j', 'झ': 'jh', 'ञ': 'n',
        'ट': 't', 'ठ': 'th', 'ड': 'd', 'ढ': 'dh', 'ण': 'n',
        'त': 't', 'थ': 'th', 'द': 'd', 'ध': 'dh', 'न': 'n',
        'प': 'p', 'फ': 'ph', 'ब': 'b', 'भ': 'bh', 'म': 'm',
        'य': 'y', 'र': 'r', 'ल': 'l', 'व': 'v', 'श': 'sh',
        'ष': 'sh', 'स': 's', 'ह': 'h', 'क्ष': 'ksh', 'त्र': 'tr', 'ज्ञ': 'gy'
    }
    vowels = {
        'अ': 'a', 'आ': 'a', 'इ': 'i', 'ई': 'i', 'उ': 'u', 'ऊ': 'u',
        'ऋ': 'ri', 'ए': 'e', 'ऐ': 'ai', 'ओ': 'o', 'औ': 'au'
    }
    matras = {
        'ा': 'a', 'ि': 'i', 'ी': 'i', 'ु': 'u', 'ू': 'u',
        'ृ': 'ri', 'े': 'e', 'ै': 'ai', 'ो': 'o', 'ौ': 'au',
        'ं': 'n', 'ः': 'h', 'ँ': 'n', '्': ''
    }
    result = []
    i = 0
    n = len(text)
    while i < n:
        char = text[i]
        if char in consonants:
            base = consonants[char]
            if i + 1 < n and text[i+1] in matras:
                matra = text[i+1]
                val = matras[matra]
                result.append(base + val)
                i += 1
            else:
                if i + 1 < n and text[i+1] == '्':
                    result.append(base)
                    i += 1
                else:
                    is_next_devanagari = (i + 1 < n) and ('\u0900' <= text[i+1] <= '\u097f')
                    if not is_next_devanagari:
                        result.append(base)
                    else:
                        result.append(base + 'a')
        elif char in vowels:
            result.append(vowels[char])
        elif char in matras:
            result.append(matras[char])
        else:
            result.append(char)
        i += 1
    return ''.join(result)


# Centralized dictionary for headers mapped exactly to 14 regional scripts
HEADERS_BY_LANG = {
    "en": {
        "Scheme Name": "Scheme Name",
        "Description": "Description",
        "Benefits": "Benefits",
        "Eligibility": "Eligibility",
        "Official Website": "Official Website",
        "Documents": "Documents Required",
        "Application": "Application Process",
        "Ministry": "Ministry",
        "Launched Year": "Launched Year",
        "Subsidy": "Subsidy",
        "Category": "Category",
        "State/Coverage": "State/Coverage"
    },
    "hi": {
        "Scheme Name": "योजना का नाम",
        "Description": "विवरण",
        "Benefits": "लाभ",
        "Eligibility": "पात्रता",
        "Official Website": "आधिकारिक वेबसाइट",
        "Documents": "आवश्यक दस्तावेज़",
        "Application": "आवेदन प्रक्रिया",
        "Ministry": "मंत्रालय",
        "Launched Year": "शुरुआत का वर्ष",
        "Subsidy": "सब्सिडी",
        "Category": "श्रेणी",
        "State/Coverage": "राज्य/कवरेज"
    },
    "hinglish": {
        "Scheme Name": "Yojana ka Naam",
        "Description": "Description",
        "Benefits": "Benefits",
        "Eligibility": "Eligibility",
        "Official Website": "Official Website",
        "Documents": "Required Documents",
        "Application": "Application Process",
        "Ministry": "Ministry",
        "Launched Year": "Launched Year",
        "Subsidy": "Subsidy",
        "Category": "Category",
        "State/Coverage": "State/Coverage"
    },
    "mr": {
        "Scheme Name": "योजनेचे नाव",
        "Description": "वर्णन",
        "Benefits": "फायदे",
        "Eligibility": "पात्रता",
        "Official Website": "अधिकृत संकेतस्थळ",
        "Documents": "आवश्यक कागदपत्रे",
        "Application": "अर्ज प्रक्रिया",
        "Ministry": "मंत्रालय",
        "Launched Year": "सुरुवात वर्ष",
        "Subsidy": "अनुदान",
        "Category": "वर्ग",
        "State/Coverage": "राज्य/कव्हरेज"
    },
    "gu": {
        "Scheme Name": "યોજનાનું નામ",
        "Description": "વર્ણન",
        "Benefits": "લાભો",
        "Eligibility": "પાત્રતા",
        "Official Website": "સત્તાવાર વેબસાઇટ",
        "Documents": "જરૂરી દસ્તાવેજો",
        "Application": "અરજી પ્રક્રિયા",
        "Ministry": "મંત્રાલય",
        "Launched Year": "શરૂઆતનું વર્ષ",
        "Subsidy": "સબસિડી"
    },
    "pa": {
        "Scheme Name": "ਯੋਜਨਾ ਦਾ ਨਾਮ",
        "Description": "ਵੇਰਵਾ",
        "Benefits": "ਲਾਭ",
        "Eligibility": "ਯੋਗਤਾ",
        "Official Website": "ਅਧਿਕਾਰਤ ਵੈੱਬਸਾਈਟ",
        "Documents": "ਲੋੜੀਂਦੇ ਦਸਤਾਵੇਜ਼",
        "Application": "ਅਰਜ਼ੀ ਦੀ ਪ੍ਰਕਿਰਿਆ",
        "Ministry": "ਮੰਤਰਾਲਾ",
        "Launched Year": "ਸ਼ੁਰੂਆਤ ਦਾ ਸਾਲ",
        "Subsidy": "ਸਬਸਿਡੀ"
    },
    "ta": {
        "Scheme Name": "திட்டத்தின் பெயர்",
        "Description": "விளக்கம்",
        "Benefits": "நன்மைகள்",
        "Eligibility": "தகுதி",
        "Official Website": "அதிகாரப்பூர்வ இணையதளம்",
        "Documents": "தேவையான ஆவணங்கள்",
        "Application": "விண்ணப்ப செயல்முறை",
        "Ministry": "அமைச்சு",
        "Launched Year": "தொடங்கப்பட்ட ஆண்டு",
        "Subsidy": "மானியம்"
    },
    "te": {
        "Scheme Name": "పథకం పేరు",
        "Description": "వివరణ",
        "Benefits": "ప్రయోజనాలు",
        "Eligibility": "అర్హత",
        "Official Website": "అధికారిక వెబ్‌సైట్",
        "Documents": "అవసరమైన పత్రాలు",
        "Application": "దరఖాస్తు ప్రక్రియ",
        "Ministry": "మంత్రిత్వ శాఖ",
        "Launched Year": "ప్రారంభించిన సంవత్సరం",
        "Subsidy": "సబ్సిడీ"
    },
    "kn": {
        "Scheme Name": "ಯೋಜನೆಯ ಹೆಸರು",
        "Description": "ವಿವರಣೆ",
        "Benefits": "ಪ್ರಯೋಜನಗಳು",
        "Eligibility": "ಅರ್ಹತೆ",
        "Official Website": "ಅಧಿಕೃತ ವೆಬ್‌ಸೈಟ್",
        "Documents": "ಅಗತ್ಯವಿರುವ ದಾಖಲೆಗಳು",
        "Application": "ಅರ್ಜಿ ಪ್ರಕ್ರಿಯೆ",
        "Ministry": "ಸಚಿವಾಲಯ",
        "Launched Year": "ಆರಂಭಿಸಿದ ವರ್ಷ",
        "Subsidy": "ಸಬ್ಸಿಡಿ"
    },
    "ml": {
        "Scheme Name": "പദ്ധതിയുടെ പേര്",
        "Description": "വിവരണം",
        "Benefits": "ആനുകൂല്യങ്ങൾ",
        "Eligibility": "യോഗ്യത",
        "Official Website": "ഔദ്യോഗിക വെബ്സൈറ്റ്",
        "Documents": "ആവശ്യമായ രേഖകൾ",
        "Application": "അപേക്ഷാ നടപടിക്രമം",
        "Ministry": "മന്ത്രാലയം",
        "Launched Year": "ആരംഭിച്ച വർഷം",
        "Subsidy": "സബ്‌സിഡി"
    },
    "bn": {
        "Scheme Name": "প্রকল্পের নাম",
        "Description": "বিবরণ",
        "Benefits": "সুবিধা",
        "Eligibility": "যোগ্যতা",
        "Official Website": "অফিসিয়াল ওয়েবসাইট",
        "Documents": "প্রয়োজনীয় নথিপত্র",
        "Application": "আবেদন প্রক্রিয়া",
        "Ministry": "মন্ত্রক",
        "Launched Year": "চালুর বছর",
        "Subsidy": "ভর্তুকি"
    },
    "or": {
        "Scheme Name": "ଯୋଜନାର ନାମ",
        "Description": "ବିବରଣୀ",
        "Benefits": "ଲାଭ",
        "Eligibility": "ଯୋଗ୍ୟତା",
        "Official Website": "ଆଧିକାରୀକ ୱେବସାଇଟ୍",
        "Documents": "ଆବଶ୍ୟକ ଦସ୍ତାବେଜ",
        "Application": "ଆବେଦନ ପ୍ରକ୍ରିୟା",
        "Ministry": "ମନ୍ତ୍ରାଳୟ",
        "Launched Year": "ଆରମ୍ଭ ବର୍ଷ",
        "Subsidy": "ସବସିଡି"
    },
    "as": {
        "Scheme Name": "আঁচনিৰ নাম",
        "Description": "বিৱৰণ",
        "Benefits": "সুবিধা",
        "Eligibility": "যোগ্যতা",
        "Official Website": "চৰকাৰী ৱেবছাইট",
        "Documents": "প্ৰয়োজনীয় নথিপত্ৰ",
        "Application": "আবেদন প্ৰক্ৰিয়া",
        "Ministry": "মন্ত্ৰালয়",
        "Launched Year": "আৰম্ভণিৰ বছৰ",
        "Subsidy": "সাহায্য"
    },
    "ur": {
        "Scheme Name": "اسکیم کا نام",
        "Description": "تفصیل",
        "Benefits": "فوائد",
        "Eligibility": "اہلیت",
        "Official Website": "سرکاری ویب سائٹ",
        "Documents": "ضروری دستاویزات",
        "Application": "درخواست کا طریقہ کار",
        "Ministry": "وزارت",
        "Launched Year": "شروع ہونے کا سال",
        "Subsidy": "سبسڈی"
    }
}


def translate_text_content(content: str, target_lang: str, scheme_matcher=None) -> str:
    """Mask scheme names, translate content, and restore scheme names."""
    if not content or not content.strip():
        return content

    protect_names = set()
    if scheme_matcher:
        protect_names.update(scheme_matcher.scheme_registry)
        for alias, names in scheme_matcher.scheme_aliases.items():
            protect_names.add(alias)
            if isinstance(names, list):
                protect_names.update(names)
            else:
                protect_names.add(names)

    ignored_words = {
        "scheme", "yojana", "yojna", "loans", "benefit", "benefits", "eligible", "eligibility", 
        "documents", "required", "application", "process", "ministry", "website", "launched", "year",
        "health", "needs", "and", "support", "care", "control", "development", "agriculture", "farmers",
        "rural", "community", "welfare", "state", "national", "central", "special", "assistance"
    }
    valid_names = []
    for name in protect_names:
        if len(name) > 3 and name.lower() not in ignored_words:
            valid_names.append(name)
            
    valid_names.sort(key=len, reverse=True)
    
    token_map = {}
    temp_text = content
    for i, name in enumerate(valid_names):
        pattern = re.compile(r'\b' + re.escape(name) + r'\b', re.IGNORECASE)
        
        def repl(match):
            m = match.group(0)
            if m.islower():
                return m
            token = f"Q{i}Q"
            token_map[token] = m
            return token
            
        temp_text = pattern.sub(repl, temp_text)
            
    # Perform translation
    supported_langs = ["hi", "mr", "gu", "pa", "ta", "te", "kn", "ml", "bn", "or", "as", "ur"]
    if target_lang == "hinglish":
        # Translate to Hindi first, then convert Devanagari to Roman Hinglish
        translated_hindi = safe_translate_text(temp_text, source="en", target="hi")
        translated = devanagari_to_roman(make_hinglish(translated_hindi))
    elif target_lang in supported_langs:
        translated = safe_translate_text(temp_text, source="en", target=target_lang)
    else:
        translated = temp_text
        
    # Restore the preserved scheme names (handling any translation casing modifications)
    for token, original in token_map.items():
        translated = translated.replace(token, original)
        translated = translated.replace(token.lower(), original)
        translated = translated.replace(token.upper(), original)
        
    return translated


def translate_and_preserve_schemes(text: str, target_lang: str, scheme_matcher=None) -> str:
    """Translate response back to target language, while keeping scheme names intact and standardizing headers."""
    if not text or not text.strip():
        return text
        
    if target_lang == "en":
        return text

    recognized_headers = {
        "Scheme Name": "Scheme Name",
        "Description": "Description",
        "Benefits": "Benefits",
        "Eligibility": "Eligibility",
        "Official Website": "Official Website",
        "Documents": "Documents",
        "Application": "Application",
        "Ministry": "Ministry",
        "Launched Year": "Launched Year",
        "Subsidy": "Subsidy",
        "Category": "Category",
        "State/Coverage": "State/Coverage"
    }

    parts = text.split("\n\n")
    translated_parts = []
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
            
        matched_header = None
        header_prefix = ""
        for h in recognized_headers:
            if part.startswith(f"{h}:\n"):
                matched_header = h
                header_prefix = f"{h}:\n"
                break
                
        if matched_header:
            content = part[len(header_prefix):].strip()
            trans_content = translate_text_content(content, target_lang, scheme_matcher)
            
            # Map header to target language translation
            target_headers = HEADERS_BY_LANG.get(target_lang, HEADERS_BY_LANG["en"])
            trans_header = target_headers.get(matched_header, matched_header)
            
            translated_parts.append(f"{trans_header}:\n{trans_content}")
        else:
            trans_part = translate_text_content(part, target_lang, scheme_matcher)
            translated_parts.append(trans_part)
            
    return "\n\n".join(translated_parts)



# ─────────────────────────────────────────────────────────────────────────────
# Flask App Initialization
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Flask App Initialization
# ─────────────────────────────────────────────────────────────────────────────
import logging
from config import SECRET_KEY, FAISS_INDEX_PATH, BM25_INDEX_PATH, CSV_DIR_STR
from pathlib import Path

logger = logging.getLogger("rag_app")

app = Flask(__name__)
app.secret_key = SECRET_KEY

# Global pipeline components (initialized once on startup)
pipeline = {}


def initialize_pipeline():
    """Initialize all RAG pipeline components with memory optimizations for production."""
    logger.info("Initializing RAG Pipeline with memory optimizations...")
    import gc
    import torch

    try:
        torch.set_num_threads(1)
    except Exception:
        pass

    start = time.time()

    # Core retrieval components
    logger.info("[1/9] Loading embedding model & FAISS index...")
    pipeline["embeddings"] = EmbeddingManager(load_existing=True)
    gc.collect()

    logger.info("[2/9] Loading BM25 index...")
    pipeline["bm25"] = BM25Retriever(load_existing=True)
    gc.collect()

    logger.info("[3/9] Setting up hybrid retriever...")
    pipeline["hybrid"] = HybridRetriever(pipeline["embeddings"], pipeline["bm25"])

    logger.info("[4/9] Loading cross-encoder reranker...")
    pipeline["reranker"] = Reranker()
    gc.collect()

    logger.info("[5/9] Initializing context builder...")
    pipeline["context_builder"] = ContextBuilder()

    logger.info("[6/9] Initializing LLM manager...")
    pipeline["llm"] = LLMManager()

    # Query processing components
    logger.info("[7/9] Setting up query processing pipeline...")
    pipeline["lang_detector"] = LanguageDetector()
    pipeline["intent_recognizer"] = IntentRecognizer()
    pipeline["query_reformulator"] = QueryReformulator()
    pipeline["scheme_matcher"] = SchemeMatcher(load_existing=True)
    pipeline["query_understanding"] = QueryUnderstandingAssistant(pipeline["embeddings"])
    
    logger.info("[8/9] Loading recommendation engine...")
    pipeline["recommender"] = FarmerRecommender(CSV_DIR_STR)
    
    pipeline["category_handler"] = CategoryQueryHandler(pipeline["bm25"].chunks, recommender=pipeline["recommender"])

    # Post-processing components
    logger.info("[9/9] Setting up post-processing pipeline...")
    pipeline["confidence_scorer"] = ConfidenceScorer(pipeline["embeddings"])
    pipeline["hallucination_detector"] = HallucinationDetector(pipeline["embeddings"])
    pipeline["source_verifier"] = SourceVerifier()

    # Context Manager
    logger.info("Initializing Conversation Context Manager...")
    pipeline["context_manager"] = ConversationContextManager()

    gc.collect()
    elapsed = time.time() - start
    logger.info(f"Pipeline initialized successfully in {elapsed:.1f}s")


def ensure_pipeline_initialized():
    """Ensure RAG pipeline is loaded on demand."""
    global pipeline
    if not pipeline:
        if not Path(FAISS_INDEX_PATH).exists() or not Path(BM25_INDEX_PATH).exists():
            logger.warning("Indexes not found! Building indexes now...")
            from scripts.build_index import build_indexes
            build_indexes()
        initialize_pipeline()
    return pipeline


@app.before_request
def lazy_init_pipeline():
    """Lazy initialize RAG pipeline on first real user request (bypasses /health for instant startup)."""
    if request.path != "/health" and request.path != "/api/health":
        ensure_pipeline_initialized()



# ─────────────────────────────────────────────────────────────────────────────
# Error Handlers & Health Check
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint for Render monitoring."""
    return jsonify({"status": "healthy"}), 200


@app.errorhandler(400)
def bad_request_error(e):
    return jsonify({"success": False, "error": str(e.description if hasattr(e, "description") else e)}), 400


@app.errorhandler(404)
def not_found_error(e):
    return jsonify({"success": False, "error": "Requested resource not found"}), 404


@app.errorhandler(405)
def method_not_allowed_error(e):
    return jsonify({"success": False, "error": "Method not allowed"}), 405


@app.errorhandler(500)
def internal_server_error(e):
    logger.exception("Internal server error encountered")
    return jsonify({"success": False, "error": "Internal server error occurred"}), 500


@app.errorhandler(Exception)
def handle_unexpected_exception(e):
    logger.exception(f"Unhandled exception: {e}")
    return jsonify({"success": False, "error": "An unexpected error occurred"}), 500


# ─────────────────────────────────────────────────────────────────────────────
# API Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main chat interface."""
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():

    """
    Main chat endpoint.
    Orchestrates the full RAG pipeline:
    1. Query Processing (language detection, intent, reformulation)
    2. Hybrid Retrieval (FAISS + BM25 + RRF)
    3. Reranking (Cross-Encoder)
    4. Context Building
    5. LLM Generation
    6. Post-Processing (confidence, hallucination, sources)
    """
    try:
        data = request.get_json()
        user_query = data.get("message", "").strip()
        client_lang = data.get("lang", None)

        if not user_query:
            return jsonify({"error": "Empty query"}), 400

        start_time = time.time()

        # ── Step 1: Query Processing ─────────────────────────────────
        # Understand query using Query Understanding Assistant (Natural Language Reasoning)
        q_understand = pipeline["query_understanding"].understand(user_query)
        detected_language = q_understand["language"]
        intent = q_understand["intent"]
        normalized_query = q_understand["normalized_query"]
        
        # Normalize language to 2-letter code for compatibility
        lang_map_to_code = {
            "en": "en", "english": "en",
            "hi": "hi", "hindi": "hi",
            "hinglish": "hinglish",
            "mr": "mr", "marathi": "mr",
            "gu": "gu", "gujarati": "gu",
            "pa": "pa", "punjabi": "pa",
            "bn": "bn", "bengali": "bn",
            "ta": "ta", "tamil": "ta",
            "te": "te", "telugu": "te",
            "kn": "kn", "kannada": "kn",
            "ml": "ml", "malayalam": "ml",
            "or": "or", "odia": "or",
            "as": "as", "assamese": "as",
            "ur": "ur", "urdu": "ur"
        }
        
        detected_lang_lower = detected_language.lower().strip()
        mapped_lang_code = lang_map_to_code.get(detected_lang_lower, "en")
                
        # Format lang_result compatibility
        # Double check language for Indic script queries (LLMs often confuse regional Devanagari with Hindi)
        has_indic = any(("\u0900" <= c <= "\u0d7f") or ("\u0980" <= c <= "\u09ff") for c in user_query)
        if has_indic:
            try:
                from langdetect import detect
                lang_code = detect(user_query)
                lang_map = {
                    "hi": "hi", "mr": "mr", "gu": "gu", "pa": "pa",
                    "bn": "bn", "ta": "ta", "te": "te", "kn": "kn", "ml": "ml",
                    "or": "or", "as": "as", "ur": "ur"
                }
                if lang_code in lang_map:
                    mapped_lang_code = lang_map[lang_code]
            except Exception:
                pass

        # Force language override if specified by client dropdown/selector
        if client_lang and client_lang.lower().strip() != "auto":
            client_lang_lower = client_lang.lower().strip()
            if client_lang_lower in lang_map_to_code:
                mapped_lang_code = lang_map_to_code[client_lang_lower]
                # Make sure query is translated to English for retrieval if target language is regional
                if mapped_lang_code != "en":
                    try:
                        from deep_translator import GoogleTranslator
                        normalized_query = GoogleTranslator(source="auto", target="en").translate(user_query)
                    except Exception as e:
                        print(f"[WARN] Force translation failed: {str(e)}")

        lang_result = {
            "detected_language": mapped_lang_code,
            "normalized_query": normalized_query
        }
        
        # Format intent_result compatibility
        intent_result = {
            "intent": intent,
            "confidence": 0.95
        }

        # Query reformulation
        reform_result = pipeline["query_reformulator"].reformulate(
            normalized_query, intent=intent, scheme_matcher=pipeline.get("scheme_matcher")
        )
        search_query = reform_result["reformulated_query"]

        # Fuzzy scheme matching
        scheme_matches = pipeline["scheme_matcher"].match(normalized_query)

        # Check if the query asks about a specific scheme
        has_scheme_mention = False
        if q_understand.get("entities"):
            for ent in q_understand["entities"]:
                if ent["type"] == "scheme_name":
                    has_scheme_mention = True
                    break
        query_words = normalized_query.lower().split()
        if any(w in query_words for w in ["compare", "difference", "vs", "versus"]):
            has_scheme_mention = True
            
        # Extra check for capitalized sequences representing potential scheme names
        ignored_capital_words = {
            "What", "Which", "How", "Is", "Are", "The", "A", "An", "Who", "Where", "When", "Why", "Show", "List",
            "Explain", "Describe", "Tell", "Me", "About", "Details", "Information", "Overview", "Summary",
            "Ministry", "Department", "State", "Government", "India", "National", "Central", "District",
            "Category", "Sector", "Eligibility", "Benefits", "Benefit", "Documents", "Application", "Website",
            "North", "Eastern", "South", "Western", "Northern", "Southern", "States", "Union", "Territory",
            "University", "Fellowship", "Scholarship", "Wards", "Widows", "Police", "Force"
        }
        cap_sequences = re.findall(r"\b[A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)*\b", normalized_query)
        for seq in cap_sequences:
            words = seq.split()
            filtered_words = [w for w in words if w not in ignored_capital_words]
            if filtered_words:
                has_scheme_mention = True
                break
            
        # Is the matched scheme valid?
        is_known_scheme = False
        if scheme_matches:
            top_match = scheme_matches[0]
            is_valid_alias_match = "alias" in top_match.get("match_type", "") and top_match["score"] >= 80
            is_valid_registry_match = top_match["score"] >= 85
            if is_valid_alias_match or is_valid_registry_match:
                is_known_scheme = True
                
        # Is the query asking about a specific scheme (not general or broad)?
        is_specific_scheme_query = intent in [
            "information", "eligibility", "benefits", "documents", "application",
            "ministry", "launched_year", "official_website", "category", "comparison"
        ] or has_scheme_mention

        # ── Step 1.5: Conversational Context & Reference Resolution ──
        follow_up_keywords = [
            "apply", "application", "documents", "eligibility", "eligible", "benefits", 
            "subsidy", "amount", "premium", "claim", "website", "portal", "ministry", 
            "launched", "objective", "helpline", "registration", "who can", "can i", "last date"
        ]
        is_follow_up_intent = intent in [
            "eligibility", "benefits", "documents", "application", 
            "ministry", "launched_year", "official_website", "category"
        ]
        
        reference_pronouns = [
            "it", "its", "this", "this scheme", "that scheme", "this yojana", "this programme", 
            "this program", "this initiative", "यह योजना", "इस योजना", "इसके", "इसकी", "इसे", 
            "इस योजना के लिए", "इस योजना का", "इसकी पात्रता", "इसके लाभ", "ही योजना", "या योजनेची", 
            "या योजनेसाठी", "तिचे", "त्याचे", "यासाठी", "या योजनेचे फायदे", "या योजनेची पात्रता"
        ]
        
        query_lower = normalized_query.lower()
        has_follow_up_keyword = any(kw in query_lower for kw in follow_up_keywords)
        has_reference_pronoun = any(kw in normalized_query for kw in reference_pronouns)
        
        is_follow_up = is_follow_up_intent or has_follow_up_keyword or has_reference_pronoun

        # Broad category check to clear context
        is_broad_rec = False
        broad_keywords = ["farmer", "farmers", "women", "student", "students", "pension", "agriculture", "girl", "child", "youth", "senior"]
        if any(w in query_lower for w in broad_keywords):
            is_broad_rec = True
            
        if is_broad_rec or intent == "recommendation":
            is_follow_up = False
            pipeline["context_manager"].clear_context()

        # Unrelated query clears context
        if intent == "general":
            pipeline["context_manager"].clear_context()

        if is_follow_up and not is_known_scheme:
            context = pipeline["context_manager"].get_last_context()
            last_scheme = context.get("last_scheme")
            
            if last_scheme:
                # Scenario 6: Check for comparison mode
                if context.get("is_comparison", False) or len(context.get("matched_schemes", [])) > 1:
                    answer = "Your previous question involved multiple schemes. Please specify which scheme you are referring to."
                    response = {
                        "answer": answer,
                        "confidence": {
                            "score": 0.0,
                            "level": "low",
                            "explanation": "Ambiguity due to multiple comparison schemes in previous context."
                        },
                        "sources": [],
                        "metadata": {
                            "detected_language": mapped_lang_code,
                            "intent": intent,
                            "model_used": "context-ambiguity-handler",
                            "chunks_retrieved": 0,
                            "chunks_used": 0,
                            "scheme_matches": [],
                            "is_grounded": True,
                            "grounding_score": 0.0,
                            "warnings": [],
                            "processing_time_ms": round((time.time() - start_time) * 1000),
                        }
                    }
                    last_lang = context.get("language")
                    if last_lang and last_lang != "en":
                        response["answer"] = translate_and_preserve_schemes(response["answer"], last_lang, pipeline.get("scheme_matcher"))
                    return jsonify(response)
                
                # Single scheme resolution
                original_query = normalized_query
                
                # ── Pronoun/Reference Resolution ──
                en_patterns = [
                    r"\bthis scheme\b", r"\bthat scheme\b", r"\bthis yojana\b",
                    r"\bthis programme\b", r"\bthis program\b", r"\bthis initiative\b",
                    r"\bits\b", r"\bit\b", r"\bthis\b"
                ]
                hi_patterns = [
                    "इस योजना के लिए", "इस योजना का", "इसकी पात्रता", "इसके लाभ",
                    "यह योजना", "इस योजना", "इसके", "इसकी", "इसे"
                ]
                mr_patterns = [
                    "या योजनेचे फायदे", "या योजनेची पात्रता",
                    "ही योजना", "या योजनेची", "या योजनेसाठी", "तिचे", "त्याचे", "यासाठी"
                ]
                
                replaced = False
                for pat in hi_patterns + mr_patterns:
                    if pat in normalized_query:
                        normalized_query = normalized_query.replace(pat, last_scheme)
                        replaced = True
                        break
                
                if not replaced:
                    for pat in en_patterns:
                        if re.search(pat, normalized_query, re.IGNORECASE):
                            normalized_query = re.sub(pat, last_scheme, normalized_query, flags=re.IGNORECASE)
                            replaced = True
                            break
                
                if not replaced:
                    # Append scheme name gracefully
                    normalized_query = f"{normalized_query} for {last_scheme}"
                
                # Language Continuity
                last_lang = context.get("language")
                if last_lang:
                    if mapped_lang_code == "en" and last_lang != "en":
                        mapped_lang_code = last_lang
                        lang_result["detected_language"] = mapped_lang_code
                
                # Log query expansion
                print(f"[Context Manager] Original Query: {original_query} | Expanded Query: {normalized_query} | Resolved From: Conversation Memory")
                
                # Re-run query understanding update
                reform_result = pipeline["query_reformulator"].reformulate(
                    normalized_query, intent=intent, scheme_matcher=pipeline.get("scheme_matcher")
                )
                search_query = reform_result["reformulated_query"]
                
                # Directly bind to the resolved context scheme to prevent overlapping alias matches
                scheme_matches = [{"scheme_name": last_scheme, "score": 100.0, "match_type": "registry_exact"}]
                is_known_scheme = True
                is_specific_scheme_query = True
                
            else:
                answer = "Please specify which government scheme you are referring to."
                response = {
                    "answer": answer,
                    "confidence": {
                        "score": 0.0,
                        "level": "low",
                        "explanation": "No previous government scheme identified in the current session."
                    },
                    "sources": [],
                    "metadata": {
                        "detected_language": mapped_lang_code,
                        "intent": intent,
                        "model_used": "context-manager-error",
                        "chunks_retrieved": 0,
                        "chunks_used": 0,
                        "scheme_matches": [],
                        "is_grounded": True,
                        "grounding_score": 0.0,
                        "warnings": [],
                        "processing_time_ms": round((time.time() - start_time) * 1000),
                    }
                }
                if mapped_lang_code != "en":
                    response["answer"] = translate_and_preserve_schemes(response["answer"], mapped_lang_code, pipeline.get("scheme_matcher"))
                return jsonify(response)

        # Intercept category-style list queries early for high-quality curated tables,
        # but only if there are no specific constraints (state, amount, specific scheme name) in the query
        has_specific_constraints = False
        if q_understand.get("entities"):
            for ent in q_understand["entities"]:
                if ent["type"] in ["scheme_name", "amount", "state"]:
                    has_specific_constraints = True
                    break
                    
        detected_category = None
        if not has_specific_constraints and not is_known_scheme:
            detected_category = pipeline["category_handler"].detect_category(normalized_query, intent=intent)
        if detected_category:
            cat_result = pipeline["category_handler"].handle(detected_category)
            if cat_result:
                answer = cat_result["answer"]
                
                # Translate response back to the user's regional language if applicable
                answer = deduplicate_sentences(answer)
                detected_lang = lang_result["detected_language"]
                answer = translate_and_preserve_schemes(answer, detected_lang, pipeline.get("scheme_matcher"))
                    
                elapsed = time.time() - start_time
                
                response = {
                    "answer": answer,
                    "confidence": {
                        "score": 1.0,
                        "level": "high",
                        "explanation": f"Retrieved and ranked canonical schemes matching the requested '{detected_category}' category.",
                    },
                    "sources": cat_result["sources"],
                    "metadata": {
                        "detected_language": lang_result["detected_language"],
                        "intent": "recommendation",
                        "intent_confidence": 1.0,
                        "model_used": "category-handler",
                        "chunks_retrieved": len(cat_result["sources"]),
                        "chunks_used": len(cat_result["sources"]),
                        "scheme_matches": [],
                        "is_grounded": True,
                        "grounding_score": 1.0,
                        "warnings": [],
                        "processing_time_ms": round(elapsed * 1000),
                    },
                }
                return jsonify(response)

        # Scheme matcher and intent variables are defined above early intercept.

        # Dedicated Comparison Pipeline:
        if intent == "comparison" and scheme_matches:
            # Find unique matched schemes with top score (>= 80)
            raw_matched = []
            for m in scheme_matches:
                if m["score"] >= 80 and m["scheme_name"] not in raw_matched:
                    raw_matched.append(m["scheme_name"])
            
            # Deduplicate by prefix/suffix/overlap to resolve PM Kisan and Pradhan Mantri Kisan to one item
            matched_schemes = []
            for s in raw_matched:
                s_clean = s.lower().replace("pm ", "pradhan mantri ").replace("-", " ").strip()
                is_dup = False
                for u in matched_schemes:
                    u_clean = u.lower().replace("pm ", "pradhan mantri ").replace("-", " ").strip()
                    if s_clean in u_clean or u_clean in s_clean:
                        is_dup = True
                        break
                if not is_dup:
                    matched_schemes.append(s)
            
            # Prioritize parent scheme (shorter name)
            matched_schemes.sort(key=len)
            
            if len(matched_schemes) >= 2:
                comparison_parts = []
                all_sources = []
                total_chunks = 0
                
                for scheme in matched_schemes[:2]:
                    # Search independently for this scheme, including similar spelling variants
                    variants = [scheme]
                    s_clean = scheme.lower().replace("pm ", "pradhan mantri ").replace("-", " ").strip()
                    for other in raw_matched:
                        if other == scheme:
                            continue
                        other_clean = other.lower().replace("pm ", "pradhan mantri ").replace("-", " ").strip()
                        if s_clean in other_clean or other_clean in s_clean:
                            variants.append(other)
                            
                    sch_filter = {"scheme_name": variants}
                    sch_search_query = f"{search_query} {scheme}"
                    
                    sch_hybrid = pipeline["hybrid"].search(query=sch_search_query, metadata_filter=sch_filter)
                    sch_reranked = pipeline["reranker"].rerank(query=sch_search_query, candidates=sch_hybrid, top_k=10)
                    
                    if sch_reranked:
                        sch_context = pipeline["context_builder"].build_context(sch_reranked, max_length=12000)
                        llm_res = pipeline["llm"].generate(
                            context=sch_context["context_text"],
                            question=f"What is {scheme}?",
                            intent="information", # retrieve overview
                        )
                        comparison_parts.append(llm_res["answer"])
                        all_sources.extend(sch_context["sources"])
                        total_chunks += sch_context["num_chunks_used"]
                
                if comparison_parts:
                    pipeline["context_manager"].set_last_scheme(
                        scheme_name=matched_schemes[0],
                        intent=intent,
                        attribute="comparison",
                        confidence=98.0,
                        matched_schemes=matched_schemes[:2],
                        language=mapped_lang_code
                    )
                    answer = "\n\n----------------------------------------\n\n".join(comparison_parts).strip()
                    
                    unique_sources = []
                    seen_sources = set()
                    for src in all_sources:
                        key = (src["scheme_name"], src.get("source_file"), src.get("page_number"))
                        if key not in seen_sources:
                            seen_sources.add(key)
                            src["index"] = len(unique_sources) + 1
                            unique_sources.append(src)
                            
                    elapsed = time.time() - start_time
                    response = {
                        "answer": answer,
                        "confidence": {
                            "score": 0.95,
                            "level": "high",
                            "explanation": "Retrieved both schemes independently and formatted their attributes side-by-side."
                        },
                        "sources": unique_sources,
                        "metadata": {
                            "detected_language": lang_result["detected_language"],
                            "intent": intent,
                            "model_used": "independent-comparer",
                            "chunks_retrieved": total_chunks,
                            "chunks_used": total_chunks,
                            "scheme_matches": matched_schemes[:2],
                            "is_grounded": True,
                            "grounding_score": 1.0,
                            "warnings": [],
                            "processing_time_ms": round(elapsed * 1000),
                        }
                    }
                    
                    detected_lang = lang_result["detected_language"]
                    response["answer"] = translate_and_preserve_schemes(response["answer"], detected_lang, pipeline.get("scheme_matcher"))
                    return jsonify(response)

        # Recommendation Filtering: check if broad category query
        is_broad_category_rec = False
        broad_keywords = ["farmer", "farmers", "women", "student", "students", "pension", "agriculture", "girl", "child", "youth", "senior"]
        if any(w in normalized_query.lower() for w in broad_keywords):
            is_broad_category_rec = True

        # Unknown Scheme Detection:
        if is_specific_scheme_query:
            is_unknown = False
            if intent == "comparison":
                known_count = len([m for m in scheme_matches if m["score"] >= 80])
                if known_count == 0:
                    is_unknown = True
            elif has_scheme_mention and not is_known_scheme:
                is_unknown = True
                
            if is_unknown:
                answer = "The requested information is not available in the indexed database."
                detected_lang = lang_result["detected_language"]
                answer = translate_and_preserve_schemes(answer, detected_lang, pipeline.get("scheme_matcher"))
                
                response = {
                    "answer": answer,
                    "confidence": {
                        "score": 0.0,
                        "level": "low",
                        "explanation": "The requested scheme was not found in the database registry."
                    },
                    "sources": [],
                    "metadata": {
                        "detected_language": lang_result["detected_language"],
                        "intent": intent,
                        "model_used": "unknown-scheme-detector",
                        "chunks_retrieved": 0,
                        "chunks_used": 0,
                        "scheme_matches": [],
                        "is_grounded": True,
                        "grounding_score": 0.0,
                        "warnings": [],
                        "processing_time_ms": round((time.time() - start_time) * 1000),
                    }
                }
                return jsonify(response)

        # Restrict recommendation mode only to broad queries
        is_rec = (intent == "recommendation" or intent_result.get("intent") == "recommendation") and is_broad_category_rec

        # Build metadata filter from scheme match
        metadata_filter = None
        if scheme_matches and is_known_scheme:
            top_match = scheme_matches[0]
            top_score = top_match["score"]
            matched_schemes = [m["scheme_name"] for m in scheme_matches if m["score"] == top_score]
            
            # Prioritize parent scheme (shorter name)
            matched_schemes.sort(key=len)
            
            metadata_filter = {"scheme_name": matched_schemes}
            if len(matched_schemes) == 1:
                search_query = f"{search_query} {matched_schemes[0]}"

        # ── Step 2: Hybrid Retrieval ─────────────────────────────────
        hybrid_results = pipeline["hybrid"].search(
            query=search_query,
            metadata_filter=metadata_filter,
        )
        
        # Strictly enforce agriculture/farmer schemes only for all searches
        allowed_scheme_types = {
            "Agriculture", "Crop Production", "Crop Insurance", "Irrigation",
            "Horticulture", "Organic Farming", "Dairy", "Fisheries",
            "Animal Husbandry", "Farm Mechanization", "Agricultural Credit",
            "Soil Health", "Marketing", "Farm Infrastructure", "Solar Agriculture",
            "Storage"
        }
        recommender = pipeline.get("recommender")
        if recommender and hasattr(recommender, "metadata_registry"):
            filtered_results = []
            for r in hybrid_results:
                scheme_name = r["chunk"].metadata.get("scheme_name")
                if scheme_name:
                    meta = recommender.metadata_registry.get(scheme_name)
                    if not meta:
                        for k, v in recommender.metadata_registry.items():
                            if k.lower().strip() == scheme_name.lower().strip():
                                meta = v
                                break
                    if meta and meta.get("scheme_type") in allowed_scheme_types:
                        filtered_results.append(r)
            hybrid_results = filtered_results

        # ── Step 3: Cross-Encoder Reranking ──────────────────────────
        # If we have an exact scheme match or a broad recommendation query, keep a larger set of chunks
        rerank_top_k = 25 if metadata_filter else (20 if is_rec else None)
        reranked_results = pipeline["reranker"].rerank(
            query=normalized_query,
            candidates=hybrid_results,
            top_k=rerank_top_k,
        )

        # Apply numeric matching boost to reranker scores to prioritize exact matches
        if reranked_results:
            for cand in reranked_results:
                boost = calculate_attribute_match_score(cand["chunk"].text, normalized_query)
                if boost > 0.0:
                    cand["rerank_score"] += boost * 10.0

        # Apply constraint satisfaction scoring to candidates
        if reranked_results and q_understand.get("entities"):
            # Extract constraints
            raw_constraints = [e["value"].lower().strip() for e in q_understand["entities"] if e["type"] != "scheme_name" and e["value"]]
            raw_constraints = list(set(raw_constraints))
            
            # Normalize amount constraints (e.g., convert "₹6000" and "rs 6000" to "6000")
            constraints = []
            for const in raw_constraints:
                cleaned = re.sub(r"(?:rs\.?|₹|rupees?|/-|\s)", "", const)
                if cleaned.isdigit():
                    const = cleaned
                if const not in constraints:
                    constraints.append(const)
                    
            # Filter out redundant substrings to prevent treating overlapping words as multiple constraints
            final_constraints = []
            for c in sorted(constraints, key=len, reverse=True):
                if not any(c in existing for existing in final_constraints):
                    final_constraints.append(c)
            constraints = final_constraints
            
            if constraints:
                for cand in reranked_results:
                    text = cand["chunk"].text.lower()
                    matched = 0
                    for const in constraints:
                        # Handle acronym synonym expansion
                        if const in ["dbt", "direct benefit transfer"]:
                            matched_dem = any(w in text for w in ["dbt", "direct benefit transfer"])
                        elif const in ["kcc", "kisan credit card"]:
                            matched_dem = any(w in text for w in ["kcc", "kisan credit card"])
                        elif const in ["fmb", "farm machinery bank"]:
                            matched_dem = any(w in text for w in ["fmb", "farm machinery bank"])
                        elif const in ["fmh", "farm machinery hub"]:
                            matched_dem = any(w in text for w in ["fmh", "farm machinery hub"])
                        elif const in ["chc", "custom hiring centre", "custom hiring centres"]:
                            matched_dem = any(w in text for w in ["chc", "custom hiring centre", "custom hiring centres"])
                        elif const in ["sc", "scheduled caste", "scheduled castes"]:
                            matched_dem = any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in ["sc", "scheduled caste", "scheduled castes"])
                        elif const in ["st", "scheduled tribe", "scheduled tribes"]:
                            matched_dem = any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in ["st", "scheduled tribe", "scheduled tribes"])
                        elif const in ["obc", "other backward class", "other backward classes", "backward class"]:
                            matched_dem = any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in ["obc", "other backward class", "other backward classes", "backward class"])
                        elif const == "minority":
                            matched_dem = any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in ["minority", "minorities", "muslim", "christian", "sikh", "buddhist", "parsi", "jain"])
                        else:
                            matched_dem = False
                            
                        if matched_dem:
                            matched += 1
                        else:
                            # Standard matching
                            if len(const) <= 3:
                                # For short alphanumeric constraints, match whole word
                                pattern = r"\b" + re.escape(const) + r"\b"
                                if re.search(pattern, text):
                                    matched += 1
                            else:
                                if const in text:
                                    matched += 1
                    
                    # If multiple constraints, check ratios
                    ratio = matched / len(constraints)
                    if len(constraints) >= 2:
                        if matched <= 1:
                            # Severe penalty if satisfying only 1 or 0 constraints when multiple are expressed
                            cand["rerank_score"] -= 30.0
                        elif matched < len(constraints):
                            # Mild penalty proportional to missing constraints
                            cand["rerank_score"] -= 10.0 * (1 - ratio)
                        else:
                            # Perfect match boost
                            cand["rerank_score"] += 10.0
                    else:
                        # Single constraint match
                        if matched == 1:
                            cand["rerank_score"] += 5.0
                        else:
                            cand["rerank_score"] -= 10.0
                            
                # Re-sort candidates by updated rerank score
                reranked_results.sort(key=lambda x: x["rerank_score"], reverse=True)
                
                # Filter out low-scoring/penalized candidates to prevent irrelevant chunks in context
                reranked_results = [r for r in reranked_results if r.get("rerank_score", -99.0) >= -6.0]

        # Check if the top match is relevant. If the top reranker score is extremely low (e.g. < -7.0)
        # and no scheme filter was matched, it indicates the query is out of domain.
        is_relevant = bool(metadata_filter) or (
            reranked_results and reranked_results[0].get("rerank_score", -99.0) >= -7.0
        )

        if not is_relevant:
            if is_specific_scheme_query:
                answer = "The requested information is not available in the indexed database."
            else:
                answer = "No reliable information for this query was found in the indexed documents."
            context_data = {"context_text": "No relevant information", "sources": [], "num_chunks_used": 0}
            llm_result = {"model_used": "template-fallback"}
        else:
            # Restrict context chunks to the single most relevant scheme for specific queries
            is_multi_scheme_query = is_rec or intent_result.get("intent") == "comparison"
            if reranked_results and not is_multi_scheme_query:
                top_scheme = reranked_results[0]["chunk"].metadata.get("scheme_name")
                if top_scheme:
                    allowed_schemes = {top_scheme}
                    top_scheme_clean = top_scheme.lower().replace("pm ", "pradhan mantri ").replace("-", " ").strip()
                    if scheme_matches:
                        for m in scheme_matches:
                            if m["score"] >= 80:
                                name = m["scheme_name"]
                                name_clean = name.lower().replace("pm ", "pradhan mantri ").replace("-", " ").strip()
                                if top_scheme_clean in name_clean or name_clean in top_scheme_clean:
                                    allowed_schemes.add(name)
                    reranked_results = [
                        r for r in reranked_results 
                        if r["chunk"].metadata.get("scheme_name") in allowed_schemes
                    ]

            # ── Step 4: Context Building ─────────────────────────────
            max_len = 25000 if (metadata_filter or is_rec) else None
            context_data = pipeline["context_builder"].build_context(reranked_results, max_length=max_len)

            # ── Step 5: LLM Generation ───────────────────────────────
            llm_result = pipeline["llm"].generate(
                context=context_data["context_text"],
                question=normalized_query,
                intent=intent,
            )
            answer = llm_result["answer"]

        # ── Step 6: Post-Processing ──────────────────────────────────
        # Confidence scoring
        confidence = pipeline["confidence_scorer"].score(
            reranked_results, answer=answer, query=normalized_query
        )

        # Hallucination detection
        context_chunks = [r["chunk"] for r in reranked_results]
        hallucination = pipeline["hallucination_detector"].detect(
            answer, context_chunks, query=normalized_query
        )

        # Source verification
        sources = pipeline["source_verifier"].verify_and_format(
            answer, context_data["sources"]
        )

        # Translate response back to the user's regional language if applicable
        answer = deduplicate_sentences(answer)
        detected_lang = lang_result["detected_language"]
        answer = translate_and_preserve_schemes(answer, detected_lang, pipeline.get("scheme_matcher"))

        # ── Build Response ───────────────────────────────────────────
        elapsed = time.time() - start_time

        response = {
            "answer": answer,
            "confidence": {
                "score": float(confidence["score"]),
                "level": confidence["level"],
                "explanation": confidence["explanation"],
            },
            "sources": sources["formatted_sources"],
            "metadata": {
                "detected_language": lang_result["detected_language"],
                "intent": intent_result["intent"],
                "intent_confidence": intent_result["confidence"],
                "model_used": llm_result["model_used"],
                "chunks_retrieved": len(hybrid_results),
                "chunks_used": context_data["num_chunks_used"],
                "scheme_matches": scheme_matches[:3] if scheme_matches else [],
                "is_grounded": bool(hallucination["is_grounded"]),
                "grounding_score": float(hallucination["grounding_score"]),
                "warnings": hallucination["warnings"],
                "processing_time_ms": round(elapsed * 1000),
            },
        }

        # Update or clear context based on identification success
        if is_known_scheme and is_relevant and scheme_matches:
            top_match = scheme_matches[0]
            if "not available" not in answer.lower() and "no reliable information" not in answer.lower():
                pipeline["context_manager"].set_last_scheme(
                    scheme_name=top_match["scheme_name"],
                    intent=intent,
                    attribute=intent,
                    confidence=top_match["score"],
                    matched_schemes=[top_match["scheme_name"]],
                    language=mapped_lang_code
                )
        elif has_scheme_mention and not is_known_scheme:
            pipeline["context_manager"].clear_context()

        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "error": f"An error occurred: {str(e)}",
            "answer": "I'm sorry, I encountered an error processing your request. Please try again.",
            "confidence": {"score": 0, "level": "low", "explanation": "Error occurred"},
            "sources": [],
            "metadata": {},
        }), 500


@app.route("/api/schemes", methods=["GET"])
def list_schemes():
    """Return the list of all available scheme names."""
    scheme_matcher = pipeline.get("scheme_matcher")
    if scheme_matcher:
        return jsonify({
            "schemes": sorted(scheme_matcher.scheme_registry),
            "count": len(scheme_matcher.scheme_registry),
        })
    return jsonify({"schemes": [], "count": 0})


@app.route("/api/health", methods=["GET"])
def health_check():
    """Health check endpoint with system status."""
    emb = pipeline.get("embeddings")
    bm25 = pipeline.get("bm25")
    llm = pipeline.get("llm")

    return jsonify({
        "status": "healthy",
        "components": {
            "faiss_index": {
                "loaded": emb.index is not None if emb else False,
                "vectors": emb.index.ntotal if emb and emb.index else 0,
            },
            "bm25_index": {
                "loaded": bm25.bm25 is not None if bm25 else False,
                "documents": len(bm25.chunks) if bm25 else 0,
            },
            "ollama": {
                "available": llm.ollama_available if llm else False,
                "model": "llama3",
            },
        },
    })


@app.route("/api/recommendations", methods=["POST"])
def get_recommendations():
    """Rank and recommend agriculture schemes based on the farmer's profile."""
    try:
        data = request.get_json() or {}
        print(f"[API] Recommendations requested for profile: {data}", flush=True)
        recommender = pipeline.get("recommender")
        if not recommender:
            return jsonify({"error": "Recommendation engine is not initialized", "recommendations": []}), 500
        
        res_dict = recommender.recommend(data)
        if "error" in res_dict:
            return jsonify({"error": res_dict["error"], "recommendations": []}), 400
            
        recommendations_list = res_dict.get("recommendations", [])
        
        # Apply translation helper if preferred language is Hindi
        lang = data.get("language", "en")
        if lang == "hi" and recommendations_list:
            for rec in recommendations_list:
                # Translate descriptions/benefits, keeping English scheme names
                rec["description"] = safe_translate_text(rec["description"], source="en", target="hi")
                rec["benefits"] = safe_translate_text(rec["benefits"], source="en", target="hi")
                # Localize explanations
                new_exps = []
                for exp in rec["explanations"]:
                    # Keep checkmarks
                    clean_exp = exp.replace("✓", "").strip()
                    trans_exp = safe_translate_text(clean_exp, source="en", target="hi")
                    new_exps.append(f"✓ {trans_exp}")
                rec["explanations"] = new_exps
                rec["why_recommended"] = new_exps
        
        return jsonify({
            "status": "success",
            "metadata": res_dict.get("metadata", {}),
            "recommendations": recommendations_list[:12] # Limit to top 12 recommendations
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Failed to get recommendations: {str(e)}", "recommendations": []}), 500


@app.route("/api/transcribe", methods=["POST"])
def transcribe_audio():
    """Transcribe recorded audio file when browser SpeechRecognition encounters network/privacy blocks (e.g. Brave browser)."""
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file provided"}), 400
            
        audio_file = request.files["audio"]
        lang = request.form.get("language", "en")
        raw_bytes = audio_file.read()
        
        if not raw_bytes:
            return jsonify({"error": "Empty audio data received"}), 400

        # Decode & resample audio to 16kHz mono WAV in memory using PyAV
        import av
        import io
        import wave
        
        wav_io = io.BytesIO()
        try:
            container = av.open(io.BytesIO(raw_bytes))
            audio_stream = next((s for s in container.streams if s.type == 'audio'), None)
            if not audio_stream:
                return jsonify({"error": "No valid audio track found in file"}), 400
                
            resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)
            
            wav_writer = wave.open(wav_io, 'wb')
            wav_writer.setnchannels(1)
            wav_writer.setsampwidth(2)
            wav_writer.setframerate(16000)
            
            for frame in container.decode(audio_stream):
                resampled = resampler.resample(frame)
                for r_frame in resampled:
                    wav_writer.writeframes(r_frame.to_ndarray().tobytes())
            
            for r_frame in resampler.resample(None):
                wav_writer.writeframes(r_frame.to_ndarray().tobytes())
                
            wav_writer.close()
            wav_io.seek(0)
        except Exception as conv_err:
            print(f"[API Transcribe] PyAV conversion error: {conv_err}. Fallback to direct bytes.", flush=True)
            wav_io = io.BytesIO(raw_bytes)

        import speech_recognition as sr
        r = sr.Recognizer()
        
        lang_locales = {
            "en": "en-IN",
            "hi": "hi-IN",
            "mr": "mr-IN",
            "gu": "gu-IN",
            "pa": "pa-IN",
            "bn": "bn-IN",
            "ta": "ta-IN",
            "te": "te-IN",
            "kn": "kn-IN",
            "ml": "ml-IN",
            "auto": "en-IN"
        }
        target_lang = lang_locales.get(lang, "en-IN")
        
        with sr.AudioFile(wav_io) as source:
            audio_data = r.record(source)
            
        transcript = r.recognize_google(audio_data, language=target_lang)
        print(f"[API Transcribe] Recognized text ({target_lang}): {transcript}", flush=True)
        
        return jsonify({
            "status": "success",
            "transcript": transcript,
            "language": target_lang
        })
    except sr.UnknownValueError:
        print("[API Transcribe] Speech could not be understood by recognition engine.", flush=True)
        return jsonify({"error": "Could not understand audio. Please speak clearly into the mic."}), 400
    except Exception as e:
        print(f"[API Transcribe] Error during audio transcription: {e}", flush=True)
        return jsonify({"error": f"Speech transcription error: {str(e)}"}), 500


@app.route("/api/feedback", methods=["POST"])
def submit_feedback():
    """Accept user feedback on responses (for future improvements)."""
    data = request.get_json()
    feedback_type = data.get("type", "unknown")  # "helpful" or "not_helpful"
    query = data.get("query", "")
    # In production, log this to a database
    print(f"[FEEDBACK] {feedback_type} - Query: {query}")
    return jsonify({"status": "received"})


# ─────────────────────────────────────────────────────────────────────────────
# Main Execution (Development Server)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG
    ensure_pipeline_initialized()
    logger.info(f"Starting Flask application on {FLASK_HOST}:{FLASK_PORT} (debug={FLASK_DEBUG})")
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG, use_reloader=False)

