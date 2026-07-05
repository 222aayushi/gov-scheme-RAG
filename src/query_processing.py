import re
from langdetect import detect, DetectorFactory
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Set seed for reproducible langdetect results
DetectorFactory.seed = 0

_TOKENIZER = None
_MODEL = None

# Language mapping
LANG_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "mr": "mar_Deva"
}

def detect_language(text: str) -> str:
    """
    Detects language of user query using langdetect.
    Returns 'en', 'hi', or 'mr'. Defaults to 'en' if detection fails or is unsupported.
    """
    if not text or not text.strip():
        return "en"
    try:
        lang = detect(text.strip()).lower()
        if lang in LANG_MAP:
            return lang
        return "en"
    except Exception:
        return "en"

def _get_translator():
    """Lazily loads the NLLB-200 model and tokenizer."""
    global _TOKENIZER, _MODEL
    if _MODEL is None or _TOKENIZER is None:
        print("[Query Processing] Loading local NLLB-200 translation model (distilled-600M)...")
        model_name = "facebook/nllb-200-distilled-600M"
        _TOKENIZER = AutoTokenizer.from_pretrained(model_name)
        _MODEL = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return _TOKENIZER, _MODEL

def translate_to_english(text: str, source_lang: str) -> str:
    """Translates text from source_lang (hi/mr) to English."""
    if source_lang == "en" or not text.strip():
        return text
    
    src_code = LANG_MAP.get(source_lang, "eng_Latn")
    try:
        tokenizer, model = _get_translator()
        tokenizer.src_lang = src_code
        inputs = tokenizer(text, return_tensors="pt")
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids("eng_Latn"),
            max_length=256
        )

        translated = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
        print(f"[Query Processing] Translated to English: '{text}' -> '{translated}'")
        return translated
    except Exception as e:
        print(f"[Query Processing] Translation failed, using original text. Error: {e}")
        return text

def translate_from_english(text: str, target_lang: str) -> str:
    """Translates text from English to target_lang (hi/mr)."""
    if target_lang == "en" or not text.strip():
        return text
        
    tgt_code = LANG_MAP.get(target_lang, "hin_Deva")
    try:
        tokenizer, model = _get_translator()
        tokenizer.src_lang = "eng_Latn"
        inputs = tokenizer(text, return_tensors="pt")
        translated_tokens = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_code),
            max_length=256
        )

        translated = tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
        print(f"[Query Processing] Translated from English: '{text}' -> '{translated}'")
        return translated
    except Exception as e:
        print(f"[Query Processing] Translation back failed. Error: {e}")
        return text

def reformulate_query(text: str) -> str:
    """
    Normalizes spelling, expands common crop or scheme abbreviation aliases
    using a synonym mapping to improve retriever hit rate.
    """
    alias_map = {
        r"\bpm\s*kisan\b": "pm-kisan",
        r"\bpradhan\s*mantri\s*kisan\b": "pm-kisan",
        r"\bpm\s*fby\b": "pmfby",
        r"\bpradhan\s*mantri\s*fasal\s*bima\b": "pmfby",
        r"\bfasal\s*bima\b": "pmfby",
        r"\bkcc\b": "kisan credit card",
        r"\b(?<!kisan\s)credit\s*card\b": "kisan credit card",

        r"\brkvy\b": "rashtriya krishi vikas yojana",
        r"\benam\b": "e-nam",
        r"\be\s*nam\b": "e-nam"
    }
    
    reformulated = text.lower()
    for pattern, replacement in alias_map.items():
        reformulated = re.sub(pattern, replacement, reformulated, flags=re.IGNORECASE)
    
    # Strip unnecessary filler punctuation and extra spaces
    reformulated = re.sub(r"[^\w\s\u0900-\u097F\-]", "", reformulated)
    reformulated = re.sub(r"\s+", " ", reformulated).strip()
    return reformulated

def classify_intent(text: str) -> str:
    """
    Classifies queries into categories (apply, eligibility, benefit, claim, premium, documents, recommendation, general).
    """
    lowered = (text or "").lower()
    
    # Check recommendation intent
    if any(phrase in lowered for phrase in ("recommend", "suggest", "available for", "schemes for", "what schemes", "which schemes")):
        return "recommendation"
        
    if any(word in lowered for word in ("apply", "application", "how to apply", "registration", "enroll", "enrol")):
        return "apply"
    if any(word in lowered for word in ("eligible", "eligibility", "who can", "who is")):
        return "eligibility"
    if any(word in lowered for word in ("benefit", "benefits", "what is", "about", "scheme")):
        return "benefit"
    if any(word in lowered for word in ("claim", "claims", "how to claim", "settle")):
        return "claim"
    if any(word in lowered for word in ("premium", "cost", "price", "fee")):
        return "premium"
    if any(word in lowered for word in ("document", "documents", "paper", "required")):
        return "documents"
        
    return "general"
