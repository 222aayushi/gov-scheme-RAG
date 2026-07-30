"""
Language Detector Module
Detects whether the user's query is in English, Hindi, Hinglish, or regional Indic languages.
Normalizes Indic queries to English for retrieval using deep-translator.
"""

import re
from langdetect import detect, detect_langs, DetectorFactory

# Make langdetect deterministic
DetectorFactory.seed = 0

# Hindi → English translation dictionary for common scheme-related terms (fallback)
HINDI_TO_ENGLISH = {
    "योजना": "scheme",
    "सरकार": "government",
    "सरकारी": "government",
    "पात्रता": "eligibility",
    "लाभ": "benefits",
    "लाभार्थी": "beneficiary",
    "आवेदन": "application",
    "पंजीकरण": "registration",
    "किसान": "farmer",
    "स्वास्थ्य": "health",
    "बीमा": "insurance",
    "शिक्षा": "education",
    "छात्रवृत्ति": "scholarship",
    "पेंशन": "pension",
    "रोजगार": "employment",
    "महिला": "women",
    "बच्चे": "children",
    "गरीब": "poor",
    "ग्रामीण": "rural",
    "शहरी": "urban",
    "कृषि": "agriculture",
    "ऋण": "loan",
    "सब्सिडी": "subsidy",
    "आवास": "housing",
    "पानी": "water",
    "बिजली": "electricity",
    "गैस": "gas",
    "राशन": "ration",
    "खाद्य": "food",
    "कौशल": "skill",
    "प्रधानमंत्री": "prime minister",
    "मुद्रा": "mudra",
    "आयुष्मान": "ayushman",
    "उज्ज्वला": "ujjwala",
    "जनधन": "jan dhan",
    "क्या": "what",
    "कैसे": "how",
    "कौन": "who",
    "कहां": "where",
    "कब": "when",
    "क्यों": "why",
    "बताइए": "tell me",
    "बताओ": "tell me",
    "जानकारी": "information",
    "विवरण": "details",
    "मिलता": "receive",
    "मिलती": "receive",
    "मिलेगा": "will receive",
    "आवश्यक": "required",
    "दस्तावेज": "documents",
    "राशि": "amount",
    "रुपये": "rupees",
    "पैसा": "money",
    "पैसे": "money",
}

# Common Hinglish terms (Hindi words written in English script)
HINGLISH_TO_ENGLISH = {
    "yojana": "scheme",
    "yojna": "scheme",
    "sarkar": "government",
    "sarkari": "government",
    "paisa": "money",
    "paise": "money",
    "labh": "benefits",
    "patra": "eligible",
    "aavedan": "application",
    "kisan": "farmer",
    "swasthya": "health",
    "bima": "insurance",
    "shiksha": "education",
    "rozgar": "employment",
    "mahila": "women",
    "garib": "poor",
    "gramin": "rural",
    "shahri": "urban",
    "krishi": "agriculture",
    "rin": "loan",
    "awas": "housing",
    "paani": "water",
    "bijli": "electricity",
    "kya": "what",
    "kaise": "how",
    "kaun": "who",
    "kahan": "where",
    "kab": "when",
    "kyon": "why",
    "batao": "tell me",
    "bataiye": "tell me",
    "jankari": "information",
    "vivaran": "details",
    "dastavez": "documents",
    "rashi": "amount",
    "pradhan mantri": "prime minister",
    "pradhanmantri": "prime minister",
    "pm": "prime minister",
}


class LanguageDetector:
    """
    Detects the language of user queries (English, Hindi, Hinglish, Marathi, Gujarati, Punjabi, etc.)
    and normalizes non-English terms for retrieval.
    """

    def detect(self, query: str, client_lang: str = None) -> dict:
        """
        Detect the language of the query and return normalized query text in English.

        Args:
            query: The user's query text.
            client_lang: Optional language code sent explicitly by the client selector.

        Returns:
            Dict with:
                - "original_query": The original input.
                - "detected_language": The detected language code (e.g. "en", "hi", "mr", "gu", "pa", "hinglish").
                - "confidence": Detection confidence (0-1).
                - "normalized_query": English-normalized version for retrieval.
        """
        if not query or not query.strip():
            return {
                "original_query": query,
                "detected_language": "en",
                "confidence": 1.0,
                "normalized_query": query,
            }

        # 1. Determine target language (either client_lang or detect using langdetect)
        detected_lang = client_lang.lower().strip() if client_lang else "auto"
        supported_langs = ["en", "hi", "mr", "gu", "pa", "ta", "te", "kn", "ml", "bn", "or", "as", "ur"]
        
        if detected_lang == "auto" or detected_lang not in supported_langs:
            # Script-based unicode range checking for Indic/Urdu scripts
            has_odia = any('\u0b00' <= c <= '\u0b7f' for c in query)
            has_urdu = any('\u0600' <= c <= '\u06ff' for c in query)
            has_telugu = any('\u0c00' <= c <= '\u0c7f' for c in query)
            has_tamil = any('\u0b80' <= c <= '\u0bff' for c in query)
            has_kannada = any('\u0c80' <= c <= '\u0cff' for c in query)
            has_malayalam = any('\u0d00' <= c <= '\u0d7f' for c in query)
            has_gujarati = any('\u0a80' <= c <= '\u0aff' for c in query)
            has_punjabi = any('\u0a00' <= c <= '\u0a7f' for c in query)
            has_bengali = any('\u0980' <= c <= '\u09ff' for c in query)

            if has_odia:
                detected_lang = "or"
            elif has_urdu:
                detected_lang = "ur"
            elif has_telugu:
                detected_lang = "te"
            elif has_tamil:
                detected_lang = "ta"
            elif has_kannada:
                detected_lang = "kn"
            elif has_malayalam:
                detected_lang = "ml"
            elif has_gujarati:
                detected_lang = "gu"
            elif has_punjabi:
                detected_lang = "pa"
            elif has_bengali:
                # Differentiate Assamese from Bengali using unique chars or vocabulary
                is_assamese = any(c in ['\u09f0', '\u09f1'] for c in query) or any(w in query for w in ["যোজনা", "কিষাণ", "আসাম", "অসম"])
                detected_lang = "as" if is_assamese else "bn"
            else:
                # Default Devanagari / English / Hinglish check
                try:
                    detected_lang = detect(query)
                except Exception:
                    detected_lang = "hi" if any('\u0900' <= c <= '\u097f' for c in query) else "en"

            if detected_lang not in supported_langs:
                detected_lang = "en"

        # Explicit script-based override for Devanagari text
        if any('\u0900' <= c <= '\u097f' for c in query):
            if detected_lang not in ["hi", "mr"]:
                detected_lang = "hi"

        # If it's Hinglish (Hindi written in English alphabet)
        # Check for Hinglish indicators in english-looking text
        if detected_lang == "en":
            query_lower = query.lower()
            hinglish_indicators = set(HINGLISH_TO_ENGLISH.keys())
            
            # Words indicating grammatical Hindi structure written in English alphabet
            grammatical_hinglish = {
                "ke", "ki", "se", "ko", "ka", "me", "kya", "kaise", "kaun", "kahan", 
                "kab", "kyon", "batao", "bataiye", "hai", "he", "aur", "ye", "wo"
            }
            
            words = re.findall(r"\b[a-z]+\b", query_lower)
            has_grammatical = any(w in grammatical_hinglish for w in words)
            
            # Count matches, excluding 'pm' which is a standard English acronym as well
            matched_words = [w for w in words if w in hinglish_indicators and w != "pm"]
            
            if has_grammatical or len(matched_words) >= 2:
                detected_lang = "hinglish"

        # 2. Normalize / Translate query to English
        normalized_query = query
        confidence = 0.9

        if detected_lang == "en":
            normalized_query = query
            confidence = 1.0
        else:
            # Use deep-translator to translate Hinglish/Indic to English
            from deep_translator import GoogleTranslator
            try:
                normalized_query = GoogleTranslator(source="auto", target="en").translate(query)
                confidence = 0.95
            except Exception as e:
                print(f"[WARN] Translation failed for query: {str(e)}")
                # Rule-based fallback
                if detected_lang == "hinglish":
                    normalized_query = query.lower()
                    for hinglish, english in HINGLISH_TO_ENGLISH.items():
                        normalized_query = re.sub(
                            r"\b" + re.escape(hinglish) + r"\b",
                            english,
                            normalized_query
                        )
                    confidence = 0.8
                elif detected_lang == "hi":
                    normalized_query = query
                    for hindi, english in HINDI_TO_ENGLISH.items():
                        normalized_query = normalized_query.replace(hindi, english)
                    normalized_query = "".join(
                        c for c in normalized_query if not ("\u0900" <= c <= "\u097F")
                    ).strip()
                    normalized_query = " ".join(normalized_query.split())
                    confidence = 0.7

        return {
            "original_query": query,
            "detected_language": detected_lang,
            "confidence": confidence,
            "normalized_query": normalized_query,
        }
