from langdetect import detect, DetectorFactory

# Set seed for reproducible langdetect results
DetectorFactory.seed = 0


def detect_language(query: str) -> str:
    """Detect language of user queries using langdetect.
    
    Supports English, Hindi, and Marathi. Defaults to English on failure/others.
    """
    if not query or not query.strip():
        return "English"

    try:
        lang_code = detect(query.strip())
        mapping = {
            "en": "English",
            "hi": "Hindi",
            "mr": "Marathi"
        }
        return mapping.get(lang_code, "English")
    except Exception:
        return "English"
