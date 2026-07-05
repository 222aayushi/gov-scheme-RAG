import re

# Basic stopword set for English, Hindi, and Marathi to keep it self-contained
STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "but", "is", "are", "was", "were", "to", "for", "in", "of", "on", "at", "by", "with",
    # Hindi
    "के", "में", "की", "और", "है", "हैं", "का", "से", "को", "पर", "के लिए", "होता", "होने", "कर", "करना",
    # Marathi
    "आणि", "किंवा", "पण", "आहे", "आहेत", "चा", "ची", "चे", "तून", "वरून", "साठी", "करणे", "करून"
}


def process_query(query: str, remove_stopwords: bool = False) -> str:
    """Preprocess user query with lowercasing, normalization, optional stopword removal,

    and query reformulation hooks.
    """
    if not query:
        return ""

    # 1. Lowercasing
    processed = query.lower()

    # 2. Text normalization: Remove non-alphanumeric except spaces, hyphens, and Devanagari range (U+0900 to U+097F)
    processed = re.sub(r"[^\w\s\u0900-\u097F\-]", "", processed)
    processed = re.sub(r"\s+", " ", processed).strip()

    # 3. Optional stopword removal
    if remove_stopwords:
        words = processed.split()
        words = [w for w in words if w not in STOPWORDS]
        processed = " ".join(words)

    # 4. Query reformulation hook
    processed = query_reformulation_hook(processed)

    return processed


def query_reformulation_hook(query: str) -> str:
    """Hook to expand or reformulate query terms (e.g. mapping aliases)."""
    alias_map = {
        r"\bpm\s*kisan\b": "pm-kisan",
        r"\bpradhan\s*mantri\s*kisan\b": "pm-kisan",
        r"\bpm\s*fby\b": "pmfby",
        r"\bpradhan\s*mantri\s*fasal\s*bima\b": "pmfby",
        r"\bfasal\s*bima\b": "pmfby",
        r"\bkcc\b": "kisan credit card",
        r"\bcredit\s*card\b": "kisan credit card",
        r"\brkvy\b": "rashtriya krishi vikas yojana"
    }

    reformulated = query
    for pattern, replacement in alias_map.items():
        reformulated = re.sub(pattern, replacement, reformulated, flags=re.IGNORECASE)

    return reformulated
