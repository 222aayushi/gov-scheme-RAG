from pathlib import Path
from langdetect import detect


def extract_scheme_name(filename: str) -> str:
    """Infers the government scheme name based on keywords in the source filename.
    
    Defaults to the cleaned title-cased filename stem.
    """
    lower_name = filename.lower()

    if "pm_kisan" in lower_name or "pm-kisan" in lower_name or "pmkisan" in lower_name:
        return "PM-KISAN"
    if "pmfby" in lower_name or "fasal_bima" in lower_name or "fasalbima" in lower_name:
        return "PMFBY"
    if "kcc" in lower_name or "kisan_credit" in lower_name or "kisancredit" in lower_name:
        return "KCC"
    if "enam" in lower_name or "e_nam" in lower_name or "e-nam" in lower_name:
        return "e-NAM"
    if "shc" in lower_name or "soil_health" in lower_name:
        return "SHC"
    if "rkvy" in lower_name:
        return "RKVY"

    # Fallback to cleaned, title-cased stem
    stem = Path(filename).stem
    clean_stem = stem.replace("_", " ").replace("-", " ").strip().title()
    return clean_stem


def extract_language(text: str) -> str:
    """Detects standard 2-letter language code of the text content using langdetect.
    
    Defaults to 'en' on empty input or error.
    """
    if not text or not text.strip():
        return "en"
    try:
        return detect(text.strip())
    except Exception:
        return "en"
