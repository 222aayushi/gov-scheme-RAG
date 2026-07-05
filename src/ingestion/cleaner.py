import unicodedata
import re


def clean_text(text: str) -> str:
    """Cleans and normalizes raw text extracted from documents.
    
    Includes Unicode NFKC normalization, removing redundant page numbers,
    excessive whitespace, repeated line breaks, and OCR control code noise.
    """
    if not text:
        return ""

    # 1. Unicode normalization (NFKC)
    cleaned = unicodedata.normalize("NFKC", text)

    # 2. Strip OCR artifacts: remove control characters (except newline, tab, and carriage return)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch)[0] != "C" or ch in "\n\t\r")

    # 3. Strip page numbers: match patterns like "Page 1", "Page 1 of 10", "[Page - 3]" case-insensitively
    cleaned = re.sub(r"(?i)\bpage\s*[-–]?\s*\d+(?:\s*of\s*\d+)?\b", "", cleaned)
    # Match lines containing only standalone digit page numbers
    cleaned = re.sub(r"(?m)^\s*\d+\s*$", "", cleaned)

    # 4. Remove excessive horizontal whitespaces
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    # 5. Collapse repeated newlines (more than 2 consecutive newlines into exactly two)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    # Trim individual lines and rejoin
    lines = [line.strip() for line in cleaned.splitlines()]
    cleaned = "\n".join(lines)

    return cleaned.strip()
