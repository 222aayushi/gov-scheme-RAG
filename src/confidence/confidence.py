CONFIDENCE_THRESHOLD = 0.6
FALLBACK_RESPONSE = "Information not found confidently in the available government documents."


def check_confidence(confidence: float) -> bool:
    """Return True if the confidence score is above or equal to the threshold."""
    return confidence >= CONFIDENCE_THRESHOLD
