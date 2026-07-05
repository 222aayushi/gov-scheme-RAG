from pathlib import Path


def get_citation(metadata: dict) -> str:
    """Extract and format citation source name from chunk metadata.
    
    Returns the file name (e.g., 'PM-KISAN_Guidelines.pdf') or a fallback label.
    """
    if not metadata:
        return "Unknown Source"

    source = metadata.get("source")
    if source:
        # Extract the base file name from the source path
        return Path(source).name

    scheme = metadata.get("scheme")
    if scheme:
        return f"Scheme: {scheme}"

    return "Unknown Source"
