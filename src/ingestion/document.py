class Document:
    """Standard container representing a parsed document with its textual content and metadata."""
    
    def __init__(self, content: str, metadata: dict):
        self.content = content
        self.metadata = metadata

    def to_dict(self) -> dict:
        """Serialize Document object to a dictionary."""
        return {
            "content": self.content,
            "metadata": self.metadata
        }
