from pathlib import Path
from typing import List
from .document import Document


def load_txts(directory: Path, logger) -> List[Document]:
    """Reads all TXT files from the target directory and converts them into Documents."""
    documents = []
    txt_paths = list(directory.glob("*.txt"))
    
    logger.info(f"[TXT Loader] Scanning directory: {directory}. Found {len(txt_paths)} files.")
    
    for path in txt_paths:
        file_name = path.name
        logger.info(f"[TXT Loader] Ingesting: {file_name}")
        try:
            with open(path, mode="r", encoding="utf-8") as f:
                content = f.read()
            if content.strip():
                metadata = {
                    "source_file": file_name,
                    "document_type": "txt"
                }
                documents.append(Document(content=content, metadata=metadata))
        except Exception as e:
            logger.error(f"[TXT Loader] Error parsing {file_name}: {e}")
            
    return documents
