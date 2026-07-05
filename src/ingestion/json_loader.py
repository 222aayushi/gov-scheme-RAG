import json
from pathlib import Path
from typing import List
from .document import Document


def load_jsons(directory: Path, logger) -> List[Document]:
    """Reads all JSON files from the target directory and parses them into Documents.
    
    Supports structured Q&A formats specifically and falls back to key-value serialization.
    """
    documents = []
    json_paths = list(directory.glob("*.json"))
    
    logger.info(f"[JSON Loader] Scanning directory: {directory}. Found {len(json_paths)} files.")
    
    for path in json_paths:
        file_name = path.name
        logger.info(f"[JSON Loader] Ingesting: {file_name}")
        try:
            with open(path, mode="r", encoding="utf-8") as f:
                data = json.load(f)
                
            records = data if isinstance(data, list) else [data]
            
            for idx, record in enumerate(records):
                if not isinstance(record, dict):
                    continue
                
                # Check for Q&A pair fields
                if "question" in record and "answer" in record:
                    content = f"Q: {record['question'].strip()}\nA: {record['answer'].strip()}"
                else:
                    # Fallback key-value formatting
                    lines = []
                    for k, v in record.items():
                        lines.append(f"{k}: {v}")
                    content = "\n".join(lines)
                    
                if content.strip():
                    metadata = {
                        "source_file": file_name,
                        "document_type": "json",
                        "record_index": idx
                    }
                    documents.append(Document(content=content, metadata=metadata))
        except Exception as e:
            logger.error(f"[JSON Loader] Error parsing {file_name}: {e}")
            
    return documents
