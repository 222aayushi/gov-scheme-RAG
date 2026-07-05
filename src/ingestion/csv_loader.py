import csv
from pathlib import Path
from typing import List
from .document import Document


def load_csvs(directory: Path, logger) -> List[Document]:
    """Reads all CSV files from the target directory and converts each row into a Document.
    
    Returns a list of Document objects.
    """
    documents = []
    csv_paths = list(directory.glob("*.csv"))
    
    logger.info(f"[CSV Loader] Scanning directory: {directory}. Found {len(csv_paths)} files.")
    
    for path in csv_paths:
        file_name = path.name
        logger.info(f"[CSV Loader] Ingesting: {file_name}")
        try:
            with open(path, mode="r", encoding="utf-8-sig") as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames or []
                
                for row_idx, row in enumerate(reader):
                    lines = []
                    for key in headers:
                        if key:
                            val = row.get(key)
                            if val is not None and val.strip():
                                clean_key = key.replace("_", " ").strip().title()
                                lines.append(f"{clean_key}: {val.strip()}")
                                
                    if lines:
                        content = "\n".join(lines)
                        metadata = {
                            "source_file": file_name,
                            "document_type": "csv",
                            "row_index": row_idx
                        }
                        documents.append(Document(content=content, metadata=metadata))
        except Exception as e:
            logger.error(f"[CSV Loader] Error parsing {file_name}: {e}")
            
    return documents
