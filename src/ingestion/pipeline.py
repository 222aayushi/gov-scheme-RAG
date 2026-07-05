import os
import json
import logging
from pathlib import Path
from typing import List

from .pdf_loader import load_pdfs
from .csv_loader import load_csvs
from .json_loader import load_jsons
from .txt_loader import load_txts
from .cleaner import clean_text
from .metadata import extract_scheme_name, extract_language


def setup_logger(project_root: Path) -> logging.Logger:
    """Configures a file-based logger in logs/ingestion.log."""
    log_dir = project_root / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / "ingestion.log"
    
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler.setFormatter(formatter)
    
    logger = logging.getLogger("ingestion_pipeline")
    logger.setLevel(logging.INFO)
    
    if not logger.handlers:
        logger.addHandler(file_handler)
        
    return logger


def run_ingestion_pipeline(project_root: Path):
    """Executes the master pipeline to ingest, clean, and unify raw dataset formats."""
    logger = setup_logger(project_root)
    logger.info("Initializing Data Ingestion Pipeline...")
    
    raw_dir = project_root / "data" / "raw"
    pdf_dir = raw_dir / "pdfs"
    csv_dir = raw_dir / "csv"
    json_dir = raw_dir / "json"
    txt_dir = raw_dir / "txt"
    processed_dir = project_root / "data" / "processed"
    
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Ingest PDFs
    logger.info("Ingesting PDFs...")
    pdf_docs = []
    try:
        pdf_docs = load_pdfs(pdf_dir, logger)
    except Exception as e:
        logger.error(f"Failed to ingest PDFs: {e}")
        
    # 2. Ingest CSVs
    logger.info("Ingesting CSVs...")
    csv_docs = []
    try:
        csv_docs = load_csvs(csv_dir, logger)
    except Exception as e:
        logger.error(f"Failed to ingest CSVs: {e}")
        
    # 3. Ingest JSONs
    logger.info("Ingesting JSONs...")
    json_docs = []
    try:
        json_docs = load_jsons(json_dir, logger)
    except Exception as e:
        logger.error(f"Failed to ingest JSONs: {e}")
        
    # 4. Ingest TXTs
    logger.info("Ingesting TXTs...")
    txt_docs = []
    try:
        txt_docs = load_txts(txt_dir, logger)
    except Exception as e:
        logger.error(f"Failed to ingest TXTs: {e}")
        
    raw_documents = pdf_docs + csv_docs + json_docs + txt_docs
    logger.info(f"Loaded {len(raw_documents)} raw document sections/rows. Starting normalization and metadata mapping...")
    
    processed_docs = []
    
    for doc in raw_documents:
        try:
            content = doc.content
            meta = doc.metadata
            
            # Clean text
            cleaned_content = clean_text(content)
            if not cleaned_content:
                continue
                
            source_file = meta.get("source_file", "unknown")
            doc_type = meta.get("document_type", "unknown")
            
            # Infer scheme name and language code
            scheme_name = extract_scheme_name(source_file)
            language = extract_language(cleaned_content)
            
            enriched_metadata = {
                "source_file": source_file,
                "document_type": doc_type,
                "scheme_name": scheme_name,
                "language": language
            }
            
            # Carry over extra metadata attributes (like page_number or row_index)
            for k, v in meta.items():
                if k not in enriched_metadata:
                    enriched_metadata[k] = v
                    
            processed_docs.append({
                "content": cleaned_content,
                "metadata": enriched_metadata
            })
        except Exception as e:
            logger.error(f"Error processing document from {meta.get('source_file', 'unknown')}: {e}")
            
    # Save to data/processed/documents.json
    output_path = processed_dir / "documents.json"
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(processed_docs, f, indent=2, ensure_ascii=False)
        logger.info(f"Ingestion successful. Saved {len(processed_docs)} records to {output_path}")
    except Exception as e:
        logger.error(f"Failed to write processed output to {output_path}: {e}")
        
    # Print statistics report to terminal
    print(f"Total PDFs loaded: {len(pdf_docs)}")
    print(f"Total CSV rows processed: {len(csv_docs)}")
    print(f"Total JSON records processed: {len(json_docs)}")
    print(f"Total TXT documents processed: {len(txt_docs)}")
    print()
    print(f"Total Documents Created: {len(processed_docs)}")
