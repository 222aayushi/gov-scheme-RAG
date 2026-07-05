import fitz  # PyMuPDF
from pathlib import Path
from typing import List
from .document import Document


def load_pdfs(directory: Path, logger) -> List[Document]:
    """Loads all PDF files from the target directory and extracts page text.
    
    Skips blank pages. Returns a list of Document objects.
    """
    documents = []
    pdf_paths = list(directory.glob("*.pdf"))
    
    logger.info(f"[PDF Loader] Scanning directory: {directory}. Found {len(pdf_paths)} files.")
    
    for path in pdf_paths:
        file_name = path.name
        logger.info(f"[PDF Loader] Extracting pages from: {file_name}")
        try:
            doc = fitz.open(str(path))
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text()
                
                # Check for non-blank pages
                if text and text.strip():
                    metadata = {
                        "source_file": file_name,
                        "document_type": "pdf",
                        "page_number": page_num + 1
                    }
                    documents.append(Document(content=text, metadata=metadata))
            doc.close()
        except Exception as e:
            logger.error(f"[PDF Loader] Error parsing {file_name}: {e}")
            
    return documents
