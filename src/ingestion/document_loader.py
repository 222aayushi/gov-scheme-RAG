from pathlib import Path
import csv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from ingestion.chunking import chunk_documents

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_ROOT = PROJECT_ROOT / "data doc"


def load_csv_documents(csv_path: Path) -> list[Document]:
    documents = []
    parent_folder = csv_path.parent.name
    base_name = csv_path.stem.replace("_", " ")
    context_title = f"{parent_folder} - {base_name}"
    
    try:
        with open(csv_path, mode="r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            headers = [h.strip() if h else "" for h in reader.fieldnames] if reader.fieldnames else []
            
            # Identify if this CSV has scheme details columns
            scheme_name_col = None
            for h in headers:
                if h.lower() in ["scheme_name", "scheme name", "title", "name"]:
                    scheme_name_col = h
                    break
            
            for row_idx, row in enumerate(reader):
                clean_row = {k.strip(): v.strip() for k, v in row.items() if k and v}
                if not clean_row:
                    continue
                
                if scheme_name_col and scheme_name_col in clean_row:
                    scheme_name = clean_row[scheme_name_col]
                    
                    # Group key columns into smaller, context-preserving documents
                    sections_mapping = {
                        "details": "Details/Description",
                        "benefits": "Benefits/Assistance",
                        "eligibility": "Eligibility Criteria",
                        "application": "How to Apply",
                        "documents": "Required Documents"
                    }
                    
                    for key, section_label in sections_mapping.items():
                        if key in clean_row and clean_row[key]:
                            content = f"In {context_title}, for scheme '{scheme_name}': {section_label}: {clean_row[key]}"
                            documents.append(Document(
                                page_content=content,
                                metadata={
                                    "source": str(csv_path),
                                    "row": row_idx,
                                    "type": "csv",
                                    "scheme": scheme_name,
                                    "section": key
                                }
                            ))
                            
                    # Other metadata fields (e.g. category, tags, level)
                    other_parts = []
                    for k, v in clean_row.items():
                        if k.lower() not in ["scheme_name", "scheme name", "title", "name", "details", "benefits", "eligibility", "application", "documents", "slug"]:
                            other_parts.append(f"{k} is {v}")
                    if other_parts:
                        content = f"In {context_title}, for scheme '{scheme_name}': " + ", ".join(other_parts) + "."
                        documents.append(Document(
                            page_content=content,
                            metadata={
                                    "source": str(csv_path),
                                    "row": row_idx,
                                    "type": "csv",
                                    "scheme": scheme_name,
                                    "section": "metadata"
                            }
                        ))
                else:
                    # Generic fallback: serialize all fields in a single line
                    parts = []
                    for key, val in clean_row.items():
                        parts.append(f"{key} is {val}")
                    
                    if parts:
                        content = f"In {context_title}: " + ", ".join(parts) + "."
                        documents.append(Document(
                            page_content=content,
                            metadata={
                                "source": str(csv_path),
                                "row": row_idx,
                                "type": "csv",
                            }
                        ))
    except Exception as e:
        print(f"Error loading CSV {csv_path}: {e}")
        
    return documents


def load_all_documents() -> list[Document]:
    all_docs = []
    
    # Load PDFs
    pdf_count = 0
    for pdf_path in DATA_ROOT.rglob("*.pdf"):
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        # Ensure metadata has 'source' key and standard properties
        for doc in docs:
            doc.metadata["source"] = str(pdf_path)
            doc.metadata["type"] = "pdf"
        all_docs.extend(docs)
        pdf_count += 1
    
    print(f"Loaded {pdf_count} PDF files.")
    
    # Load CSVs
    csv_count = 0
    csv_docs_count = 0
    for csv_path in DATA_ROOT.rglob("*.csv"):
        docs = load_csv_documents(csv_path)
        all_docs.extend(docs)
        csv_count += 1
        csv_docs_count += len(docs)
    
    print(f"Loaded {csv_count} CSV files containing {csv_docs_count} row documents.")
    print("Total pages/documents loaded:", len(all_docs))
    
    return all_docs
