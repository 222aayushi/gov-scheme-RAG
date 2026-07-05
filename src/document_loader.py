from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from csv_loader import load_csv_documents

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data doc"
DATA_ALT = PROJECT_ROOT / "data"

def load_all_documents() -> list[Document]:
    """
    Scans the data directories for PDF and CSV files,
    loads them into Document objects, and returns them as a single list.
    """
    all_docs = []
    
    # 1. Scan for PDFs
    for data_dir in (DATA_ROOT, DATA_ALT):
        if not data_dir.exists():
            continue
        for pdf_path in data_dir.rglob("*.pdf"):
            try:
                loader = PyPDFLoader(str(pdf_path))
                docs = loader.load()
                # PyPDFLoader returns Document object. We make sure metadata has the correct relative name
                for doc in docs:
                    doc.metadata["source"] = pdf_path.name
                all_docs.extend(docs)
                print(f"[Document Loader] Loaded PDF: {pdf_path.name} ({len(docs)} pages)")
            except Exception as e:
                print(f"[Document Loader] Error loading PDF {pdf_path.name}: {e}")
                
    # 2. Scan for CSVs
    for data_dir in (DATA_ROOT, DATA_ALT):
        if not data_dir.exists():
            continue
        for csv_path in data_dir.rglob("*.csv"):
            try:
                # Skip temp/corrupted CSV files
                if csv_path.name.startswith("._") or csv_path.name.startswith("~"):
                    continue
                docs = load_csv_documents(csv_path)
                all_docs.extend(docs)
                print(f"[Document Loader] Loaded CSV: {csv_path.name} ({len(docs)} rows)")
            except Exception as e:
                print(f"[Document Loader] Error loading CSV {csv_path.name}: {e}")
                
    print(f"[Document Loader] Total documents loaded: {len(all_docs)}")
    return all_docs