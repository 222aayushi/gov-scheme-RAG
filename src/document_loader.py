import json
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from csv_loader import load_csv_documents

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data doc"

def load_json_documents(json_path: Path) -> list[Document]:
    """
    Loads FAQ items from a JSON file.
    Expects a list of objects with 'question' and 'answer' fields.
    """
    docs = []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for idx, item in enumerate(data):
            q = item.get("question", "")
            a = item.get("answer", "")
            if q or a:
                text = f"Question: {q}\nAnswer: {a}"
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": json_path.name,
                            "faq_id": idx
                        }
                    )
                )
    except Exception as e:
        print(f"[Document Loader] Error loading JSON {json_path.name}: {e}")
    return docs

def load_txt_documents(txt_path: Path) -> list[Document]:
    """
    Loads raw text file content as a single Document.
    """
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            return [
                Document(
                    page_content=text,
                    metadata={
                        "source": txt_path.name
                    }
                )
            ]
    except Exception as e:
        print(f"[Document Loader] Error loading TXT {txt_path.name}: {e}")
    return []

def load_all_documents() -> list[Document]:
    """
    Scans the 'data doc/' directory for PDF, CSV, JSON, and TXT files,
    loads them into Document objects, and returns them as a single list.
    """
    all_docs = []
    
    if not DATA_ROOT.exists():
        print(f"[Document Loader] Data directory does not exist: {DATA_ROOT}")
        return all_docs

    # 1. Scan for PDFs
    for pdf_path in DATA_ROOT.rglob("*.pdf"):
        try:
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()
            for doc in docs:
                doc.metadata["source"] = pdf_path.name
            all_docs.extend(docs)
            print(f"[Document Loader] Loaded PDF: {pdf_path.name} ({len(docs)} pages)")
        except Exception as e:
            print(f"[Document Loader] Error loading PDF {pdf_path.name}: {e}")
                
    # 2. Scan for CSVs
    for csv_path in DATA_ROOT.rglob("*.csv"):
        try:
            if csv_path.name.startswith("._") or csv_path.name.startswith("~"):
                continue
            docs = load_csv_documents(csv_path)
            all_docs.extend(docs)
            print(f"[Document Loader] Loaded CSV: {csv_path.name} ({len(docs)} rows)")
        except Exception as e:
            print(f"[Document Loader] Error loading CSV {csv_path.name}: {e}")
            
    # 3. Scan for JSON files
    for json_path in DATA_ROOT.rglob("*.json"):
        try:
            if json_path.name.startswith("._") or json_path.name.startswith("~"):
                continue
            docs = load_json_documents(json_path)
            all_docs.extend(docs)
            print(f"[Document Loader] Loaded JSON: {json_path.name} ({len(docs)} FAQs)")
        except Exception as e:
            print(f"[Document Loader] Error loading JSON {json_path.name}: {e}")

    # 4. Scan for TXT files
    for txt_path in DATA_ROOT.rglob("*.txt"):
        try:
            if txt_path.name.startswith("._") or txt_path.name.startswith("~"):
                continue
            docs = load_txt_documents(txt_path)
            all_docs.extend(docs)
            print(f"[Document Loader] Loaded TXT: {txt_path.name} (1 overview)")
        except Exception as e:
            print(f"[Document Loader] Error loading TXT {txt_path.name}: {e}")
                
    print(f"[Document Loader] Total documents loaded: {len(all_docs)}")
    return all_docs