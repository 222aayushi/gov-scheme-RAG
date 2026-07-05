import re
from langchain_core.documents import Document

def preprocess_documents(docs: list[Document]) -> list[Document]:
    """
    Cleans and normalizes the raw documents:
    - Collapses multiple spaces and newlines.
    - Strips leading/trailing whitespace.
    - Filters out empty or near-empty pages (content length < 10).
    - Normalizes characters and basic encodings.
    """
    cleaned_docs = []
    
    for doc in docs:
        text = doc.page_content or ""
        
        # 1. Normalize character encodings and remove weird unicode characters
        text = text.encode("utf-8", errors="ignore").decode("utf-8")
        
        # 2. Collapse contiguous whitespaces and newlines
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n+", "\n", text)
        text = text.strip()
        
        # 3. Filter out boilerplate headers/footers if empty/near-empty
        if len(text) < 10:
            continue
            
        # Create a new document with cleaned text and copied metadata
        cleaned_docs.append(
            Document(page_content=text, metadata=doc.metadata.copy())
        )
        
    print(f"[Preprocessing] Cleaned document count: {len(cleaned_docs)} (original: {len(docs)})")
    return cleaned_docs
