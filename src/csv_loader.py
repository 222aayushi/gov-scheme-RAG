import pandas as pd
from pathlib import Path
from langchain_core.documents import Document

def load_csv_documents(csv_path: Path) -> list[Document]:
    """
    Loads all rows in a CSV file as Document objects.
    Preserves document metadata (source filename and row ID) on each.
    """
    df = pd.read_csv(csv_path)
    docs = []
    
    source_name = csv_path.name
    
    # Try to identify scheme name if there is a header containing 'scheme'
    scheme_col = None
    for col in df.columns:
        if "scheme" in col.lower():
            scheme_col = col
            break

    for idx, row in df.iterrows():
        text_parts = []
        for col in df.columns:
            val = row[col]
            if pd.notna(val):
                text_parts.append(f"{col}: {val}")
                
        text = "\n".join(text_parts)
        
        metadata = {
            "source": source_name,
            "row_id": idx
        }
        if scheme_col and pd.notna(row[scheme_col]):
            metadata["scheme"] = str(row[scheme_col])
            
        docs.append(Document(page_content=text, metadata=metadata))
        
    return docs
