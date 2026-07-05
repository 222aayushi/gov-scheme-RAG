from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Chunks a list of Document objects using RecursiveCharacterTextSplitter.
    Preserves original metadata (source, page, row_id, etc.) on each chunk.
    """
    # Using ~700 char limit with 100 char overlap
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = splitter.split_documents(documents)
    print(f"[Chunking] Generated {len(chunks)} chunks from {len(documents)} source documents.")
    return chunks