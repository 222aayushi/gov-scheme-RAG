"""
Document Loader Module
Handles ingestion and chunking of PDF documents and CSV datasets.
Each chunk retains metadata (source, page, scheme name, category) for
downstream filtering and source verification.
"""

import os
import re
import pickle
import pandas as pd

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

from langchain_text_splitters import RecursiveCharacterTextSplitter

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CSV_DIR, PDF_DIR, CHUNK_SIZE, CHUNK_OVERLAP, SEPARATORS

    
)


class DocumentChunk:
    """Represents a single chunk of text with its metadata."""

    def __init__(self, text, metadata=None):
        self.text = text
        self.metadata = metadata or {}

    def __repr__(self):
        src = self.metadata.get("source_file", "unknown")
        scheme = self.metadata.get("scheme_name", "unknown")
        
        return f"DocumentChunk(scheme='{scheme}', source='{src}', len={len(self.text)})"


class DocumentLoader:
    """
    Loads documents from CSV and PDF sources, then chunks them
    for downstream embedding and retrieval.
    """

    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=SEPARATORS,
            length_function=len,
        )
        self.chunks: list[DocumentChunk] = []
        self.scheme_names: list[str] = []
        self.schemes_with_slugs: list[dict] = []

    # ── CSV Ingestion ────────────────────────────────────────────────────

    def load_csv(self, csv_path: str) -> list[DocumentChunk]:
        """Load a CSV file and convert each row into document chunks."""
        try:
            df = pd.read_csv(csv_path, encoding="utf-8")
        except Exception:
            # Fallback: use Python engine which handles edge cases better
            try:
                df = pd.read_csv(
                    csv_path,
                    encoding="utf-8",
                    engine="python",
                    on_bad_lines="warn",
                )
            except Exception as e:
                print(f"[ERROR] Failed to parse CSV {csv_path}: {e}")
                return []
        chunks = []

        for _, row in df.iterrows():
            scheme_name = str(row.get("scheme_name", "Unknown Scheme"))
            self.scheme_names.append(scheme_name)

            slug = row.get("slug")
            self.schemes_with_slugs.append({
                "name": scheme_name,
                "slug": str(slug) if pd.notna(slug) else None
            })

            # Support category/schemeCategory
            category = row.get("category") if pd.notna(row.get("category")) else row.get("schemeCategory")
            # Support state/level
            state = row.get("state") if pd.notna(row.get("state")) else row.get("level")

            # Group columns by canonical section names
            fields = {
                "Description": row.get("description") if pd.notna(row.get("description")) else row.get("details"),
                "Benefits": row.get("benefits"),
                "Eligibility": row.get("eligibility"),
                "Application": row.get("application"),
                "Documents": row.get("documents"),
                "Official Website": row.get("url"),
                "Ministry": row.get("ministry"),
                "Launched Year": row.get("launched_year"),
                "Category": category,
                "State": state
            }

            base_metadata = {
                "source_file": os.path.basename(csv_path),
                "source_type": "csv",
                "scheme_name": scheme_name,
                "ministry": str(row.get("ministry", "")),
                "category": str(category) if pd.notna(category) else "",
                "state": str(state) if pd.notna(state) else "",
                "url": str(row.get("url", "")),
            }

            for section_name, val in fields.items():
                if pd.notna(val) and str(val).strip():
                    val_str = str(val).strip()
                    # Prepend scheme name and section label to give clean semantic context
                    full_text = f"Scheme Name: {scheme_name}\n{section_name}: {val_str}"
                    
                    metadata = {
                        **base_metadata,
                        "section": section_name
                    }
                    
                    # Split each section separately
                    text_chunks = self.splitter.split_text(full_text)
                    for i, chunk_text in enumerate(text_chunks):
                        chunk_meta = {**metadata, "chunk_index": i}
                        chunks.append(DocumentChunk(text=chunk_text, metadata=chunk_meta))

        return chunks

    # ── PDF Ingestion ────────────────────────────────────────────────────

    def load_pdf(self, pdf_path: str) -> list[DocumentChunk]:
        """Load a PDF file and extract text page by page, then chunk."""
        if fitz is None:
            print(f"[WARN] PyMuPDF not installed. Skipping PDF: {pdf_path}")
            return []

        chunks = []
        filename = os.path.basename(pdf_path)

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"[ERROR] Failed to open PDF {pdf_path}: {e}")
            return []

        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text("text")

            if not text or len(text.strip()) < 20:
                continue

            # Clean the text
            text = self._clean_text(text)

            metadata = {
                "source_file": filename,
                "source_type": "pdf",
                "page_number": page_num + 1,
                "scheme_name": self._extract_scheme_name(text, filename),
                "category": "",
                "state": "",
                "section": "Description",
            }

            text_chunks = self.splitter.split_text(text)
            for i, chunk_text in enumerate(text_chunks):
                chunk_meta = {**metadata, "chunk_index": i}
                chunks.append(DocumentChunk(text=chunk_text, metadata=chunk_meta))

        doc.close()
        return chunks

    # ── Batch Loading ────────────────────────────────────────────────────

    def load_all(self) -> list[DocumentChunk]:
        """Load all documents from CSV and PDF directories."""
        self.chunks = []
        self.scheme_names = []
        self.schemes_with_slugs = []

        # Load CSVs
        if os.path.exists(CSV_DIR):
            for fname in os.listdir(CSV_DIR):
                if fname.endswith(".csv"):
                    csv_path = os.path.join(CSV_DIR, fname)
                    print(f"[INFO] Loading CSV: {fname}")
                    csv_chunks = self.load_csv(csv_path)
                    self.chunks.extend(csv_chunks)
                    print(f"  → {len(csv_chunks)} chunks created")

        # Load PDFs
        if os.path.exists(PDF_DIR):
            for fname in os.listdir(PDF_DIR):
                if fname.lower().endswith(".pdf"):
                    # Skip the specific truncated database export PDF to avoid index pollution
                    if fname.startswith("media__17830496") or fname == "media__1783049604112.pdf":
                        print(f"[INFO] Skipping truncated database export PDF: {fname} (already fully covered by updated_data.csv)")
                        continue
                    pdf_path = os.path.join(PDF_DIR, fname)
                    print(f"[INFO] Loading PDF: {fname}")
                    pdf_chunks = self.load_pdf(pdf_path)
                    self.chunks.extend(pdf_chunks)
                    print(f"  → {len(pdf_chunks)} chunks created")

        # Deduplicate scheme names
        self.scheme_names = list(set(self.scheme_names))

        print(f"\n[INFO] Total chunks loaded: {len(self.chunks)}")
        print(f"[INFO] Unique schemes found: {len(self.scheme_names)}")

        return self.chunks

    # ── Helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _clean_text(text: str) -> str:
        """Clean extracted text by removing excessive whitespace."""
        # Remove multiple newlines
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Remove excessive spaces
        text = re.sub(r" {2,}", " ", text)
        # Strip
        text = text.strip()
        return text

    @staticmethod
    def _extract_scheme_name(text: str, filename: str) -> str:
        """Attempt to extract scheme name from PDF text or filename."""
        # Try to find scheme name from first line
        lines = text.strip().split("\n")
        for line in lines[:5]:
            line = line.strip()
            if len(line) > 10 and len(line) < 150:
                return line
        # Fallback to filename
        name = os.path.splitext(filename)[0]
        return name.replace("_", " ").replace("-", " ").title()
