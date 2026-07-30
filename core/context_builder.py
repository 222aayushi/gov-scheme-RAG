"""
Context Builder Module
Assembles reranked document chunks into a structured prompt context
for the LLM, with source attribution and length management.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MAX_CONTEXT_LENGTH


class ContextBuilder:
    """
    Builds a structured context string from reranked chunks.
    Ensures the context fits within the LLM's context window
    and includes source metadata for citation.
    """

    def build_context(self, reranked_results: list[dict], max_length: int = None) -> dict:
        """
        Build structured context from reranked results.

        Args:
            reranked_results: List of dicts from the reranker, each containing
                              "chunk" (DocumentChunk) and scores.
            max_length:       Optional override for the maximum context character length.

        Returns:
            Dict with:
                - "context_text": Formatted context string for the LLM prompt.
                - "sources": List of source metadata dicts for citations.
                - "num_chunks_used": Number of chunks included.
        """
        if max_length is None:
            max_length = MAX_CONTEXT_LENGTH

        if not reranked_results:
            return {
                "context_text": "No relevant information found in the knowledge base.",
                "sources": [],
                "num_chunks_used": 0,
            }

        # 1. Deduplicate repeated/overlapping chunks
        deduped_results = []
        seen_texts = []
        for res in reranked_results:
            chunk_text = res["chunk"].text.strip()
            norm_text = "".join(c.lower() for c in chunk_text if c.isalnum())
            is_dup = False
            for seen in seen_texts:
                if norm_text in seen:
                    if len(norm_text) >= 0.8 * len(seen):
                        is_dup = True
                        break
                elif seen in norm_text:
                    if len(seen) >= 0.8 * len(norm_text):
                        is_dup = True
                        break
            if not is_dup:
                seen_texts.append(norm_text)
                deduped_results.append(res)

        # 2. Group chunks by scheme name (preserving top relevance order of schemes)
        scheme_groups = {}
        scheme_order = []
        for res in deduped_results:
            scheme = res["chunk"].metadata.get("scheme_name", "Unknown")
            if scheme not in scheme_groups:
                scheme_groups[scheme] = []
                scheme_order.append(scheme)
            scheme_groups[scheme].append(res)

        # Priority dictionary for sections
        section_priority = {
            "Description": 1,
            "Benefits": 2,
            "Eligibility": 3,
            "Documents": 4,
            "Application": 5,
            "Official Website": 6,
            "Ministry": 7,
            "Launched Year": 8,
            "Category": 9,
            "State": 10
        }

        # 3. Sort chunks within each scheme group by section priority and combine
        context_parts = []
        sources = []
        num_chunks_used = 0
        total_length = 0

        for idx, scheme in enumerate(scheme_order):
            group = scheme_groups[scheme]
            # Sort by section priority
            group.sort(key=lambda x: section_priority.get(x["chunk"].metadata.get("section", "Description"), 100))
            
            # Combine chunk texts for this scheme
            scheme_texts = []
            group_sources = []
            for res in group:
                chunk = res["chunk"]
                chunk_text = chunk.text.strip()
                
                # Strip redundant Scheme Name prefix inside the combined block if any
                prefix = f"Scheme Name: {scheme}"
                if chunk_text.startswith(prefix):
                    chunk_text = chunk_text[len(prefix):].strip()
                    if chunk_text.startswith("\n") or chunk_text.startswith(":"):
                        chunk_text = chunk_text[1:].strip()
                
                # Check length limit before adding each chunk
                temp_combined = scheme_texts + [chunk_text]
                temp_entry = f"[Source {idx + 1}] ({scheme}):\n" + "\n\n".join(temp_combined)
                if total_length + len(temp_entry) > max_length:
                    break
                
                scheme_texts.append(chunk_text)
                group_sources.append({
                    "index": num_chunks_used + len(group_sources) + 1,
                    "scheme_name": scheme,
                    "source_file": chunk.metadata.get("source_file", "Unknown"),
                    "source_type": chunk.metadata.get("source_type", "Unknown"),
                    "page_number": chunk.metadata.get("page_number", None),
                    "category": chunk.metadata.get("category", ""),
                    "url": chunk.metadata.get("url", ""),
                    "rerank_score": res.get("rerank_score", 0),
                    "rrf_score": res.get("rrf_score", 0),
                })
                
            if scheme_texts:
                combined_scheme_text = "\n\n".join(scheme_texts)
                entry = f"[Source {idx + 1}] ({scheme}):\n{combined_scheme_text}"
                context_parts.append(entry)
                total_length += len(entry)
                sources.extend(group_sources)
                num_chunks_used += len(scheme_texts)

        context_text = "\n\n".join(context_parts)

        return {
            "context_text": context_text,
            "sources": sources,
            "num_chunks_used": num_chunks_used,
        }

    def build_fallback_response(self, reranked_results: list[dict], query: str) -> str:
        """
        Build a template-based response when Ollama is not available.
        Formats retrieved chunks into a structured answer.

        Args:
            reranked_results: Reranked chunks.
            query: The user's original query.

        Returns:
            A formatted response string.
        """
        if not reranked_results:
            return ("I couldn't find relevant information about your query "
                    "in my knowledge base. Please try rephrasing your question "
                    "or ask about a specific government scheme.")

        # Group information by scheme
        scheme_info = {}
        for result in reranked_results:
            chunk = result["chunk"]
            scheme = chunk.metadata.get("scheme_name", "Unknown")
            if scheme not in scheme_info:
                scheme_info[scheme] = []
            scheme_info[scheme].append(chunk.text)

        # Build response
        response_parts = []

        for scheme, texts in scheme_info.items():
            response_parts.append(f"**{scheme}**")
            combined = " ".join(texts)
            # Take first 800 chars for each scheme
            if len(combined) > 800:
                combined = combined[:800] + "..."
            response_parts.append(combined)
            response_parts.append("")

        response = "\n".join(response_parts)
        return response.strip()
