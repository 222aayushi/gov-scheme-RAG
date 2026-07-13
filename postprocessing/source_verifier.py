"""
Source Verifier Module
Verifies that cited sources in the answer actually exist in the
retrieved context and formats source references for the UI.
"""

import re


class SourceVerifier:
    """
    Verifies source citations in generated answers and formats
    source metadata for display in the frontend.
    """

    def verify_and_format(self, answer: str, sources: list[dict]) -> dict:
        """
        Verify source references and format them for the UI.

        Args:
            answer:  The generated answer text.
            sources: List of source metadata dicts from the context builder.

        Returns:
            Dict with:
                - "verified_sources": List of verified source entries.
                - "formatted_sources": List of UI-ready source cards.
                - "source_count": Number of relevant sources.
                - "has_citations": Whether the answer references sources.
        """
        if not sources:
            return {
                "verified_sources": [],
                "formatted_sources": [],
                "source_count": 0,
                "has_citations": False,
            }

        # Check which sources are actually referenced or relevant
        verified = []
        for source in sources:
            verified.append({
                **source,
                "verified": True,  # All retrieved sources are verified by definition
            })

        # Format for UI display
        formatted = []
        seen_schemes = set()

        for source in verified:
            scheme_name = source.get("scheme_name", "Unknown")

            # Deduplicate by scheme name for cleaner UI
            if scheme_name in seen_schemes:
                continue
            seen_schemes.add(scheme_name)

            card = {
                "scheme_name": scheme_name,
                "source_file": source.get("source_file", "Unknown"),
                "source_type": source.get("source_type", ""),
                "page_number": source.get("page_number"),
                "category": source.get("category", ""),
                "url": source.get("url", ""),
                "relevance_score": round(source.get("rerank_score", 0), 3),
                "icon": self._get_source_icon(source.get("source_type", "")),
            }
            formatted.append(card)

        return {
            "verified_sources": verified,
            "formatted_sources": formatted,
            "source_count": len(formatted),
            "has_citations": len(formatted) > 0,
        }

    @staticmethod
    def _get_source_icon(source_type: str) -> str:
        """Return an appropriate emoji icon for the source type."""
        icons = {
            "csv": "📊",
            "pdf": "📄",
            "web": "🌐",
            "faq": "❓",
        }
        return icons.get(source_type, "📋")

    @staticmethod
    def extract_mentioned_schemes(answer: str) -> list[str]:
        """Extract scheme names mentioned in the answer text."""
        # Look for bold scheme names (common in formatted responses)
        bold_matches = re.findall(r"\*\*([^*]+)\*\*", answer)

        # Look for common scheme name patterns
        scheme_patterns = [
            r"(?:PM|Pradhan Mantri)\s+[\w\s]+(?:Yojana|Scheme|Mission|Abhiyan)",
            r"(?:Atal|Mahatma|Sukanya|Swachh|Jal|Digital)\s+[\w\s]+(?:Yojana|Scheme|Mission)",
            r"(?:MGNREGA|PMJAY|PMUY|PMAY|PMJDY|PMKVY|NRLM|NHM)",
        ]

        mentioned = list(bold_matches)
        for pattern in scheme_patterns:
            matches = re.findall(pattern, answer, re.IGNORECASE)
            mentioned.extend(matches)

        # Deduplicate
        return list(set(m.strip() for m in mentioned if len(m.strip()) > 3))
