"""
Intent Recognizer Module
Rule-based intent classification for government scheme queries.
Classifies user intent to guide retrieval filtering and response formatting.
"""

import re


# Intent definitions with keyword patterns
INTENT_PATTERNS = {
    "eligibility": {
        "keywords": [
            "eligible", "eligibility", "qualify", "qualified", "who can",
            "criteria", "requirement", "who is eligible", "can i apply",
            "am i eligible", "patra", "yogya", "conditions for", "who qualifies",
            "minimum age", "maximum age", "income limit", "income criteria",
        ],
        "description": "User is asking about eligibility criteria for a scheme",
    },
    "benefits": {
        "keywords": [
            "benefit", "benefits", "how much", "amount", "money",
            "what do i get", "what will i receive", "incentive", "subsidy",
            "financial", "assistance", "support", "labh", "faayda",
            "grant", "stipend", "allowance", "compensation", "coverage",
            "how much money", "kya milega", "kitna", "premium",
            "insurance", "cover", "loss", "losses", "damage", "damages", "claim", "claims",
        ],
        "description": "User is asking about the benefits or financial aspects",
    },
    "application": {
        "keywords": [
            "apply", "application", "how to apply", "register", "registration",
            "enroll", "enrollment", "sign up", "signup", "process",
            "procedure", "steps", "aavedan", "where to apply", "online apply",
            "offline apply", "form", "how to register",
        ],
        "description": "User is asking about the application process",
    },
    "documents": {
        "keywords": [
            "document", "documents", "paper", "papers", "card", "aadhaar", "required",
            "identity proof", "id proof", "certificate", "certificates", "dastavez",
            "what documents", "which documents", "documents required"
        ],
        "description": "User is asking about the documents required for a scheme",
    },
    "ministry": {
        "keywords": [
            "ministry", "managed by", "administered by", "department", "who runs",
            "which ministry", "under which", "ministry name", "department name",
            "vibhaag", "mantralaya", "implemented by", "operated by", "authority",
            "nodal ministry", "belongs to", "belongs to ministry"
        ],
        "description": "User is asking about the managing ministry or department of a scheme",
    },
    "launched_year": {
        "keywords": [
            "launched", "started", "launch date", "start date", "when did",
            "when was", "year of launch", "launched year", "established",
            "kab shuru", "kab shuru hua", "shuruat", "launch year"
        ],
        "description": "User is asking when the scheme was launched or started",
    },
    "official_website": {
        "keywords": [
            "website", "portal", "url", "link", "official website", "online portal",
            "website link", "web portal", "site", "online link", "apply link",
            "official link", "portal link"
        ],
        "description": "User is asking for the official website or link of a scheme",
    },
    "information": {
        "keywords": [
            "what is", "tell me about", "explain", "describe", "details",
            "information", "overview", "summary", "about", "kya hai",
            "batao", "bataiye", "jankari", "vivaran", "introduction",
            "objective", "aim", "purpose",
        ],
        "description": "User wants general information about a scheme",
    },
    "comparison": {
        "keywords": [
            "compare", "comparison", "difference", "vs", "versus",
            "better", "which is better", "similar", "same", "different",
            "contrast", "distinguish",
        ],
        "description": "User wants to compare two or more schemes",
    },
    "recommendation": {
        "keywords": [
            "suggest", "recommend", "which scheme", "best scheme",
            "suitable", "right scheme", "scheme for me", "available schemes",
            "what schemes", "list schemes", "show schemes", "options",
            "available for", "schemes for farmer", "schemes for women",
            "schemes for student", "for women", "for female", "for girls", "for girl",
            "for farmer", "for farmers", "for agriculture", "for student", "for students",
            "for child", "for children", "for senior", "for pension", "applicable for",
            "applicable to", "any scheme", "any schemes", "are available", "related scheme",
            "related schemes"
        ],
        "description": "User wants scheme recommendations",
    },
    "status": {
        "keywords": [
            "status", "check status", "track", "tracking", "where is",
            "payment status", "application status", "when will",
            "disbursement", "received", "pending",
        ],
        "description": "User is asking about application or payment status",
    },
}


class IntentRecognizer:
    """
    Rule-based intent classifier for government scheme queries.
    Returns the most likely intent along with confidence score.
    """

    def recognize(self, query: str) -> dict:
        """
        Classify the intent of a user query.

        Args:
            query: The user's query string.

        Returns:
            Dict with:
                - "intent": The classified intent label.
                - "confidence": Confidence score (0-1).
                - "description": Human-readable description.
                - "all_intents": Dict of all intent scores.
        """
        query_lower = query.lower().strip()

        if not query_lower:
            return {
                "intent": "information",
                "confidence": 0.3,
                "description": "Default: general information query",
                "all_intents": {},
            }

        # Score each intent
        intent_scores = {}
        for intent_name, intent_data in INTENT_PATTERNS.items():
            score = 0
            matched_keywords = []

            for keyword in intent_data["keywords"]:
                if keyword in query_lower:
                    # Longer keywords get higher weight
                    weight = len(keyword.split())
                    score += weight
                    matched_keywords.append(keyword)

            intent_scores[intent_name] = {
                "score": score,
                "matched_keywords": matched_keywords,
            }

        # Find the best intent
        best_intent = max(intent_scores.items(), key=lambda x: x[1]["score"])
        best_name = best_intent[0]
        best_score = best_intent[1]["score"]

        # Normalize confidence
        total_score = sum(v["score"] for v in intent_scores.values())
        if total_score > 0:
            confidence = best_score / total_score
        else:
            confidence = 0.3  # Default low confidence

        # If no keywords matched, default to "information"
        if best_score == 0:
            return {
                "intent": "information",
                "confidence": 0.3,
                "description": INTENT_PATTERNS["information"]["description"],
                "all_intents": {k: v["score"] for k, v in intent_scores.items()},
            }

        return {
            "intent": best_name,
            "confidence": min(confidence, 1.0),
            "description": INTENT_PATTERNS[best_name]["description"],
            "matched_keywords": best_intent[1]["matched_keywords"],
            "all_intents": {k: v["score"] for k, v in intent_scores.items()},
        }
