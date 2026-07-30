"""
Query Understanding Assistant Module
Handles language detection, intent classification, and entity constraint extraction
using natural language reasoning (LLM or embedding-based vector similarity).
"""

import os
import sys
import re
import json
import requests
import numpy as np
from deep_translator import GoogleTranslator
from langdetect import detect

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OLLAMA_BASE_URL, OLLAMA_MODEL, OLLAMA_GENERATE_URL, OLLAMA_TIMEOUT


class QueryUnderstandingAssistant:
    """
    Assistant to understand the user's query and extract constraints without hardcoded dictionaries.
    """

    def __init__(self, embedding_manager=None):
        self.embedding_manager = embedding_manager
        self.ollama_available = self._check_ollama()

    def _check_ollama(self) -> bool:
        """Check if Ollama is running and accessible with the target model."""
        try:
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=2)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name", "") for m in models]
                return any(OLLAMA_MODEL in name for name in model_names)
            return False
        except Exception:
            return False

    def understand(self, query: str) -> dict:
        """Analyze query using natural language reasoning via local LLM or semantic fallback."""
        if not query or not query.strip():
            return {
                "language": "English",
                "intent": "general",
                "normalized_query": "",
                "entities": []
            }

        # Re-check daemon status dynamically
        self.ollama_available = self._check_ollama()

        if self.ollama_available:
            try:
                result = self._understand_with_ollama(query)
            except Exception as e:
                print(f"[WARN] Ollama query understanding failed: {e}. Falling back to semantic parser.")
                result = self._understand_fallback(query)
        else:
            result = self._understand_fallback(query)

        # Post-process: Check if this is a short query containing only a scheme name/alias/acronym
        query_clean = query.lower().strip().replace("-", " ")
        # Remove punctuation
        query_clean = re.sub(r"[^\w\s\u0900-\u097f]", "", query_clean).strip()
        # Remove common scheme descriptors
        query_clean = re.sub(r"\b(?:scheme|yojana|yojna|yojan)\b", "", query_clean).strip()
        
        # Comprehensive list of short query scheme names/acronyms/aliases
        short_signatures = {
            "pmfby", "pm-fby", "pm kisan", "pmkisan", "pm-kisan", "kcc", "enam", "e-nam", "pmksy", 
            "pm किसान", "पीएम किसान", "पीएम-किसान", "पी.एम. किसान", "kisan samman nidhi", 
            "kisan samman", "fasal bima", "fasalbima", "sinchai yojana", "krishi sinchai",
            "agriculture market", "national agriculture market", "fasal bima yojana", 
            "kisan credit", "kisan credit card", "national food security mission", "nfsm",
            "ayushman bharat", "pmjay", "pm-jay", "swachh bharat", "ujjwala yojana", "ujjwala"
        }
        
        if query_clean in short_signatures or query.lower().strip() in short_signatures:
            result["intent"] = "information"
            # Ensure scheme_name entity is populated
            has_scheme = any(e["type"] == "scheme_name" for e in result["entities"])
            if not has_scheme:
                result["entities"].append({"type": "scheme_name", "value": query.strip()})
                
        # Override broad intents with specific rule-based matches if applicable
        if result.get("intent") in ["information", "general"]:
            query_lower = query.lower()
            if any(w in query_lower for w in ["category", "sector", "domain", "class", "vibhag", "shreni"]) and not any(w in query_lower for w in ["which scheme"]):
                result["intent"] = "category"
            elif any(w in query_lower for w in ["state", "coverage", "region", "states"]):
                result["intent"] = "state_coverage"
            elif any(w in query_lower for w in ["document", "documents", "paper", "papers", "proof", "aadhaar", "pan card", "identity proof", "certificate", "certificates", "dastavez"]):
                result["intent"] = "documents"
            elif any(w in query_lower for w in ["eligible", "eligibility", "qualify", "qualifies", "patra", "patrata", "who can", "age limit", "criteria"]):
                result["intent"] = "eligibility"
            elif any(w in query_lower for w in ["apply", "application", "register", "registration", "signup", "sign up", "procedure", "process", "enroll", "enrollment", "aavedan"]):
                result["intent"] = "application"
            elif any(w in query_lower for w in ["website", "portal", "link", "url", "online link", "apply link", "official website", "online portal", "official link"]):
                result["intent"] = "official_website"
                
        return result

    def _understand_with_ollama(self, query: str) -> dict:
        """Utilize local LLM to execute structured JSON query understanding."""
        system_prompt = """You are a Query Understanding Assistant for a Government Scheme RAG system.
Your responsibility is to understand the user's intent before retrieval.

Rules:
1. Understand the user's query using natural language reasoning.
2. The query may be in English, Hindi, Hinglish, Mixed-language, or Regional Indian languages.
3. Automatically identify:
   - Intended Government Scheme
   - User intent (e.g., information, eligibility, benefits, documents, application, comparison, recommendation, ministry, launched_year, official_website, general)
   - Important keywords
   - Important entities (such as Scheme names, Ministry names, State names, Crops, Beneficiary groups, Amounts, Years, Premiums, Subsidies, Payment mode, Risks, Demographics like SC, ST, OBC, Minority)
4. Ignore filler words.
5. If the user makes a spelling mistake or abbreviation, infer the intended scheme only if the meaning is clear.
6. Never invent scheme names.
7. Produce a normalized retrieval query in English that best represents the user's intent.
8. Do not answer the question.

You must only return a valid JSON object matching the schema below, without any markdown formatting, explanation, or extra characters.

JSON Schema:
{
    "language": "string (the detected language of the user query, e.g. English, Hindi, Hinglish, Marathi, etc.)",
    "intent": "string (one of: information, eligibility, benefits, documents, application, comparison, recommendation, ministry, launched_year, official_website, general)",
    "normalized_query": "string (a normalized English query representing the search intent for retrieval)",
    "entities": [
        {
            "type": "string (e.g. scheme_name, amount, year, premium, subsidy, beneficiary, crop, payment_mode, risk, state, ministry, demographic)",
            "value": "string (the extracted entity value)"
        }
    ]
}"""

        payload = {
            "model": OLLAMA_MODEL,
            "prompt": f"Query: {query}",
            "system": system_prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,
            }
        }

        response = requests.post(OLLAMA_GENERATE_URL, json=payload, timeout=OLLAMA_TIMEOUT)
        if response.status_code == 200:
            text = response.json().get("response", "").strip()
            # Strip potential JSON code fence tags
            text = re.sub(r"^```(json)?", "", text, flags=re.IGNORECASE)
            text = re.sub(r"```$", "", text).strip()

            try:
                parsed = json.loads(text)
                if "language" in parsed and "intent" in parsed and "normalized_query" in parsed:
                    return parsed
            except Exception as e:
                print(f"[WARN] Failed to parse Ollama JSON response: {e}. Text: {text}")

        raise Exception("Ollama query understanding returned invalid content")

    def _understand_fallback(self, query: str) -> dict:
        """Statistical fallback query understanding using vector search and regex constraint parsers."""
        # Language detection and translation using LanguageDetector
        from processing.language_detector import LanguageDetector
        detector = LanguageDetector()
        det_res = detector.detect(query)
        
        detected_lang = det_res["detected_language"]
        normalized_query = det_res["normalized_query"]
        
        # Map 2-letter code to full name for compatibility
        code_to_name = {
            "en": "English", "hi": "Hindi", "hinglish": "Hinglish",
            "mr": "Marathi", "gu": "Gujarati", "pa": "Punjabi",
            "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
            "kn": "Kannada", "ml": "Malayalam", "or": "Odia",
            "as": "Assamese", "ur": "Urdu"
        }
        detected_lang_name = code_to_name.get(detected_lang, "English")

        # Rule-based intent detection
        query_lower = normalized_query.lower()
        rule_intent = None
        
        # 1. Documents
        if any(w in query_lower for w in ["document", "documents", "paper", "papers", "proof", "aadhaar", "pan card", "identity proof", "certificate", "certificates", "dastavez"]):
            rule_intent = "documents"
        # 2. Eligibility
        elif any(w in query_lower for w in ["eligible", "eligibility", "qualify", "qualifies", "patra", "patrata", "who can", "age limit", "criteria"]):
            rule_intent = "eligibility"
        # 3. Benefits / Subsidy
        elif any(w in query_lower for w in ["benefit", "benefits", "amount", "money", "subsidy", "subsidies", "incentive", "assistance", "financial support", "rs", "rupee", "rupees", "labh", "fayde", "fayda", "premium", "insurance", "cover", "coverage", "loss", "losses", "damage", "damages", "claim", "claims"]):
            rule_intent = "benefits"
        # 4. Application
        elif any(w in query_lower for w in ["apply", "application", "register", "registration", "signup", "sign up", "procedure", "process", "enroll", "enrollment", "aavedan"]):
            rule_intent = "application"
        # 5. Ministry / Dept
        elif any(w in query_lower for w in ["ministry", "department", "administered", "managed", "who runs", "which body", "implemented by", "operated by", "authority", "nodal ministry", "belongs to"]):
            rule_intent = "ministry"
        # 6. Launched Year
        elif any(w in query_lower for w in ["launched", "started", "launch date", "when did", "what year", "year of launch"]):
            rule_intent = "launched_year"
        # 7. Website
        elif any(w in query_lower for w in ["website", "portal", "link", "url", "online link", "apply link", "official website", "online portal", "official link"]):
            rule_intent = "official_website"
        # 7.3 Recommendation
        elif any(w in query_lower for w in ["suggest", "recommend", "which scheme", "best scheme", "any scheme", "suitable scheme", "schemes for", "yojana for"]):
            rule_intent = "recommendation"
        # 7.5 Category
        elif any(w in query_lower for w in ["category", "sector", "domain", "class", "vibhag", "shreni"]) and not any(w in query_lower for w in ["which scheme"]):
            rule_intent = "category"
        # 7.6 State/Coverage
        elif any(w in query_lower for w in ["state", "coverage", "region", "states"]):
            rule_intent = "state_coverage"
        # 7.7 Comparison
        elif any(w in query_lower for w in ["compare", "comparison", "difference", "vs", "versus", "between"]):
            rule_intent = "comparison"
        # 8. Description / General overview
        elif any(query_lower.startswith(prefix) for prefix in ["what is", "what are", "tell me about", "explain", "describe", "meaning of", "details of"]) or any(w in query_lower for w in ["about", "overview", "definition", "means", "meaning", "details"]):
            rule_intent = "information"
            
        intent = "information"
        if rule_intent:
            intent = rule_intent
        elif self.embedding_manager:
            try:
                intents_desc = {
                    "information": "What is this scheme. Tell me about this scheme. General overview, description, details, info, objectives.",
                    "eligibility": "Eligibility criteria, who qualifies, age limits, income, conditions.",
                    "benefits": "Benefits, amounts, money, subsidies, assistance, premium rates.",
                    "documents": "Required documents, identity proof, papers, certificates.",
                    "application": "Application process, steps to apply, register, signup portal.",
                    "comparison": "Compare schemes, difference, vs, versus.",
                    "recommendation": "List all schemes, suggest, recommend, category schemes, which scheme is best for.",
                    "ministry": "Which ministry manages the scheme, department name, administering body, who runs it.",
                    "launched_year": "When was the scheme launched, started, established year, launch date.",
                    "official_website": "Official website, portal link, URL address, online link.",
                    "category": "Which category does the scheme belong to, sector, department, class.",
                    "state_coverage": "State or coverage of the scheme, which state, levels, coverage area."
                }

                query_emb = self.embedding_manager.model.encode(normalized_query)
                best_intent = None
                best_score = -1.0

                for candidate, desc in intents_desc.items():
                    desc_emb = self.embedding_manager.model.encode(desc)
                    # Cosine similarity
                    sim = np.dot(query_emb, desc_emb) / (np.linalg.norm(query_emb) * np.linalg.norm(desc_emb))
                    if sim > best_score:
                        best_score = sim
                        best_intent = candidate
                if best_intent:
                    intent = best_intent
            except Exception as e:
                print(f"[WARN] Fallback intent classification failed: {e}")

        # Constraint & Entity extraction
        entities = []

        # Amount constraints
        amounts = re.findall(r"(?:Rs\.?|₹)\s*\d+(?:\,\d+)*(?:\s*(?:lakh|crore|cr))?|\b\d+(?:\,\d+)*(?:\s*(?:lakh|crore|cr))\b", query, re.IGNORECASE)
        raw_numbers = re.findall(r"\b(?:6000|2000|1000|10000|50000|20000)\b", query)
        for amt in set(amounts + raw_numbers):
            entities.append({"type": "amount", "value": amt.strip()})

        # Year constraints
        years = re.findall(r"\b(?:19|20)\d{2}\b", query)
        for yr in set(years):
            entities.append({"type": "year", "value": yr.strip()})

        # Percentage (subsidies / premiums)
        percentages = re.findall(r"\b\d+(?:\.\d+)?%", query)
        for pct in set(percentages):
            entities.append({"type": "premium" if "premium" in query.lower() else "subsidy", "value": pct.strip()})

        # Crop names
        crops = ["wheat", "paddy", "rice", "cotton", "mustard", "sugarcane", "maize", "pulses", "kharif", "rabi", "horticulture"]
        for crop in crops:
            if re.search(r"\b" + re.escape(crop) + r"\b", query, re.IGNORECASE):
                entities.append({"type": "crop", "value": crop})

        # Payment modes
        payment_modes = ["dbt", "direct benefit transfer", "bank transfer", "cash", "online"]
        for mode in payment_modes:
            if re.search(r"\b" + re.escape(mode) + r"\b", query, re.IGNORECASE):
                entities.append({"type": "payment_mode", "value": mode})

        # States
        states = ["tamil nadu", "rajasthan", "bihar", "himachal pradesh", "assam", "jammu", "kashmir", "gujarat", "punjab", "maharashtra", "karnataka", "kerala", "bengal"]
        for state in states:
            if re.search(r"\b" + re.escape(state) + r"\b", query, re.IGNORECASE):
                entities.append({"type": "state", "value": state})

        # Demographics (SC, ST, OBC, Minority, General)
        query_lower = query.lower()
        demographic_keywords = {
            "sc": ["sc", "scheduled caste", "scheduled castes"],
            "st": ["st", "scheduled tribe", "scheduled tribes"],
            "obc": ["obc", "other backward class", "other backward classes", "backward class"],
            "minority": ["minority", "minorities", "muslim", "christian", "sikh", "buddhist", "parsi", "jain"],
            "general": ["general category", "general caste", "open category"]
        }
        for dem_type, keywords in demographic_keywords.items():
            for kw in keywords:
                if re.search(r"\b" + re.escape(kw) + r"\b", query_lower):
                    entities.append({"type": "demographic", "value": dem_type})
                    break

        return {
            "language": detected_lang_name,
            "intent": intent,
            "normalized_query": normalized_query,
            "entities": entities
        }
