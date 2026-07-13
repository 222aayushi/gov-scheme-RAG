"""
Query Reformulator Module
Expands and normalizes user queries to improve retrieval accuracy.
Handles abbreviation expansion, scheme name normalization, and
intent-based query augmentation.
"""

import re


# Common abbreviations in the government schemes domain
ABBREVIATIONS = {
    "pm": "Pradhan Mantri Prime Minister",
    "pmjay": "Pradhan Mantri Jan Arogya Yojana PM-JAY Ayushman Bharat",
    "pmkisan": "PM Kisan Samman Nidhi",
    "pmuy": "Pradhan Mantri Ujjwala Yojana",
    "pmay": "Pradhan Mantri Awas Yojana",
    "pmjdy": "Pradhan Mantri Jan Dhan Yojana",
    "pmsby": "Pradhan Mantri Suraksha Bima Yojana",
    "pmjjby": "Pradhan Mantri Jeevan Jyoti Bima Yojana",
    "pmmy": "Pradhan Mantri Mudra Yojana",
    "pmkvy": "Pradhan Mantri Kaushal Vikas Yojana",
    "pmmvy": "Pradhan Mantri Matru Vandana Yojana",
    "pmgsy": "Pradhan Mantri Gram Sadak Yojana",
    "pmgkay": "PM Garib Kalyan Anna Yojana",
    "pmfby": "Pradhan Mantri Fasal Bima Yojana",
    "pmksy": "Pradhan Mantri Krishi Sinchai Yojana",
    "enam": "National Agriculture Market eNAM",
    "pmrpy": "Pradhan Mantri Rojgar Protsahan Yojana",
    "mgnrega": "Mahatma Gandhi National Rural Employment Guarantee Act",
    "nrega": "National Rural Employment Guarantee Act MGNREGA",
    "apy": "Atal Pension Yojana",
    "ssy": "Sukanya Samriddhi Yojana",
    "sbm": "Swachh Bharat Mission",
    "jjm": "Jal Jeevan Mission",
    "nhm": "National Health Mission",
    "nrlm": "National Rural Livelihoods Mission DAY-NRLM",
    "naps": "National Apprenticeship Promotion Scheme",
    "rkvy": "Rashtriya Krishi Vikas Yojana",
    "sc": "Scheduled Caste",
    "st": "Scheduled Tribe",
    "obc": "Other Backward Class",
    "bpl": "Below Poverty Line",
    "apl": "Above Poverty Line",
    "ews": "Economically Weaker Section",
    "nfsa": "National Food Security Act",
    "epfo": "Employees Provident Fund Organisation",
    "uhc": "Universal Health Coverage",
    "dbt": "Direct Benefit Transfer",
    "csc": "Common Service Centre",
    "kyc": "Know Your Customer",
    "ulb": "Urban Local Body",
    "shg": "Self Help Group",
    "kcc": "Kisan Credit Card",
    "anby": "Atma Nirbhar Bagwani Yojana",
    "anky": "Atma Nirbhar Krishi Yojana",
}

# Intent → augmentation terms mapping
INTENT_AUGMENTATIONS = {
    "eligibility": ["eligibility criteria requirements conditions who can apply qualified"],
    "benefits": ["benefits advantages financial assistance amount money incentive"],
    "application": ["application process how to apply registration steps documents form"],
    "information": ["information details overview description objective"],
    "comparison": ["compare difference versus similar features"],
    "recommendation": ["recommend suitable available schemes options"],
    "status": ["status tracking check payment disbursement progress"],
}


class QueryReformulator:
    """
    Reformulates user queries for better retrieval by:
    1. Expanding abbreviations
    2. Normalizing scheme names
    3. Adding intent-based augmentation terms
    4. Cleaning noise and redundancy
    """

    def reformulate(self, query: str, intent: str = None, scheme_matcher=None) -> dict:
        """
        Reformulate a query for improved retrieval.

        Args:
            query:  The original (or language-normalized) query.
            intent: The detected intent label (optional).
            scheme_matcher: Optional SchemeMatcher registry for dynamic expansions.

        Returns:
            Dict with:
                - "original_query": The input query.
                - "reformulated_query": The cleaned and expanded query.
                - "expansions_applied": List of expansions that were applied.
        """
        expansions = []

        # Step 1: Basic cleaning
        cleaned = self._clean_query(query)

        # Step 1.5: Expand multi-word abbreviations and translation corrections
        query_lower = cleaned.lower()
        
        # Multi-word replacements
        multi_word_abbrs = {
            "pm kisan": "pm-kisan Pradhan Mantri Kisan Samman Nidhi",
            "pm-kisan": "pm-kisan Pradhan Mantri Kisan Samman Nidhi",
            "pm kisaan": "pm-kisan Pradhan Mantri Kisan Samman Nidhi",
            "e-name": "e-nam e-NAM National Agriculture Market",
            "ename": "e-nam e-NAM National Agriculture Market",
            "e name": "e-nam e-NAM National Agriculture Market",
            "e-nam": "e-nam e-NAM National Agriculture Market",
        }
        for k, v in multi_word_abbrs.items():
            if k in query_lower:
                cleaned = re.sub(rf"\b{re.escape(k)}\b", v, cleaned, flags=re.I)
                expansions.append(f"multi_word:{k}→{v}")
                
        # Translation corrections
        translation_corrections = {
            "self reliant agriculture": "Atma Nirbhar Krishi Yojana",
            "self reliant farming": "Atma Nirbhar Krishi Yojana",
            "self reliant horticulture": "Atma Nirbhar Bagwani Yojana",
            "self reliant gardening": "Atma Nirbhar Bagwani Yojana",
            "independent agriculture": "Atma Nirbhar Krishi Yojana",
            "independent horticulture": "Atma Nirbhar Bagwani Yojana",
        }
        query_lower = cleaned.lower()
        for k, v in translation_corrections.items():
            if k in query_lower:
                cleaned = re.sub(rf"\b{re.escape(k)}\b", v, cleaned, flags=re.I)
                expansions.append(f"trans_correction:{k}→{v}")

        # Step 2: Expand abbreviations
        expanded, abbr_expansions = self._expand_abbreviations(cleaned)
        expansions.extend(abbr_expansions)

        # Dynamic acronym/alias expansion for every scheme in the database
        if scheme_matcher:
            words = expanded.split()
            expanded_words = []
            common_general_words = {
                "sc", "st", "obc", "minority", "women", "farmer", "farmers", 
                "student", "students", "scholarship", "pension", "education", 
                "business", "agriculture", "schemes", "scheme", "yojana", "dbt",
                "direct benefit transfer", "fpo", "shg", "ngo"
            }
            for w in words:
                w_clean = re.sub(r"[^\w\-]", "", w).strip().lower()
                if len(w_clean) >= 3 and w_clean not in common_general_words:
                    # Query scheme matcher for exact alias matches
                    matches = scheme_matcher.match(w_clean, top_k=1)
                    if matches and matches[0]["score"] == 100.0:
                        canonical = matches[0]["scheme_name"]
                        # Strip parenthetical abbreviation to prevent repeat loops
                        clean_canonical = re.sub(r"\s*\([^)]+\)\s*", " ", canonical).strip()
                        expanded_words.append(f"{w} {clean_canonical}")
                        expansions.append(f"dynamic_acronym:{w_clean}→{clean_canonical}")
                        continue
                expanded_words.append(w)
            expanded = " ".join(expanded_words)

        # Step 3: Augment based on intent
        # Skip intent augmentation if query has specific numbers/percentages to avoid diluting specific constraints
        has_specific_constraint = bool(re.search(r"\b\d+(?:%\b|\b)", query))
        if intent and intent in INTENT_AUGMENTATIONS and not has_specific_constraint:
            augmented = self._augment_by_intent(expanded, intent)
            expansions.append(f"intent_augmentation:{intent}")
        else:
            augmented = expanded

        # Step 4: Final cleanup — remove duplicate terms
        final = self._remove_duplicates(augmented)

        return {
            "original_query": query,
            "reformulated_query": final,
            "expansions_applied": expansions,
        }

    @staticmethod
    def _clean_query(query: str) -> str:
        """Basic query cleaning."""
        # Remove extra whitespace
        query = " ".join(query.split())
        # Remove trailing question marks / punctuation clusters
        query = re.sub(r"[?!.]+$", "", query)
        # Normalize dashes and underscores
        query = query.replace("_", " ").replace("-", " ")
        return query.strip()

    @staticmethod
    def _expand_abbreviations(query: str) -> tuple[str, list[str]]:
        """Expand known abbreviations in the query."""
        expansions = []
        words = query.lower().split()
        expanded_words = []

        for word in words:
            clean_word = re.sub(r"[^a-z0-9]", "", word)
            if clean_word in ABBREVIATIONS:
                expanded_words.append(f"{word} {ABBREVIATIONS[clean_word]}")
                expansions.append(f"abbrev:{clean_word}→{ABBREVIATIONS[clean_word]}")
            else:
                expanded_words.append(word)

        return " ".join(expanded_words), expansions

    @staticmethod
    def _augment_by_intent(query: str, intent: str) -> str:
        """Add intent-specific terms to improve retrieval recall."""
        augmentations = INTENT_AUGMENTATIONS.get(intent, [])
        if augmentations:
            return f"{query} {' '.join(augmentations)}"
        return query

    @staticmethod
    def _remove_duplicates(query: str) -> str:
        """Remove duplicate words while preserving order."""
        seen = set()
        result = []
        for word in query.split():
            lower_word = word.lower()
            if lower_word not in seen:
                seen.add(lower_word)
                result.append(word)
        return " ".join(result)
