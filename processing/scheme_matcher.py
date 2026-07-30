"""
Scheme Matcher Module
Fuzzy matches user-mentioned scheme names against a canonical registry.
Uses RapidFuzz for efficient fuzzy string matching.
"""

import os
import sys
import pickle

from rapidfuzz import fuzz, process

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FUZZY_MATCH_THRESHOLD, SCHEME_REGISTRY_PATH, INDEX_DIR


class SchemeMatcher:
    """
    Matches user queries against a registry of known government scheme names
    using fuzzy string matching to handle misspellings and abbreviations.
    """

    def __init__(self, load_existing=True):
        self.scheme_registry = []  # List of canonical scheme names
        self.scheme_aliases = {}   # Alias → canonical name mapping

        os.makedirs(INDEX_DIR, exist_ok=True)

        if load_existing and os.path.exists(SCHEME_REGISTRY_PATH):
            self.load_registry()
            
        # Dynamically inject core aliases
        self._inject_standard_aliases()

    def _inject_standard_aliases(self):
        """Inject standard aliases to ensure they are always present, even if loaded from disk."""
        alias_mappings = {
            "पीएम किसान": "Pradhan Mantri Kisan Samman Nidhi",
            "पीएम-किसान": "Pradhan Mantri Kisan Samman Nidhi",
            "पी.एम. किसान": "Pradhan Mantri Kisan Samman Nidhi",
            "pm किसान": "Pradhan Mantri Kisan Samman Nidhi",
            "pm-kisan": "Pradhan Mantri Kisan Samman Nidhi",
            "pm kisan": "Pradhan Mantri Kisan Samman Nidhi",
            "kisan samman nidhi": "Pradhan Mantri Kisan Samman Nidhi",
            "pmfby": "Pradhan Mantri Fasal Bima Yojana (PMFBY)",
            "pm-fby": "Pradhan Mantri Fasal Bima Yojana (PMFBY)",
            "पीएमएफबीवाई": "Pradhan Mantri Fasal Bima Yojana (PMFBY)",
            "पीएमएफबीवाय": "Pradhan Mantri Fasal Bima Yojana (PMFBY)",
            "फसल बीमा योजना": "Pradhan Mantri Fasal Bima Yojana (PMFBY)",
            "kcc": "Kisan Credit Card",
            "केसीसी": "Kisan Credit Card",
            "किसान क्रेडिट कार्ड": "Kisan Credit Card",
            "enam": "National Agriculture Market (e-NAM)",
            "e-nam": "National Agriculture Market (e-NAM)",
            "ई-नाम": "National Agriculture Market (e-NAM)",
            "ईनाम": "National Agriculture Market (e-NAM)",
            "pmksy": "Pradhan Mantri Krishi Sinchai Yojana",
            "pm-ksy": "Pradhan Mantri Krishi Sinchai Yojana",
            "पीएमकेएसवाई": "Pradhan Mantri Krishi Sinchai Yojana",
            "कृषि सिंचाई योजना": "Pradhan Mantri Krishi Sinchai Yojana",
            "pm kusum": "Pradhan Mantri Kisan Urja Suraksha Evam Utthan Mahabhiyan Scheme For Farmers.",
            "pm-kusum": "Pradhan Mantri Kisan Urja Suraksha Evam Utthan Mahabhiyan Scheme For Farmers.",
            "pmkusum": "Pradhan Mantri Kisan Urja Suraksha Evam Utthan Mahabhiyan Scheme For Farmers.",
            "kusum": "Pradhan Mantri Kisan Urja Suraksha Evam Utthan Mahabhiyan Scheme For Farmers.",
            "पीएम कुसुम": "Pradhan Mantri Kisan Urja Suraksha Evam Utthan Mahabhiyan Scheme For Farmers.",
            "पीएम-कुसुम": "Pradhan Mantri Kisan Urja Suraksha Evam Utthan Mahabhiyan Scheme For Farmers."
        }
        
        for alias, canonical_name in alias_mappings.items():
            alias_lower = alias.lower().strip()
            actual_canonical = None
            for registry_name in self.scheme_registry:
                if canonical_name.lower().split(" (")[0] in registry_name.lower() or registry_name.lower().split(" (")[0] in canonical_name.lower():
                    actual_canonical = registry_name
                    break
            
            if not actual_canonical:
                actual_canonical = canonical_name
                if actual_canonical not in self.scheme_registry:
                    self.scheme_registry.append(actual_canonical)
                    
            if alias_lower not in self.scheme_aliases:
                self.scheme_aliases[alias_lower] = []
            if actual_canonical not in self.scheme_aliases[alias_lower]:
                self.scheme_aliases[alias_lower].append(actual_canonical)

    def build_registry(self, schemes: list):
        """
        Build the scheme name registry from a list of canonical names (or dicts).
        Also generates common aliases and registers slugs.
        """
        self.scheme_registry = []
        self.scheme_aliases = {}

        for item in schemes:
            if isinstance(item, dict):
                name = item["name"]
                slug = item.get("slug")
            else:
                name = item
                slug = None

            if name not in self.scheme_registry:
                self.scheme_registry.append(name)

            # Generate aliases for the canonical name
            aliases = self._generate_aliases(name)
            for alias in aliases:
                alias_lower = alias.lower()
                if alias_lower not in self.scheme_aliases:
                    self.scheme_aliases[alias_lower] = []
                if name not in self.scheme_aliases[alias_lower]:
                    self.scheme_aliases[alias_lower].append(name)

            # Register slug and slug without hyphen as aliases
            if slug:
                slug_lower = slug.lower()
                ignored_slugs = {
                    "pm", "is", "it", "as", "to", "in", "on", "by", "at", "of", "an", "am", "be", "do", "go", "he", "me", "my", 
                    "no", "so", "up", "we", "or", "if", "us", "ai", "ap", "mp", "hp", "jk", "wb", "uk", "py", "hr"
                }
                if slug_lower not in ignored_slugs:
                    if slug_lower not in self.scheme_aliases:
                        self.scheme_aliases[slug_lower] = []
                    if name not in self.scheme_aliases[slug_lower]:
                        self.scheme_aliases[slug_lower].append(name)
                        
                    slug_no_hyphen = slug.replace("-", "").lower()
                    if slug_no_hyphen not in ignored_slugs:
                        if slug_no_hyphen not in self.scheme_aliases:
                            self.scheme_aliases[slug_no_hyphen] = []
                        if name not in self.scheme_aliases[slug_no_hyphen]:
                            self.scheme_aliases[slug_no_hyphen].append(name)

        # Dynamically inject standard Hindi and acronym aliases
        self._inject_standard_aliases()

        print(f"[INFO] Scheme registry built: {len(self.scheme_registry)} schemes, "
              f"{len(self.scheme_aliases)} aliases")

    def save_registry(self):
        """Persist the scheme registry to disk."""
        data = {
            "registry": self.scheme_registry,
            "aliases": self.scheme_aliases,
        }
        with open(SCHEME_REGISTRY_PATH, "wb") as f:
            pickle.dump(data, f)
        print(f"[INFO] Scheme registry saved to {SCHEME_REGISTRY_PATH}")

    def load_registry(self):
        """Load the scheme registry from disk."""
        if not os.path.exists(SCHEME_REGISTRY_PATH):
            print("[WARN] No scheme registry found on disk.")
            return False

        with open(SCHEME_REGISTRY_PATH, "rb") as f:
            data = pickle.load(f)

        self.scheme_registry = data["registry"]
        self.scheme_aliases = data["aliases"]
        print(f"[INFO] Loaded scheme registry: {len(self.scheme_registry)} schemes")
        return True

    def match(self, query: str, top_k: int = 3) -> list[dict]:
        """
        Find the best matching scheme names for a query.

        Args:
            query: The user's query text.
            top_k: Number of top matches to return.

        Returns:
            List of dicts: [{"scheme_name": str, "score": float, "match_type": str}, ...]
        """
        if not self.scheme_registry:
            return []

        query_lower = query.lower().strip()
        matches = []

        # 1. Check exact alias match first
        import re
        # Common category or constraint words that should never trigger specific scheme locks
        common_general_words = {
            "sc", "st", "obc", "minority", "women", "farmer", "farmers", 
            "student", "students", "scholarship", "pension", "education", 
            "business", "agriculture", "schemes", "scheme", "yojana", "dbt",
            "direct benefit transfer", "fpo", "shg", "ngo", "ai", "ap", "mp",
            "hp", "jk", "wb", "uk", "py", "hr"
        }

        alias_matches = []
        for alias, canonicals in self.scheme_aliases.items():
            if alias.lower() in common_general_words:
                continue
            pattern = r"\b" + re.escape(alias) + r"\b"
            if re.search(pattern, query_lower):
                names = [canonicals] if isinstance(canonicals, str) else canonicals
                for name in names:
                    alias_matches.append({
                        "scheme_name": name,
                        "score": 100.0,
                        "match_type": "alias_exact",
                        "alias_len": len(alias),
                    })

        seen = set()
        matches = []
        if alias_matches:
            alias_matches.sort(key=lambda x: x["alias_len"], reverse=True)
            for m in alias_matches:
                if m["scheme_name"] not in seen:
                    seen.add(m["scheme_name"])
                    matches.append({
                        "scheme_name": m["scheme_name"],
                        "score": m["score"],
                        "match_type": m["match_type"],
                    })

        # 2. Check fuzzy match against alias keys (resolves abbreviation typos like pmbfy -> pmfby)
        query_words = re.sub(r"[^a-zA-Z0-9\s]", " ", query_lower).split()
        stop_words = {
            "at", "is", "it", "as", "to", "in", "on", "by", "of", "an", "am", "be", "do", "go", "he", 
            "me", "my", "no", "so", "up", "we", "or", "if", "us", "the", "a", "what", "which", "show", 
            "tell", "give", "about", "who", "whom", "whose", "why", "how", "scheme", "yojana", "yojna",
            "yojan", "offers", "offered", "provides", "provided", "gives", "given", "details", "info",
            "information", "annually", "yearly", "monthly", "weekly", "daily"
        }
        
        # Generic keywords that shouldn't trigger single-word registry locking
        generic_match_words = {
            "scheme", "yojana", "yojna", "pension", "loan", "scholarship", "subsidy", "grant", 
            "assistance", "support", "welfare", "program", "programme", "state", "national", 
            "central", "government", "govt", "india", "education", "training", "benefit", 
            "financial", "project", "mission", "authority", "board", "commission", "department", 
            "ministry", "rashtriya", "shree", "kendra", "kendriya", "agriculture", "farmer", 
            "farmers", "crop", "crops", "credit", "card"
        }
        
        fuzzy_alias_matches = []
        for word in query_words:
            if word in stop_words or word in generic_match_words or len(word) < 3:
                continue
                
            res = process.extractOne(
                word,
                list(self.scheme_aliases.keys()),
                scorer=fuzz.ratio
            )
            if res:
                matched_alias, score, _ = res
                # Allow a small typo tolerance (score >= 80.0)
                if score >= 80.0:
                    # Ignore common general/constraint words as scheme matches
                    common_general_words = {
                        "sc", "st", "obc", "minority", "women", "farmer", "farmers", 
                        "student", "students", "scholarship", "pension", "education", 
                        "business", "agriculture", "schemes", "scheme", "yojana", "dbt",
                        "direct benefit transfer", "fpo", "shg", "ngo"
                    }
                    if matched_alias.lower() in common_general_words:
                        continue
                    # For short acronyms/aliases (length <= 5), enforce strict exact matching
                    if len(matched_alias) <= 5 and score < 100.0:
                        continue
                    # Enforce strict length constraint for short aliases to avoid spurious matches
                    if len(matched_alias) <= 6 and abs(len(word) - len(matched_alias)) > 1:
                        continue
                    # Avoid matching single query words against multi-word aliases (containing spaces)
                    if ' ' in matched_alias:
                        continue
                    names = self.scheme_aliases[matched_alias]
                    names = [names] if isinstance(names, str) else names
                    for name in names:
                        fuzzy_alias_matches.append({
                            "scheme_name": name,
                            "score": float(score),
                            "match_type": "alias_fuzzy",
                        })
                        
        if fuzzy_alias_matches:
            fuzzy_alias_matches.sort(key=lambda x: x["score"], reverse=True)
            for m in fuzzy_alias_matches:
                if m["scheme_name"] not in seen:
                    seen.add(m["scheme_name"])
                    matches.append({
                        "scheme_name": m["scheme_name"],
                        "score": m["score"],
                        "match_type": m["match_type"],
                    })

        if matches:
            return matches[:top_k]

        # 2. Fuzzy match against registry
        fuzzy_results = process.extract(
            query_lower,
            self.scheme_registry,
            scorer=fuzz.token_sort_ratio,
            limit=top_k,
        )

        for name, score, _ in fuzzy_results:
            if score >= FUZZY_MATCH_THRESHOLD:
                matches.append({
                    "scheme_name": name,
                    "score": float(score),
                    "match_type": "fuzzy",
                })

        # 3. Also try partial ratio for substring matches
        partial_results = process.extract(
            query_lower,
            self.scheme_registry,
            scorer=fuzz.partial_ratio,
            limit=top_k,
        )

        for name, score, _ in partial_results:
            if score >= FUZZY_MATCH_THRESHOLD:
                existing = {m["scheme_name"] for m in matches}
                if name not in existing:
                    matches.append({
                        "scheme_name": name,
                        "score": float(score) * 0.9,  # Slightly lower weight for partial
                        "match_type": "partial_fuzzy",
                    })

        # Sort by score descending
        matches.sort(key=lambda x: x["score"], reverse=True)

        return matches[:top_k]

    @staticmethod
    def _generate_aliases(scheme_name: str) -> list[str]:
        """Generate common aliases for a scheme name."""
        aliases = [scheme_name]
        name = scheme_name.lower().strip()

        # Add lowercase version
        aliases.append(name)

        # Remove parenthetical abbreviations: "PM-JAY" from "Ayushman Bharat ... (PM-JAY)"
        import re
        paren_match = re.search(r"\(([^)]+)\)", scheme_name)
        if paren_match:
            abbrev = paren_match.group(1).strip()
            aliases.append(abbrev.lower())
            # Also add without dashes
            aliases.append(abbrev.replace("-", "").lower())
            # Name without parenthetical
            clean_name = re.sub(r"\s*\([^)]+\)\s*", " ", scheme_name).strip()
            aliases.append(clean_name.lower())
        else:
            clean_name = scheme_name

        # Clean clean_name from non-alphanumeric chars for tokenizing
        clean_name_words = re.sub(r"[^a-zA-Z0-9\s]", " ", clean_name).split()
        
        # Helper to add name prefix variations (e.g. PM Kisan, PM Kisan Yojana, PM Kisan Scheme)
        generic_words = {
            "insurance", "scheme", "pension", "housing", "loan", "loans", "welfare", "state", "national",
            "central", "special", "assistance", "support", "development", "program", "programme", "project",
            "projects", "yojana", "yojna", "yojan", "service", "services", "society", "societies", "board",
            "boards", "corporation", "corporations", "department", "departments", "ministry", "ministries",
            "for", "the", "and", "of", "in", "to", "with", "by", "at", "on", "a", "an", "disabled", "disability",
            "medical", "benefit", "benefits", "credit", "card", "family", "social", "justice", "empowerment",
            "public", "free", "subsidy", "subsidies"
        }
        
        # Helper to add name prefix variations (e.g. PM Kisan, PM Kisan Yojana, PM Kisan Scheme)
        if len(clean_name_words) >= 2:
            first_two = " ".join(clean_name_words[:2]).lower()
            if not all(w in generic_words for w in first_two.split()):
                aliases.extend([
                    first_two,
                    f"{first_two} yojana",
                    f"{first_two} yojna",
                    f"{first_two} scheme"
                ])
            
        if len(clean_name_words) >= 3:
            first_three = " ".join(clean_name_words[:3]).lower()
            if not all(w in generic_words for w in first_three.split()):
                aliases.extend([
                    first_three,
                    f"{first_three} yojana",
                    f"{first_three} yojna",
                    f"{first_three} scheme"
                ])

        # Generate acronym from first letters
        ignored_acronyms = {"pm", "is", "it", "as", "to", "in", "on", "by", "at", "of", "an", "am", "be", "do", "go", "he", "me", "my", "no", "so", "up", "we", "or", "if", "us"}
        
        # 1. Extract any existing acronyms in the name (e.g., "NFSM" in "National Food Security Mission NFSM")
        all_caps_words = []
        if not scheme_name.isupper():
            all_caps_words = re.findall(r"\b[A-Z]{2,}\b", scheme_name)
        for cap_word in all_caps_words:
            cap_word_lower = cap_word.lower()
            if cap_word_lower not in ignored_acronyms:
                aliases.append(cap_word_lower)

        # 2. Generate acronym from the first letter of each significant word
        if scheme_name.isupper():
            clean_for_acronym = scheme_name
        else:
            clean_for_acronym = re.sub(r"\b[A-Z]{2,}\b", "", scheme_name)
        clean_for_acronym = re.sub(r"\([^)]+\)", "", clean_for_acronym).strip()
        words = re.sub(r"[^a-zA-Z0-9\s]", " ", clean_for_acronym).split()
        
        ignored_acronym_words = {
            "of", "and", "the", "for", "to", "in", "on", "by", "at", "with", "from", "as", 
            "yojana", "scheme", "yojna", "yojan", "mission", "national", "state", "central"
        }
        sig_words = [w for w in words if w.lower() not in ignored_acronym_words and w]
        if len(sig_words) >= 2:
            acronym = "".join(w[0].upper() for w in sig_words)
            if len(acronym) >= 2:
                acronym_lower = acronym.lower()
                if acronym_lower not in ignored_acronyms:
                    aliases.append(acronym_lower)
                    


        # Add version without "Pradhan Mantri"
        if "pradhan mantri" in name:
            short = re.sub(r"(?i)pradhan mantri\s*", "PM ", scheme_name).strip()
            aliases.append(short.lower())
            
            # Generate prefix variations for the short version (e.g. "pm kisan", "pm kisan yojana")
            short_words = re.sub(r"[^a-zA-Z0-9\s]", " ", short).split()
            if len(short_words) >= 2:
                first_two_short = " ".join(short_words[:2]).lower()
                
                # Prevent alias collision: "pm kisan" should only match "PM Kisan Samman Nidhi" (and not PM-KUSUM or PM-KMY)
                is_pm_kisan_collision = (
                    first_two_short == "pm kisan" and 
                    len(short_words) > 2 and 
                    short_words[2].lower() != "samman"
                )
                if not is_pm_kisan_collision:
                    aliases.extend([
                        first_two_short,
                        f"{first_two_short} yojana",
                        f"{first_two_short} yojna",
                        f"{first_two_short} scheme"
                    ])

        # Common misspelling: "yojana" → "yojna"
        if "yojana" in name:
            aliases.append(name.replace("yojana", "yojna"))

        # Deduplicate and filter out generic aliases where every word is a generic word
        generic_words = {
            "scheme", "yojana", "yojna", "pension", "loan", "scholarship", "subsidy", "grant", "assistance", 
            "support", "development", "welfare", "program", "programme", "state", "national", "central", 
            "government", "govt", "india", "to", "for", "of", "and", "in", "on", "by", "at", "an", "a", "the", 
            "education", "training", "benefit", "financial", "project", "mission", "authority", "board", 
            "commission", "department", "ministry", "pm", "is", "it", "as", "am", "be", "do", "go", "he", 
            "me", "my", "no", "so", "up", "we", "or", "if", "us", "pradhan", "mantri", "rashtriya", "shree",
            "kendra", "kendriya"
        }
        
        filtered_aliases = []
        for alias in set(aliases):
            alias_clean = alias.lower().strip()
            if not alias_clean:
                continue
            words = alias_clean.split()
            # If all words in the alias are generic, discard it
            if all(w in generic_words for w in words):
                continue
            filtered_aliases.append(alias)
            
        return filtered_aliases

