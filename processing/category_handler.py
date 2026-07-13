"""
Category Query Handler Module
Processes list/category-based queries (e.g., "List all schemes related to agriculture")
and returns a clean, ranked list of major schemes with one-line purposes formatted as a table.
"""

import re

MAJOR_SCHEMES = {
    "agriculture": [
        "PM Kisan Samman Nidhi",
        "Pradhan Mantri Kisan Samman Nidhi",
        "Pradhan Mantri Fasal Bima Yojana (PMFBY)",
        "PM-KUSUM",
        "Soil Health Card Scheme",
        "Kisan Credit Card (KCC)",
        "National Agriculture Market (e-NAM)",
        "Atma Nirbhar Krishi Yojana",
        "Mission for Integrated Development of Horticulture (MIDH)",
        "Rashtriya Krishi Vikas Yojana (RKVY)",
        "Pradhan Mantri Krishi Sinchayee Yojana (PMKSY)"
    ],
    "women": [
        "Mukhya Mantri Mahila Kisan Sashaktikaran Yojana",
        "Mahila Bakri Palan",
        "Subsidy Scheme For Establishment Of Goat Unit (10+1) For Scheduled Tribe Women",
        "District Central Cooperative Banks and through its Branches: For Revamped Micro Credit Loan for Women Vendors of Flower, Vegetable, Fruit etc.",
        "District Central Cooperative Banks and through its Branches: For Women Entrepreneurs",
        "Mahila Samiriddhi Yojana for Backward Classes- Haryana",
        "Mahila Samiriddhi Yojana for Minority Community",
        "Mahila Samridhi Yojana (Maharashtra)"
    ],
    "education": [
        "Samagra Shiksha Abhiyan",
        "National Education Policy Scholarship (PM YASASVI)",
        "Mid Day Meal Scheme",
        "Pradhan Mantri Uchchatar Shiksha Abhiyan (PM-USHA)"
    ],
    "health": [
        "Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (PM-JAY)",
        "National Health Mission (NHM)",
        "Pradhan Mantri Bhartiya Janaushadhi Pariyojana (PMBJP)",
        "Pradhan Mantri Surakshit Matritva Abhiyan (PMSMA)"
    ],
    "pension": [
        "Atal Pension Yojana (APY)",
        "Pradhan Mantri Shram Yogi Maan-dhan (PM-SYM)",
        "National Social Assistance Programme (NSAP)",
        "Pradhan Mantri Vaya Vandana Yojana"
    ],
    "insurance": [
        "Pradhan Mantri Jeevan Jyoti Bima Yojana (PMJJBY)",
        "Pradhan Mantri Suraksha Bima Yojana (PMSBY)",
        "Pradhan Mantri Fasal Bima Yojana (PMFBY)"
    ],
    "employment": [
        "Mahatma Gandhi National Rural Employment Guarantee Act (MGNREGA)",
        "National Apprenticeship Promotion Scheme (NAPS)",
        "Pradhan Mantri Kaushal Vikas Yojana (PMKVY)",
        "Pradhan Mantri Rojgar Protsahan Yojana (PMRPY)"
    ],
    "business": [
        "Pradhan Mantri Mudra Yojana (PMMY)",
        "Stand Up India Scheme",
        "Startup India",
        "PM SVANidhi (Street Vendors Atmanirbhar Nidhi)",
        "PM Vishwakarma Yojana"
    ],
    "housing": [
        "Pradhan Mantri Awas Yojana (PMAY) - Urban",
        "Pradhan Mantri Awas Yojana (Gramin)",
        "DDA Housing Scheme"
    ],
    "rural": [
        "Deendayal Antyodaya Yojana - National Rural Livelihoods Mission (DAY-NRLM)",
        "Pradhan Mantri Gram Sadak Yojana (PMGSY)",
        "National Rural Livelihood Mission"
    ],
    "social_welfare": [
        "Pradhan Mantri Garib Kalyan Anna Yojana (PMGKAY)",
        "Antyodaya Anna Yojana (AAY)",
        "National Social Assistance Programme (NSAP)"
    ],
    "skill_development": [
        "Pradhan Mantri Kaushal Vikas Yojana (PMKVY)",
        "Jan Shikshan Sansthan (JSS)",
        "National Apprenticeship Promotion Scheme (NAPS)"
    ],
    "fisheries": [
        "Pradhan Mantri Matsya Sampada Yojana (PMMSY)",
        "Fisheries and Aquaculture Infrastructure Development Fund (FIDF)"
    ],
    "animal_husbandry": [
        "National Livestock Mission",
        "Animal Husbandry Infrastructure Development Fund (AHIDF)",
        "National Programme for Dairy Development"
    ],
    "environment": [
        "National Mission for a Green India",
        "PM-KUSUM",
        "Grid Connected Solar Rooftop Programme"
    ],
    "transport": [
        "Pradhan Mantri Gram Sadak Yojana (PMGSY)",
        "FAME India Scheme",
        "Bharatmala Pariyojana"
    ],
    "msme": [
        "Credit Guarantee Fund Trust for Micro and Small Enterprises (CGTMSE)",
        "Prime Minister’s Employment Generation Programme (PMEGP)",
        "MSME Sambandh"
    ],
    "minority": [
        "Naya Savera Scheme",
        "Nai Roshni Scheme",
        "Padho Pardesh Scheme"
    ],
    "senior_citizen": [
        "Rashtriya Vayoshri Yojana (RVY)",
        "Pradhan Mantri Vaya Vandana Yojana",
        "Senior Citizens Welfare Fund"
    ],
    "disability": [
        "Deendayal Disabled Rehabilitation Scheme (DDRS)",
        "Scholarships for Students with Disabilities",
        "ADIP Scheme (Assistance to Disabled Persons)"
    ],
    "children": [
        "Integrated Child Development Services (ICDS)",
        "National Child Labour Project (NCLP) Scheme",
        "Poshan Abhiyaan (National Nutrition Mission)"
    ]
}

# Mapping query terms to category keys
CATEGORY_KEYWORDS = {
    "agriculture": ["agri", "farmer", "farm", "crop", "cultivat", "kisan", "krishi", "horticulture", "soil", "farming"],
    "women": ["women", "girl", "female", "mahila", "beti", "widow", "pregnancy", "matru", "vandana", "maternal", "vivah"],
    "education": ["education", "scholarship", "student", "school", "shiksha", "coaching", "learning", "pre-exam", "academic", "college", "university"],
    "health": ["health", "wellness", "medical", "hospital", "disease", "treatment", "swasthya", "medicine", "pregnancy", "healthcare", "patient", "cancer", "clinic", "clinical"],
    "pension": ["pension", "old age", "elderly", "senior", "divyang", "widow", "vaya", "maan-dhan", "social security", "vridha"],
    "insurance": ["insurance", "accident", "bima", "death", "claim", "coverage", "assurance"],
    "employment": ["employment", "job", "career", "internship", "skill", "kaushal", "apprenticeship", "rojgar", "livelihood", "work", "worker", "labour", "unemployed"],
    "business": ["business", "entrepreneur", "industry", "svanidhi", "mudra", "startup", "trade", "self-employment", "venture", "micro", "small", "enterprise"],
    "housing": ["housing", "home", "house", "awas", "flat", "dda", "residential", "construction", "ghar", "makana"],
    "rural": ["rural", "village", "gramin", "gram", "panchayat", "sadak", "rural development"],
    "social_welfare": ["social welfare", "welfare", "poor", "poverty", "garib", "kalyan", "anna", "ration", "food security", "antyodaya", "social security"],
    "skill_development": ["skill", "training", "vocational", "entrepreneurship", "kaushal", "apprentice", "apprenticeship", "training scheme"],
    "fisheries": ["fisher", "fisherman", "fishermen", "fishery", "fisheries", "matsya", "aquaculture", "marine", "fish"],
    "animal_husbandry": ["animal", "husbandry", "dairy", "livestock", "cattle", "cow", "buffalo", "poultry", "milk", "veterinary"],
    "environment": ["environment", "environmental", "climate", "renewable", "solar", "rooftop", "kusum", "pollution", "green", "forest", "tree"],
    "transport": ["transport", "road", "sadak", "highway", "fame", "ev", "electric vehicle", "connectivity", "bus", "train", "railway"],
    "msme": ["msme", "startup", "micro", "small", "medium", "enterprise", "entrepreneur", "cgtmse", "pmegp"],
    "minority": ["minority", "minorities", "sc", "st", "obc", "scheduled caste", "scheduled tribe", "backward class", "tribal", "janajati", "caste", "tribe"],
    "senior_citizen": ["senior", "elderly", "old age", "aged", "vaya", "vridha", "vayoshri"],
    "disability": ["disability", "disabled", "divyang", "handicap", "blind", "deaf", "special needs", "rehabilitation"],
    "children": ["child", "children", "nutrition", "mid day meal", "poshan", "bal", "kid", "kids", "infant"]
}

class CategoryQueryHandler:
    def __init__(self, chunks, recommender=None):
        self.chunks = chunks
        self.recommender = recommender
        self._precompute_schemes()

    def _precompute_schemes(self):
        """Group chunks by scheme name once for rapid filtering."""
        allowed_scheme_types = {
            "Agriculture", "Crop Production", "Crop Insurance", "Irrigation",
            "Horticulture", "Organic Farming", "Dairy", "Fisheries",
            "Animal Husbandry", "Farm Mechanization", "Agricultural Credit",
            "Soil Health", "Marketing", "Farm Infrastructure", "Solar Agriculture",
            "Storage"
        }
        self.schemes_by_name = {}
        for chunk in self.chunks:
            name = chunk.metadata.get("scheme_name")
            if name:
                # Clean name (remove extra quotes)
                clean_name = name.strip('"').strip("'").strip()
                
                # Filter to only keep agriculture/farmer related schemes
                if self.recommender and hasattr(self.recommender, "metadata_registry"):
                    meta = self.recommender.metadata_registry.get(clean_name)
                    if not meta:
                        for k, v in self.recommender.metadata_registry.items():
                            if k.lower().strip() == clean_name.lower().strip():
                                meta = v
                                break
                    if not meta or meta.get("scheme_type") not in allowed_scheme_types:
                        continue
                        
                if clean_name not in self.schemes_by_name:
                    self.schemes_by_name[clean_name] = []
                self.schemes_by_name[clean_name].append(chunk)

    def detect_category(self, query: str, intent: str = None) -> str:
        """Detect if query is asking for a list of schemes in a specific category."""
        query_lower = query.lower().strip()
        
        broad_list_indicators = [
            "all schemes", "schemes you have", "schemes available", "available schemes",
            "what schemes", "which schemes", "list of schemes", "list schemes", "show schemes",
            "what all schemes", "give all schemes", "tell all schemes", "list all schemes",
            "agriculture schemes", "farmer schemes", "farming schemes",
            "schemes for farmers", "agricultural schemes", "what do you have",
            "योजना", "योजनाएं", "सूची", "दाखवा", "दिखाइए", "कौन सी योजनाएं", "सर्व योजना",
            "सर्व योजनांची यादी", "कोणत्या योजना", "योजनांची यादी"
        ]
        if any(ind in query_lower for ind in broad_list_indicators):
            if any(w in query_lower for w in ["women", "female", "girl", "lady", "ladies", "महिला", "महिलांसाठी"]):
                return "women"
            if any(w in query_lower for w in ["pension", "pensions", "वृद्धावस्था", "मान-धन", "पेन्शन"]):
                return "pension"
            if any(w in query_lower for w in ["student", "students", "scholarship", "scholarships", "fellowship", "education", "शिक्षण", "शिष्यवृत्ती"]):
                return "education"
            return "agriculture"
            
        # Specific attribute or question terms should never be intercepted as generic category listings
        reject_words = {
            "how", "who", "where", "when", "why", "subsidy", "subsidies", 
            "eligible", "eligibility", "document", "documents", "apply", 
            "application", "register", "registration", "process", "rules",
            "compare", "difference", "vs", "versus", "provide", "provides", 
            "providing", "give", "gives", "giving", "support", "supports", 
            "supporting", "reduce", "reduces", "reducing", "burden", "protect", 
            "protects", "protecting", "protection", "prevent", "prevents", 
            "preventing", "help", "helps", "helping", "sell", "sells", "selling", 
            "buy", "buys", "buying", "promote", "promotes", "promoting",
            "get", "gets", "getting", "introduce", "introduced", "introducing",
            "start", "started", "launch", "launched", "manage", "manages"
        }
        
        query_words = re.sub(r"[^a-zA-Z0-9\s]", " ", query_lower).split()
        if any(w in reject_words for w in query_words):
            return None

        # Singular query check: "Which scheme..." (asking for a specific scheme)
        # should not trigger generic category listing.
        if "scheme" in query_words and "schemes" not in query_words:
            return None
            
        # Reject category list interception for specific topics that require semantic search
        specific_topics = [
            "organic", "natural farming", "bio farming", "chemical-free", "chemical free",
            "post-harvest", "post harvest", "crop loss", "crop losses", "damage", "damages", 
            "flood", "hailstorm", "insurance", "solar", "pump", "pumps", "irrigation",
            "street vendor", "street vendors", "svanidhi", "soil health", "kisan credit", "kcc",
            "disaster", "disasters", "calamity", "calamities", "catastrophe", "drought",
            "electricity", "planting", "premium", "premiums"
        ]
        if any(topic in query_lower for topic in specific_topics):
            return None
            
        # Check for listing indicator keywords
        list_indicators = [
            "list", "schemes", "scheme", "yojana", "yojna", "yojanaen", 
            "show", "available", "related to", "for", "category", "recommend",
            "योजना", "योजनाएं", "दाखवा", "दिखाइए", "दाखवा.", "कृषि", "महिलांसाठी"
        ]
        is_list_query = (
            any(ind in query_lower for ind in list_indicators) 
            or "?" not in query_lower 
            or intent == "recommendation"
        )
        
        if not is_list_query:
            return None
            
        # Match category keywords with word prefix check
        query_words = re.sub(r"[^a-zA-Z0-9\s]", " ", query_lower).split()
        cat_scores = {}
        for cat, keywords in CATEGORY_KEYWORDS.items():
            matches = 0
            for kw in keywords:
                if " " in kw:
                    if kw in query_lower:
                        matches += 1
                else:
                    if len(kw) <= 3:
                        # Short keywords/acronyms require exact matching
                        if any(word == kw for word in query_words):
                            matches += 1
                    else:
                        if any(word.startswith(kw) for word in query_words):
                            matches += 1
            if matches > 0:
                cat_scores[cat] = matches
                
        if not cat_scores:
            return None
            
        # Find the highest score
        max_matches = max(cat_scores.values())
        best_candidates = [cat for cat, score in cat_scores.items() if score == max_matches]
        
        if len(best_candidates) == 1:
            return best_candidates[0]
            
        # If there is a tie, prioritize benefit-type categories over demographic categories
        benefit_types = {"education", "health", "pension", "insurance", "employment", "business"}
        benefit_candidates = [cat for cat in best_candidates if cat in benefit_types]
        if benefit_candidates:
            return benefit_candidates[0]
            
        return best_candidates[0]

    def handle(self, category: str) -> dict:
        """Retrieve and rank schemes belonging to the detected category."""
        matched_schemes = {}
        
        # Find all schemes whose category metadata or name matches the category keywords
        keywords = CATEGORY_KEYWORDS[category]
        
        for scheme_name, chunks in self.schemes_by_name.items():
            first_chunk = chunks[0]
            chunk_category = first_chunk.metadata.get("category", "").lower()
            
            # Check matches in category metadata or scheme name
            matches_category = any(kw in chunk_category for kw in keywords)
            matches_name = any(kw in scheme_name.lower() for kw in keywords)
            
            if matches_category or matches_name:
                purpose = self._extract_purpose(chunks)
                matched_schemes[scheme_name] = {
                    "scheme_name": scheme_name,
                    "purpose": purpose,
                    "chunks": chunks
                }
                
        if not matched_schemes:
            return None
            
        # Rank schemes: major schemes first, then others
        major_list = MAJOR_SCHEMES.get(category, [])
        ranked_schemes = []
        
        # 1. Collect and match major schemes
        for major in major_list:
            best_match_key = None
            for key in list(matched_schemes.keys()):
                if major.lower() in key.lower() or key.lower() in major.lower():
                    best_match_key = key
                    break
            if best_match_key and best_match_key in matched_schemes:
                ranked_schemes.append(matched_schemes.pop(best_match_key))
                
        # 2. Add remaining schemes sorted by popularity (number of chunks)
        remaining = list(matched_schemes.values())
        remaining.sort(key=lambda x: len(x["chunks"]), reverse=True)
        ranked_schemes.extend(remaining)
        
        # Deduplicate schemes by base name
        seen_base_names = set()
        unique_ranked_schemes = []
        for scheme in ranked_schemes:
            name = scheme["scheme_name"].lower()
            # Extract base name by stripping parentheticals and hyphens
            base = name.split("(")[0].split("-")[0].strip()
            # Clean duplicate spaces
            base = " ".join(base.split())
            if base not in seen_base_names:
                seen_base_names.add(base)
                unique_ranked_schemes.append(scheme)
                
        ranked_schemes = unique_ranked_schemes[:10]
        
        # Build Markdown Table response
        table_rows = ["| Scheme | Purpose |", "| --- | --- |"]
        for scheme in ranked_schemes:
            name_display = scheme["scheme_name"]
            # Shorten name if it is overly verbose, but keep abbreviations
            if len(name_display) > 60:
                abbr_match = re.search(r"\(([^)]+)\)", name_display)
                if abbr_match:
                    name_display = f"{name_display.split('(')[0].strip()} ({abbr_match.group(1)})"
            
            table_rows.append(f"| {name_display} | {scheme['purpose']} |")
            
        answer = f"Here is a list of key government schemes related to **{category.capitalize()}**:\n\n" + "\n".join(table_rows)
        
        # Build dummy sources representation
        sources = []
        for scheme in ranked_schemes[:5]:
            sources.append({
                "scheme_name": scheme["scheme_name"],
                "category": scheme["chunks"][0].metadata.get("category", ""),
                "source_file": scheme["chunks"][0].metadata.get("source_file", ""),
                "source_type": "csv",
                "icon": "📊",
                "url": scheme["chunks"][0].metadata.get("url", ""),
                "relevance_score": 10.0
            })
            
        return {
            "answer": answer,
            "sources": sources,
            "detected_category": category
        }

    def _extract_purpose(self, chunks: list) -> str:
        """Extract a clean, concise one-line purpose of the scheme."""
        for chunk in chunks:
            text = chunk.text
            # Look for Description
            match = re.search(r"Description:\s*([^\n\.]+)", text, re.IGNORECASE)
            if match:
                val = match.group(1).strip()
                if val:
                    return val
            # Look for Objective
            match = re.search(r"Objective:\s*([^\n\.]+)", text, re.IGNORECASE)
            if match:
                val = match.group(1).strip()
                if val:
                    return val
                    
        # Clean label fallback
        first_chunk_text = chunks[0].text
        cleaned = re.sub(r"^(Scheme Name|Ministry|Category|State|Official Website|Application|Eligibility|Documents)[^\n]*\n", "", first_chunk_text, flags=re.IGNORECASE)
        cleaned = cleaned.strip()
        if cleaned:
            first_line = cleaned.split("\n")[0]
            if len(first_line) > 80:
                return first_line[:77] + "..."
            return first_line
        return "Government developmental and financial assistance scheme."
