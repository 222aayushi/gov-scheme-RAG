import re

def calculate_attribute_match_score(chunk_text: str, query: str) -> float:
    """
    Calculate an attribute matching score based on numbers, percentages,
    monetary values, and distinctive keywords present in the user query and chunk text.
    """
    boost = 0.0
    query_lower = query.lower()
    chunk_lower = chunk_text.lower()
    
    # Helper to normalize currency characters and commas in text for comparison
    def normalize_text_for_numbers(t: str) -> str:
        # replace ₹ with Rs, remove commas from numbers (e.g., 6,000 -> 6000)
        t_clean = t.replace("₹", "rs")
        # Remove commas between digits
        t_clean = re.sub(r'(?<=\d),(?=\d)', '', t_clean)
        return t_clean.lower()
        
    norm_query = normalize_text_for_numbers(query_lower)
    norm_chunk = normalize_text_for_numbers(chunk_lower)
    
    # 1. Percentage matches (e.g., "60%", "60 percent", "60 %")
    # Match any number followed by % or "percent"
    query_pcts = re.findall(r"\b(\d+)\s*(?:%|percent)\b", norm_query)
    for pct in query_pcts:
        # Check if the same percentage exists in chunk
        pattern = rf"\b{pct}\s*(?:%|percent)\b"
        if re.search(pattern, norm_chunk):
            boost += 6.0  # High boost for specific percentage match!
            
    # 2. Monetary values (e.g., "rs 4000", "rs. 4000", "4000 rupees", "₹4000", "4000/-")
    # Match currency sign followed by digits, or digits followed by rs/rupees/-
    query_monetary = re.findall(r"(?:rs\b\.?\s*|rupees\s*)?(\d+)(?:\s*(?:rs\b|rupees|/-))?", norm_query)
    for amt in query_monetary:
        if len(amt) >= 3: # 100, 4000, 6000, etc.
            # Check if this monetary amount is matched in the chunk with currency markers
            patterns = [
                rf"\brs\.?\s*{amt}\b",
                rf"\b{amt}\s*(?:rs|rupees|/-)\b",
                rf"\b{amt}\b"
            ]
            matched_monetary = False
            for pat in patterns[:2]:
                if re.search(pat, norm_chunk):
                    boost += 6.0  # High boost for matching exact currency format
                    matched_monetary = True
                    break
            if not matched_monetary:
                if re.search(rf"\b{amt}\b", norm_chunk):
                    # Check if DBT/subsidy/assistance are nearby in the query & chunk
                    if any(w in norm_query for w in ["dbt", "subsidy", "benefit", "assistance", "premium"]):
                        boost += 5.0
                    else:
                        boost += 3.0
                        
    # 3. Regular decimal and integer number matches (e.g., 1.6, 6000)
    query_numbers = re.findall(r"\b\d+(?:\.\d+)?\b", norm_query)
    for num in query_numbers:
        # Skip if already processed as percentage or monetary to avoid double boosting
        if any(num in pct for pct in query_pcts) or any(num in amt for amt in query_monetary):
            continue
        if num in ["1.6", "1.60"]:
            if re.search(r"\b1\.6\b|\b1\.60\b", norm_chunk):
                boost += 5.0
        elif len(num) > 2 or (len(num) == 2 and num not in ["10", "12", "15", "18", "20", "25", "30", "40", "50", "60"]):
            if re.search(rf"\b{re.escape(num)}\b", norm_chunk):
                boost += 3.0
                
    # 4. Distinctive scheme/acronym/domain keyword matches
    query_words = re.sub(r"[^a-zA-Z0-9\s]", " ", query_lower).split()
    distinctive_words = {
        "rythu", "bandhu", "dalit", "kcc", "pmfby", "kisan", "mudra", 
        "svanidhi", "vishwakarma", "bagwani", "atmanirbhar", "aaloo", 
        "chipsona", "drones", "drone", "satellite", "imagery", "insurance", 
        "passport", "scholarship", "sc", "st", "obc", "dbt", "subsidy"
    }
    for qw in query_words:
        if qw in distinctive_words:
            if re.search(rf"\b{re.escape(qw)}\b", chunk_lower):
                boost += 2.0
                
    # 5. Distinctive topic pairs boost (e.g. "solar" + "pump"/"pumps")
    topic_pairs = [
        ({"solar"}, {"pump", "pumps", "irrigation", "plant", "plants"}),
        ({"crop", "crops"}, {"insurance", "damage", "loss", "losses"}),
        ({"street"}, {"vendor", "vendors", "svanidhi"}),
        ({"soil"}, {"health", "card", "cards"}),
        ({"credit"}, {"card", "cards", "kcc"}),
        ({"laptop", "laptops"}, {"distribute", "distribution", "sanction"}),
        ({"goat", "goats", "poultry", "sheep"}, {"unit", "rearing", "farming", "breed"}),
        ({"organic", "natural", "bio", "chemical-free", "chemical free"}, {"farming", "cultivation", "agriculture", "fertilizer", "manure"}),
        ({"post-harvest", "post harvest", "crop", "crops"}, {"losses", "loss", "damage", "damages", "flood", "hailstorm", "insurance", "prevent", "cyclone", "unseasonal"}),
    ]
    for words_a, words_b in topic_pairs:
        if any(w in query_lower for w in words_a) and any(w in query_lower for w in words_b):
            if any(w in chunk_lower for w in words_a) and any(w in chunk_lower for w in words_b):
                boost += 8.0
                
    # 6. Intent-based section header boost
    intent_boost = 0.0
    
    # Eligibility
    if any(w in query_lower for w in ["eligible", "eligibility", "qualify", "patra"]):
        if "eligibility:" in chunk_lower or chunk_lower.startswith("eligibility"):
            intent_boost += 15.0
            
    # Benefits
    if any(w in query_lower for w in ["benefit", "benefits", "amount", "money", "labh", "assistance", "subsidy", "subsidies", "incentive", "rs", "rupee"]):
        if "benefits:" in chunk_lower or chunk_lower.startswith("benefits"):
            intent_boost += 15.0
            
    # Application / Apply
    if any(w in query_lower for w in ["apply", "register", "application", "aavedan", "how to", "procedure", "process"]):
        if "application:" in chunk_lower or "application process:" in chunk_lower or chunk_lower.startswith("application"):
            intent_boost += 15.0
            
    # Documents
    if any(w in query_lower for w in ["document", "documents", "paper", "papers", "aadhaar", "required"]):
        if "documents:" in chunk_lower or "documents required:" in chunk_lower or chunk_lower.startswith("documents"):
            intent_boost += 15.0
            
    # Official Website
    if any(w in query_lower for w in ["website", "portal", "url", "link", "official website", "online portal"]):
        if "official website:" in chunk_lower or chunk_lower.startswith("official website"):
            intent_boost += 15.0

    # Ministry
    if any(w in query_lower for w in ["ministry", "managed by", "administered by", "department", "who runs", "which ministry"]):
        if "ministry:" in chunk_lower or chunk_lower.startswith("ministry"):
            intent_boost += 15.0

    # Subsidy
    if any(w in query_lower for w in ["subsidy", "subsidies", "anudaan"]):
        if "subsidy:" in chunk_lower or chunk_lower.startswith("subsidy"):
            intent_boost += 15.0

    boost += intent_boost
    return boost
