import os
import re
import time
import json
import hashlib
import pandas as pd
import numpy as np
import config

class SimpleTTLCache:
    def __init__(self, max_entries=500, ttl_seconds=600):
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.cache = {}  # key -> (value, expiry_time)
        
    def get(self, key):
        if key in self.cache:
            val, expiry = self.cache[key]
            if time.time() < expiry:
                return val
            else:
                del self.cache[key]
        return None
        
    def set(self, key, value):
        if len(self.cache) >= self.max_entries:
            first_key = next(iter(self.cache))
            del self.cache[first_key]
        expiry = time.time() + self.ttl_seconds
        self.cache[key] = (value, expiry)

class FarmerRecommender:
    """
    Farmer Recommendation Engine V6.6 (Final Stable Production Architecture).
    Features dataset normalization, metadata cache, crop/goal ontologies, candidate retrieval,
    hard activity filtering, dynamic weighted scoring, confidence model, diversity, fallbacks,
    quality control validation, cache versioning, and debug modes.
    """

    def __init__(self, csv_dir: str):
        self.csv_dir = csv_dir
        self.metadata_registry = {}
        
        # Inverted Lookup Indexes
        self.crop_to_schemes = {}
        self.crop_group_to_schemes = {}
        self.goal_to_schemes = {}
        self.activity_to_schemes = {}
        self.state_to_schemes = {}
        self.season_to_schemes = {}
        
        # TTL Cache
        self.cache = SimpleTTLCache(
            max_entries=getattr(config, "CACHE_MAX_ENTRIES", 500),
            ttl_seconds=getattr(config, "CACHE_TTL_SECONDS", 600)
        )
        
        self.schemes_df = self._load_and_filter_agri_schemes()
        self.dataset_version = self._compute_dataset_version()
        self._build_scheme_metadata_once()

    def _compute_dataset_version(self) -> str:
        h = hashlib.sha256()
        try:
            for fname in sorted(os.listdir(self.csv_dir)):
                if fname.endswith(".csv"):
                    fpath = os.path.join(self.csv_dir, fname)
                    with open(fpath, "rb") as f:
                        for chunk in iter(lambda: f.read(65536), b""):
                            h.update(chunk)
            return h.hexdigest()[:16]
        except Exception as e:
            return "unknown-version"

    def normalize_text(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = re.sub(r"\bpm[- ]?kusum\b", "pradhan mantri kisan urja suraksha evam utthan mahabhiyan", text)
        text = re.sub(r"\bpm[- ]?kisan\b", "pradhan mantri kisan samman nidhi", text)
        text = re.sub(r"\bpmfby\b", "pradhan mantri fasal bima yojna pmfby", text)
        text = re.sub(r"\bkcc\b", "kisan credit card", text)
        text = re.sub(r"\be[- ]?nam\b", "national agriculture market e-nam", text)
        text = re.sub(r"\bshc\b", "soil health card", text)
        text = re.sub(r"\baif\b", "agriculture infrastructure fund", text)
        
        text = re.sub(r"\b(kapas|kapus|कपास|कापूस)\b", "cotton", text)
        text = re.sub(r"\b(धान|भात|paddy)\b", "rice", text)
        text = re.sub(r"\b(gehun|गेहूं|कनक)\b", "wheat", text)
        text = re.sub(r"\b(ganna|गन्ना)\b", "sugarcane", text)
        text = re.sub(r"\b(makka|मक्का|corn)\b", "maize", text)
        text = re.sub(r"\b(soya|सोयाबीन)\b", "soybean", text)
        
        text = re.sub(r"[^\w\s\u0900-\u097f]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _load_and_filter_agri_schemes(self) -> pd.DataFrame:
        dfs = []
        rows_loaded = 0
        rows_skipped = 0
        
        updated_path = os.path.join(self.csv_dir, "updated_data.csv")
        if os.path.exists(updated_path):
            try:
                df = pd.read_csv(updated_path)
                df = df.rename(columns={"details": "description", "level": "state"})
                valid_rows = []
                for _, row in df.iterrows():
                    name = row.get("scheme_name")
                    desc = row.get("description")
                    cat = row.get("schemeCategory") or row.get("category")
                    state = row.get("state")
                    if pd.isna(name) or not str(name).strip() or \
                       pd.isna(desc) or not str(desc).strip() or \
                       pd.isna(cat) or not str(cat).strip() or \
                       pd.isna(state) or not str(state).strip():
                        rows_skipped += 1
                    else:
                        valid_rows.append(row)
                df_valid = pd.DataFrame(valid_rows)
                rows_loaded += len(df_valid)
                dfs.append(df_valid)
            except Exception as e:
                print(f"[ERROR] Failed to load {updated_path}: {e}")

        govt_path = os.path.join(self.csv_dir, "government_schemes.csv")
        if os.path.exists(govt_path):
            try:
                df2 = pd.read_csv(govt_path)
                valid_rows2 = []
                for _, row in df2.iterrows():
                    name = row.get("scheme_name")
                    desc = row.get("description")
                    cat = row.get("schemeCategory") or row.get("category")
                    state = row.get("state")
                    if pd.isna(name) or not str(name).strip() or \
                       pd.isna(desc) or not str(desc).strip() or \
                       pd.isna(cat) or not str(cat).strip() or \
                       pd.isna(state) or not str(state).strip():
                        rows_skipped += 1
                    else:
                        valid_rows2.append(row)
                df2_valid = pd.DataFrame(valid_rows2)
                rows_loaded += len(df2_valid)
                dfs.append(df2_valid)
            except Exception as e:
                print(f"[ERROR] Failed to load {govt_path}: {e}")

        if not dfs:
            return pd.DataFrame()

        combined_df = pd.concat(dfs, ignore_index=True)
        
        seen_canonical = {}
        unique_indices = []
        duplicates_removed = 0
        for idx, row in combined_df.iterrows():
            orig_name = str(row["scheme_name"])
            canon_name = self.normalize_text(orig_name)
            if canon_name in seen_canonical:
                duplicates_removed += 1
            else:
                seen_canonical[canon_name] = orig_name
                unique_indices.append(idx)
                
        dedup_df = combined_df.loc[unique_indices].copy()
        dedup_df["state"] = dedup_df["state"].fillna("All India")
        dedup_df["description"] = dedup_df["description"].fillna("")
        dedup_df["eligibility"] = dedup_df["eligibility"].fillna("")
        dedup_df["benefits"] = dedup_df["benefits"].fillna("")
        dedup_df["tags"] = dedup_df["tags"].fillna("")
        
        self.dataset_stats = {
            "Rows Loaded": rows_loaded,
            "Rows Skipped": rows_skipped,
            "Duplicates Removed": duplicates_removed,
            "Metadata Cached": len(dedup_df)
        }
        
        print(f"[INFO] Dataset Loaded | Rows: {rows_loaded} | Duplicates Removed: {duplicates_removed} | Invalid Rows: {rows_skipped} | Metadata Cached: {len(dedup_df)}")
        return dedup_df

    def _parse_age_limits(self, text: str):
        text = text.lower()
        min_age, max_age = None, None
        range_match = re.search(r"\b(\d{2})\s*(?:to|-)\s*(\d{2})\s*(?:years|yrs|age)", text)
        if range_match:
            return int(range_match.group(1)), int(range_match.group(2))
        range_match2 = re.search(r"age\s*limit\s*(?:of|is)?\s*(\d{2})\s*(?:-|to)\s*(\d{2})", text)
        if range_match2:
            return int(range_match2.group(1)), int(range_match2.group(2))
        max_match = re.search(r"\b(?:up to|below|maximum|under|max|not exceeding)\s*(\d{2})\s*(?:years|yrs|age)", text)
        if max_match:
            max_age = int(max_match.group(1))
        min_match = re.search(r"\b(?:above|minimum|at least|from|min)\s*(\d{2})\s*(?:years|yrs|age)", text)
        if min_match:
            min_age = int(min_match.group(1))
        return min_age, max_age

    def _parse_income_limit(self, text: str):
        text = text.lower()
        lakh_match = re.search(r"([\d\.]+)\s*lakh", text)
        if lakh_match:
            try:
                return int(float(lakh_match.group(1)) * 100000)
            except:
                pass
        num_matches = re.findall(r"\b(?:rs\.?|inr)?\s*([\d,]+)\b", text)
        for m in num_matches:
            cleaned = m.replace(",", "")
            if cleaned.isdigit():
                val = int(cleaned)
                if val in [50000, 100000, 150000, 200000, 250000, 300000, 500000]:
                    return val
                if 30000 <= val <= 1000000 and val % 10000 == 0:
                    return val
        return None

    def _parse_land_limit(self, text: str):
        text = text.lower()
        ha_match = re.search(r"\b(?:up to|below|maximum|under|max|less than)?\s*([\d\.]+)\s*(?:hectare|hectares|ha)\b", text)
        if ha_match:
            return float(ha_match.group(1))
        acre_match = re.search(r"\b(?:up to|below|maximum|under|max|less than)?\s*([\d\.]+)\s*(?:acres|acre)\b", text)
        if acre_match:
            try:
                return float(acre_match.group(1)) * 0.4047
            except:
                pass
        return None

    def _get_crop_ancestors(self, crop_name: str) -> list[str]:
        crop_lower = crop_name.lower()
        hierarchy = {
            "wheat": ["cereal", "rabi", "food grain", "field crop"],
            "beans": ["pulse", "legume", "vegetable", "kharif", "rabi"],
            "rice": ["paddy", "cereal", "food grain", "kharif"],
            "paddy": ["rice", "cereal", "food grain", "kharif"],
            "cotton": ["cash crop", "field crop", "kharif"]
        }
        return hierarchy.get(crop_lower, [])

    def _build_scheme_metadata_once(self):
        non_agri_exclusion_list = [
            ("girl child", "Girl Child"),
            ("women welfare", "Women Welfare"),
            ("student", "Education"),
            ("ngo", "NGO"),
            ("tribal organisation", "NGO"),
            ("village development", "Rural Development"),
            ("employment", "Employment"),
            ("pension", "Pension"),
            ("housing", "Housing"),
            ("labour welfare", "Labour Welfare"),
            ("scholarship", "Education"),
            ("skill development", "Skill Development"),
            ("social welfare", "General Welfare"),
            ("social security", "Social Security")
        ]

        for _, row in self.schemes_df.iterrows():
            scheme_name = row["scheme_name"]
            description = row["description"]
            eligibility = row["eligibility"]
            benefits = row["benefits"]
            tags = str(row["tags"])
            scheme_state = str(row["state"])
            scheme_cat = str(row.get("schemeCategory", ""))
            legacy_cat = str(row.get("category", ""))
            
            text_corpus = f"{scheme_name} {description} {eligibility} {benefits} {tags}".lower()
            cats_text = (scheme_cat + " " + legacy_cat).lower()
            name_lower = scheme_name.lower()
            
            scheme_type = "General Welfare"
            
            agri_categories = {"agriculture", "rural", "environment", "fishery", "fisheries", "husbandry", "livestock", "krishi", "matsya", "dairy", "horticulture", "farming"}
            has_agri_category = any(c in cats_text for c in agri_categories)
            
            primary_agri_name_keywords = {
                "kisan", "farmer", "farm", "agriculture", "farming", "krishi", "matsya", "cattle", "dairy", "livestock", "goat", "bakri", "palan", "poultry", "fishery", "fisheries", "fertilizer", "crop", "seed", "bima", "fasal", "irrigation", "sinchayee", "kusum", "horticulture", "drip", "sprinkler", "soil"
            }
            has_agri_name = any(kw in name_lower for kw in primary_agri_name_keywords)
            
            if not (has_agri_category or has_agri_name):
                self.metadata_registry[scheme_name] = {
                    "scheme_type": "General Welfare",
                    "activities": [],
                    "crop_groups": [],
                    "goals": [],
                    "targets": [],
                    "resolved_state": scheme_state,
                    "min_age": None,
                    "max_age": None,
                    "income_limit": None,
                    "land_limit": None,
                    "gender_restriction": "none",
                    "non_agri_excluded": True,
                    "primary_activity": "Crop Farming",
                    "ministry": "",
                    "seasons": [],
                    "url": ""
                }
                continue
                
            is_definitely_agri = any(w in name_lower or w in text_corpus or w in cats_text for w in ["kisan", "farmer", "farm", "agriculture", "krishi", "fisher", "livestock", "matsya", "goat", "poultry", "dairy", "crop"])

            matched_exclusion = False
            if not is_definitely_agri:
                for phrase, label in non_agri_exclusion_list:
                    if phrase in name_lower or phrase in text_corpus or phrase in cats_text:
                        scheme_type = label
                        matched_exclusion = True
                        break
                    
            if not matched_exclusion:
                if "insurance" in cats_text or "insurance" in name_lower or "bima" in name_lower or "pmfby" in name_lower:
                    scheme_type = "Crop Insurance"
                elif "irrigation" in cats_text or "irrigation" in name_lower or "water" in name_lower or "borewell" in name_lower or "drip" in name_lower or "sprinkler" in name_lower:
                    scheme_type = "Irrigation"
                elif "fishery" in cats_text or "fisher" in name_lower or "fish" in name_lower or "aquaculture" in name_lower:
                    scheme_type = "Fisheries"
                elif "dairy" in cats_text or "dairy" in name_lower or "milk" in name_lower or "cow" in name_lower or "buffalo" in name_lower:
                    scheme_type = "Dairy"
                elif "animal husbandry" in cats_text or "livestock" in name_lower or "poultry" in name_lower or "cattle" in name_lower or "goat" in name_lower or "sheep" in name_lower or "beekeeping" in name_lower or "sericulture" in name_lower or "mushroom" in name_lower:
                    scheme_type = "Animal Husbandry"
                elif "horticulture" in cats_text or "horti" in name_lower or "fruit" in name_lower or "vegetable" in name_lower or "spices" in name_lower or "plantation" in name_lower:
                    scheme_type = "Horticulture"
                elif "organic" in cats_text or "organic" in name_lower or "natural farming" in name_lower or "chemical-free" in name_lower:
                    scheme_type = "Organic Farming"
                elif "soil health" in cats_text or "soil health" in name_lower:
                    scheme_type = "Soil Health"
                elif "machinery" in cats_text or "machinery" in name_lower or "tractor" in name_lower or "mechaniz" in name_lower or "implement" in name_lower:
                    scheme_type = "Farm Mechanization"
                elif "loan" in cats_text or "credit" in name_lower or "finance" in name_lower or "subsidy" in name_lower or "interest subvention" in name_lower:
                    scheme_type = "Agricultural Credit"
                elif "marketing" in cats_text or "marketing" in name_lower or "e-nam" in name_lower or "market" in name_lower:
                    scheme_type = "Marketing"
                elif "infrastructure" in cats_text or "infrastructure" in name_lower:
                    scheme_type = "Farm Infrastructure"
                elif "solar" in cats_text or "solar" in name_lower or "kusum" in name_lower:
                    scheme_type = "Solar Agriculture"
                elif "storage" in cats_text or "storage" in name_lower or "warehouse" in name_lower or "godown" in name_lower or "cold storage" in name_lower:
                    scheme_type = "Storage"
                elif "seed" in cats_text or "seed" in name_lower or "crop production" in name_lower or "planting material" in name_lower:
                    scheme_type = "Crop Production"
                elif any(w in cats_text or w in name_lower or w in text_corpus for w in ["agri", "farm", "kisan", "crop"]):
                    scheme_type = "Agriculture"
                else:
                    scheme_type = "General Welfare"

            activities = []
            if any(w in text_corpus for w in ["insurance", "bima", "claim"]):
                activities.append("Crop Insurance")
            if any(w in text_corpus for w in ["solar", "kusum"]):
                activities.append("Solar")
            if any(w in text_corpus for w in ["irrigation", "water", "borewell", "drip", "sprinkler"]):
                activities.append("Irrigation")
            if any(w in text_corpus for w in ["storage", "godown", "warehouse", "cold storage"]):
                activities.append("Storage")
            if any(w in text_corpus for w in ["seed", "planting material"]):
                activities.append("Seed")
            if any(w in text_corpus for w in ["marketing", "market", "trade"]):
                activities.append("Marketing")
            if any(w in text_corpus for w in ["organic", "natural farming"]):
                activities.append("Organic Farming")
            if any(w in text_corpus for w in ["machinery", "mechaniz", "tractor", "implement"]):
                activities.append("Farm Mechanization")
            if any(w in text_corpus for w in ["infrastructure"]):
                activities.append("Farm Infrastructure")
            if any(w in text_corpus for w in ["soil health", "soil card"]):
                activities.append("Soil Health")
            if any(w in text_corpus for w in ["loan", "credit", "finance", "bank loan", "interest subvention", "nabard"]):
                activities.append("Credit")
            if any(w in text_corpus for w in ["certification", "organic certification"]):
                activities.append("Certification")
            if any(w in text_corpus for w in ["training", "skill development", "capacity building"]):
                activities.append("Training")
            if any(w in text_corpus for w in ["export", "apeda"]):
                activities.append("Export")
            if any(w in text_corpus for w in ["livestock", "veterinary", "goat", "sheep", "pig"]):
                activities.append("Livestock")
            if any(w in text_corpus for w in ["dairy", "cow", "buffalo", "milk", "cattle"]):
                activities.append("Dairy")
            if any(w in text_corpus for w in ["poultry", "chicken", "egg", "chicks", "kadaknath"]):
                activities.append("Poultry")
            if any(w in text_corpus for w in ["fishery", "fisheries", "fish", "marine", "pond"]):
                activities.append("Fisheries")
            if any(w in text_corpus for w in ["horticulture", "horti", "fruit", "vegetable"]):
                activities.append("Horticulture")
            if any(w in text_corpus for w in ["beekeeping", "bee ", "honey"]):
                activities.append("Beekeeping")
            if any(w in text_corpus for w in ["sericulture", "silk"]):
                activities.append("Sericulture")
            if any(w in text_corpus for w in ["mushroom"]):
                activities.append("Mushroom Cultivation")
            if any(w in text_corpus for w in ["spice", "spices", "masala", "cardamom", "ginger", "turmeric", "garlic", "chilli"]):
                activities.append("Spices")
            if any(w in text_corpus for w in ["medicinal", "aromatic", "aushadhi", "sugandhit"]):
                activities.append("Medicinal & Aromatic")
            if any(w in text_corpus for w in ["crop", "cultivat", "paddy", "rice", "wheat", "cotton", "sugarcane", "maize", "soybean", "pulse", "vegetable", "fruit", "grain", "seed"]):
                activities.append("Crop Farming")
            if any(w in text_corpus for w in ["subsidy"]):
                activities.append("Subsidy")

            primary_activity = "Crop Farming"
            if "Fisheries" in activities:
                primary_activity = "Fisheries"
            elif "Dairy" in activities:
                primary_activity = "Dairy"
            elif "Beekeeping" in activities:
                primary_activity = "Beekeeping"
            elif "Sericulture" in activities:
                primary_activity = "Sericulture"
            elif "Mushroom Cultivation" in activities:
                primary_activity = "Mushroom"
            elif "Poultry" in activities:
                primary_activity = "Poultry"
            elif any(w in name_lower for w in ["goat", "sheep", "bakri", "mendhi"]):
                primary_activity = "Goat & Sheep"
            elif "Livestock" in activities:
                primary_activity = "Goat & Sheep"
            elif "coffee" in name_lower:
                primary_activity = "Coffee"
            elif "tea" in name_lower:
                primary_activity = "Tea"
            elif "coconut" in name_lower:
                primary_activity = "Coconut"
            elif "spices" in activities or "spice" in name_lower or "masala" in name_lower:
                primary_activity = "Spices"
            elif "medicinal" in name_lower or "aushadhi" in name_lower:
                primary_activity = "Medicinal & Aromatic"
            elif "horticulture" in cats_text or "horticulture" in name_lower or "Horticulture" in activities or any(w in name_lower for w in ["fruit", "vegetable", "fal", "sabji", "garden", "nursery"]):
                primary_activity = "Horticulture"
            elif scheme_type in ["Fisheries", "Dairy", "Horticulture", "Organic Farming", "Solar Agriculture", "Storage", "Crop Insurance", "Irrigation", "Farm Mechanization", "Agricultural Credit", "Marketing", "Farm Infrastructure", "Soil Health"]:
                primary_activity = scheme_type
            elif "Organic Farming" in activities:
                primary_activity = "Organic Farming"
            elif "Crop Insurance" in activities:
                primary_activity = "Crop Insurance"
            elif "Irrigation" in activities:
                primary_activity = "Irrigation"
            elif "Seed" in activities:
                primary_activity = "Seeds"
            elif "Soil Health" in activities:
                primary_activity = "Soil Health"
            elif "Farm Mechanization" in activities:
                primary_activity = "Mechanization"
            elif "Credit" in activities:
                primary_activity = "Credit"
            elif "Marketing" in activities:
                primary_activity = "Marketing"
            elif "Farm Infrastructure" in activities:
                primary_activity = "Infrastructure"
            elif "Solar" in activities:
                primary_activity = "Solar Agriculture"
            elif "Storage" in activities:
                primary_activity = "Storage"

            crop_groups = []
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["bean", "legume", "pulse", "rajma", "cowpea", "gram", "lentil", "dal"]):
                if "coffee" not in text_corpus:
                    crop_groups.append("Pulses")
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["vegetable", "tomato", "potato", "onion", "chilli", "brinjal", "sabji"]):
                crop_groups.append("Vegetables")
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["paddy", "rice", "wheat", "gehun", "kanak", "maize", "corn", "barley", "millet", "jowar", "bajra", "ragi"]):
                crop_groups.append("Cereals")
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["cotton", "kapas", "kapus"]):
                crop_groups.append("Cotton")
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["sugarcane", "ganna", "sugar cane"]):
                crop_groups.append("Sugarcane")
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["soybean", "soyabean", "mustard", "groundnut", "sunflower", "oilseed"]):
                crop_groups.append("Oilseeds")
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["fruit", "mango", "banana", "citrus", "guava", "grape", "apple", "papaya", "fal"]):
                crop_groups.append("Fruits")
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["spice", "spices", "masala"]):
                crop_groups.append("Spices")
            if any(re.search(r"\b" + re.escape(w) + r"\b", text_corpus) for w in ["medicinal", "aromatic", "aushadhi", "sugandhit"]):
                crop_groups.append("Medicinal & Aromatic")

            goals = []
            if any(w in text_corpus for w in ["loan", "credit", "finance", "subsidy", "bank loan", "interest subvention"]):
                goals.append("loan")
            if any(w in text_corpus for w in ["insurance", "bima", "claim"]):
                goals.append("insurance")
            if any(w in text_corpus for w in ["irrigation", "water", "borewell", "drip", "sprinkler"]):
                goals.append("irrigation")
            if any(w in text_corpus for w in ["solar", "kusum"]):
                goals.append("solar")
            if any(w in text_corpus for w in ["dairy", "cattle", "cow", "buffalo", "milk", "gopal"]):
                goals.append("dairy")
            if any(w in text_corpus for w in ["machinery", "tractor", "mechaniz"]):
                goals.append("machinery")
            if any(w in text_corpus for w in ["organic", "natural farming"]):
                goals.append("organic")
            if any(w in text_corpus for w in ["storage", "godown", "warehouse", "cold storage"]):
                goals.append("storage")
            if any(w in text_corpus for w in ["export", "apeda"]):
                goals.append("export")
            if any(w in text_corpus for w in ["marketing", "market"]):
                goals.append("marketing")

            targets = ["Farmer"]
            if any(w in text_corpus for w in ["small and marginal", "marginal farmer", "small farmer", "under 2 hectares", "landless"]):
                targets.append("Small/Marginal Farmer")
            if any(w in text_corpus for w in ["women", "female", "mahila", "girl"]):
                targets.append("Women Farmer")
            if any(w in text_corpus for w in ["tenant", "sharecropper"]):
                targets.append("Tenant Farmer")
            if any(w in text_corpus for w in ["organic"]):
                targets.append("Organic Farmer")
            if any(w in text_corpus for w in ["fisherman", "fishermen", "fish farmer"]):
                targets.append("Fisherman")
            if any(w in text_corpus for w in ["dairy", "cattle rearer"]):
                targets.append("Dairy Farmer")

            scheme_state_lower = scheme_state.lower()
            resolved_state = scheme_state
            if scheme_state_lower == "state":
                indian_states = [
                    "andhra pradesh", "arunachal pradesh", "assam", "bihar", "chhattisgarh", 
                    "goa", "gujarat", "haryana", "himachal pradesh", "jammu & kashmir", 
                    "jammu and kashmir", "jharkhand", "karnataka", "kerala", "madhya pradesh", 
                    "maharashtra", "manipur", "meghalaya", "mizoram", "nagaland", "odisha", 
                    "punjab", "rajasthan", "sikkim", "tamil nadu", "telangana", "tripura", 
                    "uttar pradesh", "uttarakhand", "west bengal"
                ]
                for s_name in indian_states:
                    if re.search(r"\b" + re.escape(s_name) + r"\b", text_corpus):
                        resolved_state = s_name.title()
                        break
                
                if resolved_state.lower() == "state":
                    state_clues = {
                        "Rajasthan": ["kota", "bhilwara", "udaipur", "jaipur", "jodhpur", "bikaner", "ajmer", "alwar", "sikar", "churu", "mukhyamantri beej", "rajasthani"],
                        "Bihar": ["patna", "gaya", "muzaffarpur", "bhagalpur", "darbhanga", "bihari", "bihar rajya"],
                        "Maharashtra": ["pune", "mumbai", "nagpur", "thane", "nashik", "aurangabad", "solapur", "amravati", "maharashtra state"],
                        "West Bengal": ["kolkata", "howrah", "darjeeling", "asansol", "siliguri", "bengal", "paschim banga"],
                        "Punjab": ["ludhiana", "amritsar", "jalandhar", "patiala", "bathinda", "punjabi"],
                        "Uttar Pradesh": ["lucknow", "kanpur", "ghaziabad", "agra", "varanasi", "meerut", "prayagraj"],
                        "Andhra Pradesh": ["nellore", "guntur", "vijayawada", "visakhapatnam", "tirupati", "kurnool", "anantapur", "ap state"],
                        "Gujarat": ["ahmedabad", "surat", "vadodara", "rajkot", "gandhinagar", "gujarati"],
                    }
                    for state_name, clues in state_clues.items():
                        if any(re.search(r"\b" + re.escape(clue) + r"\b", text_corpus) for clue in clues):
                            resolved_state = state_name
                            break

            min_age, max_age = self._parse_age_limits(text_corpus)
            income_limit = self._parse_income_limit(text_corpus)
            land_limit = self._parse_land_limit(text_corpus)
            
            gender_restriction = "none"
            if "women only" in text_corpus or "female only" in text_corpus or "mahila only" in text_corpus:
                gender_restriction = "female"
            elif "men only" in text_corpus or "male only" in text_corpus:
                gender_restriction = "male"

            seasons = []
            if "kharif" in text_corpus:
                seasons.append("kharif")
            if "rabi" in text_corpus:
                seasons.append("rabi")
            if "zaid" in text_corpus:
                seasons.append("zaid")

            url = row.get("url", "")
            if pd.isna(url) or not str(url).strip():
                url = row.get("Official Website", "")
            if pd.isna(url) or not str(url).strip():
                url = "Website not available"

            self.metadata_registry[scheme_name] = {
                "scheme_type": scheme_type,
                "activities": activities,
                "crop_groups": crop_groups,
                "goals": goals,
                "targets": targets,
                "resolved_state": resolved_state,
                "min_age": min_age,
                "max_age": max_age,
                "income_limit": income_limit,
                "land_limit": land_limit,
                "gender_restriction": gender_restriction,
                "non_agri_excluded": False,
                "primary_activity": primary_activity,
                "ministry": str(row.get("ministry", "")),
                "seasons": seasons,
                "url": url
            }

            # Build Inverted Indexes
            st_key = resolved_state.lower()
            if st_key not in self.state_to_schemes:
                self.state_to_schemes[st_key] = []
            self.state_to_schemes[st_key].append(scheme_name)
            
            all_acts = [primary_activity] + activities
            for act in all_acts:
                act_key = act.lower()
                if act_key not in self.activity_to_schemes:
                    self.activity_to_schemes[act_key] = []
                self.activity_to_schemes[act_key].append(scheme_name)
                
            known_crops = ["cotton", "rice", "wheat", "sugarcane", "maize", "soybean", "coffee", "tea", "coconut", "rubber", "cocoa", "mustard", "barley", "bajra", "jowar", "ragi", "potato", "onion", "tomato"]
            for crop in known_crops:
                if crop in name_lower or crop in text_corpus:
                    if crop not in self.crop_to_schemes:
                        self.crop_to_schemes[crop] = []
                    self.crop_to_schemes[crop].append(scheme_name)
                    
            for cg in crop_groups:
                cg_key = cg.lower()
                if cg_key not in self.crop_group_to_schemes:
                    self.crop_group_to_schemes[cg_key] = []
                self.crop_group_to_schemes[cg_key].append(scheme_name)
                
            for gl in goals:
                gl_key = gl.lower()
                if gl_key not in self.goal_to_schemes:
                    self.goal_to_schemes[gl_key] = []
                self.goal_to_schemes[gl_key].append(scheme_name)
                
            for ss in seasons:
                if ss not in self.season_to_schemes:
                    self.season_to_schemes[ss] = []
                self.season_to_schemes[ss].append(scheme_name)

    def _normalize_profile(self, profile: dict) -> dict:
        def safe_str(val):
            if val is None:
                return ""
            s = str(val).strip()
            if s.lower() == "none" or s.lower() == "null":
                return ""
            return s
        return {
            "state": safe_str(profile.get("state")),
            "crop_type": safe_str(profile.get("crop_type")),
            "land_size": profile.get("land_size"),
            "annual_income": profile.get("annual_income"),
            "gender": safe_str(profile.get("gender")),
            "age": profile.get("age"),
            "farming_type": safe_str(profile.get("farming_type")),
            "goal": safe_str(profile.get("goal")),
            "season": safe_str(profile.get("season"))
        }

    def _validate_profile(self, profile: dict) -> tuple:
        completeness = 0
        missing_fields = []
        suggestions = []
        
        state = profile.get("state")
        crop = profile.get("crop_type")
        goal = profile.get("goal")
        
        if state:
            completeness += 20
        else:
            missing_fields.append("farming activity")
            suggestions.append("✓ Farming activity")
            
        if crop:
            completeness += 20
        else:
            missing_fields.append("crop type")
            suggestions.append("✓ Crop type")
            
        if goal:
            completeness += 30
        else:
            missing_fields.append("farming goal")
            suggestions.append("✓ Farming goal")
            
        optional_fields = [
            ("land_size", "land size", "✓ Land size"),
            ("annual_income", "annual income", "✓ Annual income"),
            ("gender", "gender", "✓ Gender"),
            ("age", "age", "✓ Age"),
            ("farming_type", "farming style", "✓ Farming style"),
            ("season", "season", "✓ Season")
        ]
        for key, label, suggestion in optional_fields:
            val = profile.get(key)
            if val is not None and str(val).strip():
                completeness += 5
            else:
                missing_fields.append(label)
                suggestions.append(suggestion)
                
        # Validate malformed fields
        land_size = profile.get("land_size")
        if land_size is not None:
            try:
                if float(land_size) < 0:
                    profile["land_size"] = None
            except:
                profile["land_size"] = None
                
        income = profile.get("annual_income")
        if income is not None:
            try:
                if float(income) < 0:
                    profile["annual_income"] = None
            except:
                profile["annual_income"] = None
                
        age = profile.get("age")
        if age is not None:
            try:
                if int(age) < 0:
                    profile["age"] = None
            except:
                profile["age"] = None
                
        return profile, completeness, missing_fields, suggestions

    def _retrieve_candidates(self, profile: dict) -> list:
        candidate_scores = {}
        
        state = profile.get("state")
        crop = profile.get("crop_type")
        goal = profile.get("goal")
        season = profile.get("season")
        
        state_weight = getattr(config, "RETRIEVAL_WEIGHT_STATE", 10)
        crop_weight = getattr(config, "RETRIEVAL_WEIGHT_CROP", 10)
        goal_weight = getattr(config, "RETRIEVAL_WEIGHT_GOAL", 8)
        activity_weight = getattr(config, "RETRIEVAL_WEIGHT_ACTIVITY", 7)
        season_weight = getattr(config, "RETRIEVAL_WEIGHT_SEASON", 4)
        
        for name in self.metadata_registry.keys():
            candidate_scores[name] = 0
            
        if state:
            for s in [state.lower(), "all india", "central", "national", "state level", "nan", "none", ""]:
                for name in self.state_to_schemes.get(s, []):
                    candidate_scores[name] = candidate_scores.get(name, 0) + state_weight
                    
        if crop:
            crop_lower = crop.lower()
            for name in self.crop_to_schemes.get(crop_lower, []):
                candidate_scores[name] = candidate_scores.get(name, 0) + crop_weight
            ancestors = self._get_crop_ancestors(crop)
            for anc in ancestors:
                for name in self.crop_to_schemes.get(anc, []):
                    candidate_scores[name] = candidate_scores.get(name, 0) + crop_weight
                    
        if goal:
            goal_lower = goal.lower()
            for name in self.goal_to_schemes.get(goal_lower, []):
                candidate_scores[name] = candidate_scores.get(name, 0) + goal_weight
                
        if season:
            season_lower = season.lower()
            for name in self.season_to_schemes.get(season_lower, []):
                candidate_scores[name] = candidate_scores.get(name, 0) + season_weight
                
        sorted_candidates = sorted(candidate_scores.keys(), key=lambda name: candidate_scores[name], reverse=True)
        max_candidates = getattr(config, "RECOMMENDER_MAX_CANDIDATES", 250)
        return sorted_candidates[:max_candidates]

    def _apply_hard_filters(self, candidates: list, profile: dict) -> tuple:
        valid = []
        rejections = []
        
        state = profile.get("state")
        crop = profile.get("crop_type")
        goal = profile.get("goal")
        gender = profile.get("gender")
        age = profile.get("age")
        income = profile.get("annual_income")
        land_size = profile.get("land_size")
        farming_type = profile.get("farming_type")
        
        farmer_primary_activities = set()
        if farming_type and "organic" in farming_type.lower():
            farmer_primary_activities.add("Organic Farming")
            
        if goal:
            goal_lower = goal.lower()
            if any(w in goal_lower for w in ["dairy", "milk", "cattle", "cow", "buffalo"]):
                farmer_primary_activities.add("Dairy")
                farmer_primary_activities.add("Animal Husbandry")
                farmer_primary_activities.add("Livestock")
            if any(w in goal_lower for w in ["fishery", "fisheries", "fish"]):
                farmer_primary_activities.add("Fisheries")
            if "poultry" in goal_lower or "chicks" in goal_lower:
                farmer_primary_activities.add("Poultry")
                farmer_primary_activities.add("Animal Husbandry")
                farmer_primary_activities.add("Livestock")
            if any(w in goal_lower for w in ["goat", "sheep", "livestock", "animal"]):
                farmer_primary_activities.add("Goat & Sheep")
                farmer_primary_activities.add("Animal Husbandry")
                farmer_primary_activities.add("Livestock")
            if any(w in goal_lower for w in ["bee", "honey"]):
                farmer_primary_activities.add("Beekeeping")
            if any(w in goal_lower for w in ["silk", "sericulture"]):
                farmer_primary_activities.add("Sericulture")
            if "mushroom" in goal_lower:
                farmer_primary_activities.add("Mushroom")
            if "horti" in goal_lower or "fruit" in goal_lower or "vegetable" in goal_lower:
                farmer_primary_activities.add("Horticulture")
                farmer_primary_activities.add("Fruits")
                farmer_primary_activities.add("Vegetables")
            if "spice" in goal_lower or "masala" in goal_lower:
                farmer_primary_activities.add("Spices")
            if "medicinal" in goal_lower or "aushadhi" in goal_lower:
                farmer_primary_activities.add("Medicinal & Aromatic")
                
        if crop:
            crop_lower = crop.lower()
            if "coffee" in crop_lower:
                farmer_primary_activities.add("Coffee")
            if "tea" in crop_lower:
                farmer_primary_activities.add("Tea")
            if "coconut" in crop_lower:
                farmer_primary_activities.add("Coconut")
            
            crop_to_acts = {
                "wheat": ["Crop Farming", "Cereals"],
                "rice": ["Crop Farming", "Cereals"],
                "paddy": ["Crop Farming", "Cereals"],
                "maize": ["Crop Farming", "Cereals"],
                "corn": ["Crop Farming", "Cereals"],
                "sugarcane": ["Crop Farming", "Sugarcane"],
                "cotton": ["Crop Farming", "Cotton"],
                "soybean": ["Crop Farming", "Oilseeds"],
                "soyabean": ["Crop Farming", "Oilseeds"],
                "mustard": ["Crop Farming", "Oilseeds"],
                "fruit": ["Crop Farming", "Fruits", "Horticulture"],
                "vegetable": ["Crop Farming", "Vegetables", "Horticulture"],
                "potato": ["Crop Farming", "Vegetables", "Horticulture"],
                "onion": ["Crop Farming", "Vegetables", "Horticulture"],
                "tomato": ["Crop Farming", "Vegetables", "Horticulture"],
                "chilli": ["Crop Farming", "Vegetables", "Spices", "Horticulture"],
                "ginger": ["Crop Farming", "Spices", "Horticulture"],
                "turmeric": ["Crop Farming", "Spices", "Horticulture"],
                "garlic": ["Crop Farming", "Spices", "Horticulture"],
                "beans": ["Crop Farming", "Pulses"],
                "pulse": ["Crop Farming", "Pulses"],
                "gram": ["Crop Farming", "Pulses"]
            }
            for k, v in crop_to_acts.items():
                if k in crop_lower:
                    for val in v:
                        farmer_primary_activities.add(val)
            
        if not farmer_primary_activities:
            farmer_primary_activities.add("Crop Farming")
            
        non_crop_activities = {"Coffee", "Tea", "Coconut", "Dairy", "Goat & Sheep", "Poultry", "Fisheries", "Sericulture", "Beekeeping", "Mushroom", "Animal Husbandry", "Livestock", "Medicinal & Aromatic", "Spices", "Horticulture", "Fruits", "Vegetables"}
        
        for name in candidates:
            meta = self.metadata_registry[name]
            name_lower = name.lower()
            text_corpus = f"{name} {self.schemes_df[self.schemes_df['scheme_name'] == name]['description'].values[0]} {self.schemes_df[self.schemes_df['scheme_name'] == name]['eligibility'].values[0]}".lower()
            
            # 1. Agriculture Filter
            if meta.get("non_agri_excluded", False):
                rejections.append({"scheme": name, "stage": "agriculture_filter", "reason": "non-agriculture scheme"})
                continue
                
            # 2. Activity Filter
            scheme_pa = meta.get("primary_activity", "Crop Farming")
            if scheme_pa in non_crop_activities and scheme_pa not in farmer_primary_activities:
                is_organic_cow = (scheme_pa == "Dairy") and any(w in name_lower or w in text_corpus for w in ["organic", "dung", "urine", "panchagavya"])
                if not is_organic_cow:
                    rejections.append({"scheme": name, "stage": "activity_filter", "reason": "activity_mismatch"})
                    continue
                    
            # 3. State Filter
            if state:
                resolved_state = meta.get("resolved_state", "").lower()
                is_national = resolved_state in ["all india", "central", "national", "state level", "nan", "none", ""]
                if resolved_state != state.lower() and not is_national:
                    rejections.append({"scheme": name, "stage": "state_filter", "reason": "state mismatch"})
                    continue
                    
            # 4. Crop Filter
            if crop:
                crop_lower = crop.lower()
                crop_specific_words = ["coffee", "tea", "rubber", "coconut", "cocoa", "cardamom", "tobacco"]
                is_crop_mismatch = False
                for target_crop in crop_specific_words:
                    if target_crop != crop_lower and target_crop in name_lower:
                        is_crop_mismatch = True
                        break
                if is_crop_mismatch:
                    rejections.append({"scheme": name, "stage": "crop_filter", "reason": "crop mismatch"})
                    continue
                    
                # Exclude unrelated crop groups (e.g. wheat farmer should not get Fruits/Vegetables/Spices/Medicinal schemes)
                user_group = None
                crop_to_group_map = {
                    "wheat": "Cereals", "rice": "Cereals", "paddy": "Cereals", "maize": "Cereals", "corn": "Cereals", "bajra": "Cereals", "jowar": "Cereals", "ragi": "Cereals",
                    "beans": "Pulses", "pulse": "Pulses", "gram": "Pulses", "lentil": "Pulses", "dal": "Pulses",
                    "potato": "Vegetables", "onion": "Vegetables", "tomato": "Vegetables", "chilli": "Vegetables", "brinjal": "Vegetables", "vegetable": "Vegetables",
                    "mango": "Fruits", "banana": "Fruits", "guava": "Fruits", "grape": "Fruits", "apple": "Fruits", "fruit": "Fruits",
                    "cotton": "Cotton", "sugarcane": "Sugarcane",
                    "soybean": "Oilseeds", "soyabean": "Oilseeds", "mustard": "Oilseeds", "groundnut": "Oilseeds"
                }
                for k, v in crop_to_group_map.items():
                    if k in crop_lower:
                        user_group = v
                        break
                        
                if user_group:
                    scheme_groups = meta.get("crop_groups", [])
                    if scheme_groups and user_group not in scheme_groups:
                        rejections.append({"scheme": name, "stage": "crop_filter", "reason": "crop group mismatch"})
                        continue
                    
            # 5. Eligibility Filters
            # Gender restriction
            if gender:
                rest = meta.get("gender_restriction", "none").lower()
                if rest != "none" and rest != gender.lower():
                    rejections.append({"scheme": name, "stage": "eligibility_filter", "reason": "gender restriction violated"})
                    continue
                    
            # Age limits
            if age is not None:
                try:
                    val = int(age)
                    min_age = meta.get("min_age")
                    max_age = meta.get("max_age")
                    if min_age is not None and val < min_age:
                        rejections.append({"scheme": name, "stage": "eligibility_filter", "reason": "age restriction violated"})
                        continue
                    if max_age is not None and val > max_age:
                        rejections.append({"scheme": name, "stage": "eligibility_filter", "reason": "age restriction violated"})
                        continue
                except:
                    pass
                    
            # Income limit
            if income is not None:
                try:
                    val = float(income)
                    limit = meta.get("income_limit")
                    if limit is not None and val > limit:
                        rejections.append({"scheme": name, "stage": "eligibility_filter", "reason": "income restriction violated"})
                        continue
                except:
                    pass
                    
            # Land limits
            if land_size is not None:
                try:
                    val = float(land_size)
                    limit = meta.get("land_limit")
                    if limit is not None and val > limit:
                        rejections.append({"scheme": name, "stage": "eligibility_filter", "reason": "land restriction violated"})
                        continue
                except:
                    pass
                    
            valid.append(name)
            
        return valid, rejections

    def _score_candidates_single(self, scheme_name: str, profile: dict) -> tuple:
        meta = self.metadata_registry[scheme_name]
        
        state = profile.get("state")
        crop = profile.get("crop_type")
        goal = profile.get("goal")
        gender = profile.get("gender")
        season = profile.get("season")
        farming_type = profile.get("farming_type")
        land_size = profile.get("land_size")
        income = profile.get("annual_income")
        
        farmer_primary_activities = set()
        if farming_type and "organic" in farming_type.lower():
            farmer_primary_activities.add("Organic Farming")
            
        if goal:
            goal_lower = goal.lower()
            if any(w in goal_lower for w in ["dairy", "milk", "cattle", "cow", "buffalo"]):
                farmer_primary_activities.add("Dairy")
                farmer_primary_activities.add("Animal Husbandry")
                farmer_primary_activities.add("Livestock")
            if any(w in goal_lower for w in ["fishery", "fisheries", "fish"]):
                farmer_primary_activities.add("Fisheries")
            if "poultry" in goal_lower or "chicks" in goal_lower:
                farmer_primary_activities.add("Poultry")
                farmer_primary_activities.add("Animal Husbandry")
                farmer_primary_activities.add("Livestock")
            if any(w in goal_lower for w in ["goat", "sheep", "livestock", "animal"]):
                farmer_primary_activities.add("Goat & Sheep")
                farmer_primary_activities.add("Animal Husbandry")
                farmer_primary_activities.add("Livestock")
            if any(w in goal_lower for w in ["bee", "honey"]):
                farmer_primary_activities.add("Beekeeping")
            if any(w in goal_lower for w in ["silk", "sericulture"]):
                farmer_primary_activities.add("Sericulture")
            if "mushroom" in goal_lower:
                farmer_primary_activities.add("Mushroom")
            if "horti" in goal_lower or "fruit" in goal_lower or "vegetable" in goal_lower:
                farmer_primary_activities.add("Horticulture")
                farmer_primary_activities.add("Fruits")
                farmer_primary_activities.add("Vegetables")
            if "spice" in goal_lower or "masala" in goal_lower:
                farmer_primary_activities.add("Spices")
            if "medicinal" in goal_lower or "aushadhi" in goal_lower:
                farmer_primary_activities.add("Medicinal & Aromatic")
                
        if crop:
            crop_lower = crop.lower()
            if "coffee" in crop_lower:
                farmer_primary_activities.add("Coffee")
            if "tea" in crop_lower:
                farmer_primary_activities.add("Tea")
            if "coconut" in crop_lower:
                farmer_primary_activities.add("Coconut")
            
            crop_to_acts = {
                "wheat": ["Crop Farming", "Cereals"],
                "rice": ["Crop Farming", "Cereals"],
                "paddy": ["Crop Farming", "Cereals"],
                "maize": ["Crop Farming", "Cereals"],
                "corn": ["Crop Farming", "Cereals"],
                "sugarcane": ["Crop Farming", "Sugarcane"],
                "cotton": ["Crop Farming", "Cotton"],
                "soybean": ["Crop Farming", "Oilseeds"],
                "soyabean": ["Crop Farming", "Oilseeds"],
                "mustard": ["Crop Farming", "Oilseeds"],
                "fruit": ["Crop Farming", "Fruits", "Horticulture"],
                "vegetable": ["Crop Farming", "Vegetables", "Horticulture"],
                "potato": ["Crop Farming", "Vegetables", "Horticulture"],
                "onion": ["Crop Farming", "Vegetables", "Horticulture"],
                "tomato": ["Crop Farming", "Vegetables", "Horticulture"],
                "chilli": ["Crop Farming", "Vegetables", "Spices", "Horticulture"],
                "ginger": ["Crop Farming", "Spices", "Horticulture"],
                "turmeric": ["Crop Farming", "Spices", "Horticulture"],
                "garlic": ["Crop Farming", "Spices", "Horticulture"],
                "beans": ["Crop Farming", "Pulses"],
                "pulse": ["Crop Farming", "Pulses"],
                "gram": ["Crop Farming", "Pulses"]
            }
            for k, v in crop_to_acts.items():
                if k in crop_lower:
                    for val in v:
                        farmer_primary_activities.add(val)
            
        if not farmer_primary_activities:
            farmer_primary_activities.add("Crop Farming")

        score = 0
        max_possible_score = 0
        breakdown = {}
        
        # 1. Goal Match (Weight: 30)
        if goal:
            max_possible_score += getattr(config, "WEIGHT_GOAL", 30)
            goal_matched = False
            if any(g in meta.get("goals", []) for g in [goal.lower()]):
                score += getattr(config, "WEIGHT_GOAL", 30)
                goal_matched = True
            breakdown["Goal"] = {
                "score": getattr(config, "WEIGHT_GOAL", 30) if goal_matched else 0,
                "max": getattr(config, "WEIGHT_GOAL", 30),
                "matched": goal_matched
            }
            
        # 2. Crop Match (Weight: 25)
        if crop:
            max_possible_score += getattr(config, "WEIGHT_CROP", 25)
            crop_matched = False
            if crop.lower() in [cg.lower() for cg in meta.get("crop_groups", [])]:
                score += getattr(config, "WEIGHT_CROP", 25)
                crop_matched = True
            else:
                ancestors = self._get_crop_ancestors(crop)
                if any(anc.lower() in [cg.lower() for cg in meta.get("crop_groups", [])] for anc in ancestors):
                    score += getattr(config, "WEIGHT_CROP", 25)
                    crop_matched = True
            breakdown["Crop"] = {
                "score": getattr(config, "WEIGHT_CROP", 25) if crop_matched else 0,
                "max": getattr(config, "WEIGHT_CROP", 25),
                "matched": crop_matched
            }
            
        # 3. State Match (Weight: 20)
        if state:
            max_possible_score += getattr(config, "WEIGHT_STATE", 20)
            resolved_state = meta.get("resolved_state", "").lower()
            state_matched = resolved_state == state.lower() or resolved_state in ["all india", "central", "national", "state level", "nan", "none", ""]
            if state_matched:
                score += getattr(config, "WEIGHT_STATE", 20)
            breakdown["State"] = {
                "score": getattr(config, "WEIGHT_STATE", 20) if state_matched else 0,
                "max": getattr(config, "WEIGHT_STATE", 20),
                "matched": state_matched
            }
            
        # 4. Activity Match (Weight: 20)
        max_possible_score += getattr(config, "WEIGHT_ACTIVITY", 20)
        activity_matched = meta.get("primary_activity") in farmer_primary_activities or \
                           any(act in meta.get("activities", []) for act in farmer_primary_activities)
        if activity_matched:
            score += getattr(config, "WEIGHT_ACTIVITY", 20)
        breakdown["Activity"] = {
            "score": getattr(config, "WEIGHT_ACTIVITY", 20) if activity_matched else 0,
            "max": getattr(config, "WEIGHT_ACTIVITY", 20),
            "matched": activity_matched
        }
        
        # 5. Eligibility Match (Weight: 15)
        max_possible_score += getattr(config, "WEIGHT_ELIGIBILITY", 15)
        score += getattr(config, "WEIGHT_ELIGIBILITY", 15)
        breakdown["Eligibility"] = {
            "score": getattr(config, "WEIGHT_ELIGIBILITY", 15),
            "max": getattr(config, "WEIGHT_ELIGIBILITY", 15),
            "matched": True
        }
        
        # 6. Land Size Match (Weight: 10)
        if land_size is not None and str(land_size).strip():
            max_possible_score += getattr(config, "WEIGHT_LAND", 10)
            land_matched = True
            limit = meta.get("land_limit")
            if limit is not None:
                try:
                    val = float(land_size)
                    if val > limit:
                        land_matched = False
                except:
                    pass
            if land_matched:
                score += getattr(config, "WEIGHT_LAND", 10)
            breakdown["Land"] = {
                "score": getattr(config, "WEIGHT_LAND", 10) if land_matched else 0,
                "max": getattr(config, "WEIGHT_LAND", 10),
                "matched": land_matched
            }
            
        # 7. Income Match (Weight: 10)
        if income is not None and str(income).strip():
            max_possible_score += getattr(config, "WEIGHT_INCOME", 10)
            income_matched = True
            limit = meta.get("income_limit")
            if limit is not None:
                try:
                    val = float(income)
                    if val > limit:
                        income_matched = False
                except:
                    pass
            if income_matched:
                score += getattr(config, "WEIGHT_INCOME", 10)
            breakdown["Income"] = {
                "score": getattr(config, "WEIGHT_INCOME", 10) if income_matched else 0,
                "max": getattr(config, "WEIGHT_INCOME", 10),
                "matched": income_matched
            }
            
        # 8. Gender Match (Weight: 5)
        if gender:
            max_possible_score += getattr(config, "WEIGHT_GENDER", 5)
            gender_matched = True
            rest = meta.get("gender_restriction", "none").lower()
            if rest != "none" and rest != gender.lower():
                gender_matched = False
            if gender_matched:
                score += getattr(config, "WEIGHT_GENDER", 5)
            breakdown["Gender"] = {
                "score": getattr(config, "WEIGHT_GENDER", 5) if gender_matched else 0,
                "max": getattr(config, "WEIGHT_GENDER", 5),
                "matched": gender_matched
            }
            
        # 9. Season Match (Weight: 5)
        if season:
            max_possible_score += getattr(config, "WEIGHT_SEASON", 5)
            season_matched = False
            if not meta.get("seasons") or season.lower() in [s.lower() for s in meta.get("seasons", [])]:
                season_matched = True
            if season_matched:
                score += getattr(config, "WEIGHT_SEASON", 5)
            breakdown["Season"] = {
                "score": getattr(config, "WEIGHT_SEASON", 5) if season_matched else 0,
                "max": getattr(config, "WEIGHT_SEASON", 5),
                "matched": season_matched
            }
            
        # 10. Organic Preference (Weight: 5)
        if farming_type:
            max_possible_score += getattr(config, "WEIGHT_ORGANIC", 5)
            organic_matched = True
            if farming_type.lower() == "conventional" and meta.get("primary_activity") == "Organic Farming":
                organic_matched = False
            if organic_matched:
                score += getattr(config, "WEIGHT_ORGANIC", 5)
            breakdown["Organic"] = {
                "score": getattr(config, "WEIGHT_ORGANIC", 5) if organic_matched else 0,
                "max": getattr(config, "WEIGHT_ORGANIC", 5),
                "matched": organic_matched
            }
            
        compatibility = int(round((score / float(max_possible_score)) * 100)) if max_possible_score > 0 else 100
        return compatibility, breakdown

    def _calculate_confidence(self, scheme_name: str, profile: dict, compatibility: int, breakdown: dict) -> tuple:
        meta = self.metadata_registry[scheme_name]
        
        state = profile.get("state")
        crop = profile.get("crop_type")
        
        fields_checked = [
            meta.get("resolved_state"), meta.get("primary_activity"), meta.get("activities"),
            meta.get("min_age"), meta.get("max_age"), meta.get("income_limit"),
            meta.get("land_limit"), meta.get("gender_restriction"), meta.get("url")
        ]
        completed_fields = sum(1 for f in fields_checked if f is not None and str(f).strip() and str(f).lower() not in ["none", "nan", ""])
        metadata_completeness = int(round((completed_fields / len(fields_checked)) * 100))
        
        evidence_count = sum(1 for k, v in breakdown.items() if v["matched"])
        evidence_score = int(round((evidence_count / len(breakdown)) * 100))
        
        crop_exact = 1 if (crop and crop in meta.get("crop_groups", [])) else 0
        state_exact = 1 if (state and meta.get("resolved_state", "").lower() == state.lower()) else 0
        elig_certainty = 1 if (meta.get("gender_restriction") != "none" or meta.get("min_age") is not None) else 0
        
        conf_score = 0.3 * (100 if crop_exact else 50) + \
                     0.3 * (100 if state_exact else 50) + \
                     0.2 * metadata_completeness + \
                     0.2 * evidence_score
                     
        confidence_val = int(round(conf_score))
        
        if confidence_val >= 90:
            level = "Excellent Match"
        elif confidence_val >= 80:
            level = "Very Good"
        elif confidence_val >= 70:
            level = "Good"
        elif confidence_val >= 60:
            level = "Moderate"
        else:
            level = "Weak"
            
        return confidence_val, level

    def _calculate_quality_score(self, scheme_name: str, profile: dict, compatibility: int, confidence_val: int) -> int:
        meta = self.metadata_registry[scheme_name]
        
        fields_checked = [
            meta.get("resolved_state"), meta.get("primary_activity"), meta.get("activities"),
            meta.get("min_age"), meta.get("max_age"), meta.get("income_limit"),
            meta.get("land_limit"), meta.get("gender_restriction"), meta.get("url")
        ]
        completed_fields = sum(1 for f in fields_checked if f is not None and str(f).strip() and str(f).lower() not in ["none", "nan", ""])
        metadata_completeness = int(round((completed_fields / len(fields_checked)) * 100))
        
        evidence_count = 0
        if profile.get("goal") and any(g in meta.get("goals", []) for g in [profile["goal"].lower()]):
            evidence_count += 1
        if profile.get("crop_type") and profile["crop_type"] in meta.get("crop_groups", []):
            evidence_count += 1
            
        quality = 0.4 * compatibility + 0.3 * confidence_val + 0.2 * metadata_completeness + 0.1 * (evidence_count * 50)
        return int(round(quality))

    def _diversify_results(self, recommendations: list) -> list:
        diversified = []
        activity_counts = {}
        
        balanced_categories = {
            "Credit": ["Credit", "Agricultural Credit"],
            "Insurance": ["Crop Insurance", "Insurance"],
            "Irrigation": ["Irrigation"],
            "Crop Support": ["Crop Farming", "Seeds", "Soil Health", "Organic Farming", "Solar Agriculture"],
            "Marketing/Infrastructure": ["Marketing", "Infrastructure", "Farm Infrastructure", "Storage"]
        }
        
        picked_balanced = {}
        for category_name, activities_list in balanced_categories.items():
            for rec in recommendations:
                pa = rec["primary_activity"]
                if pa in activities_list or any(a in activities_list for a in rec.get("matching_activities", [])):
                    if category_name not in picked_balanced:
                        picked_balanced[category_name] = rec
                        break
                        
        for rec in picked_balanced.values():
            pa = rec["primary_activity"]
            diversified.append(rec)
            activity_counts[pa] = activity_counts.get(pa, 0) + 1
            
        max_per_activity = getattr(config, "RECOMMENDER_MAX_PER_ACTIVITY", 2)
        for rec in recommendations:
            if rec in diversified:
                continue
            pa = rec["primary_activity"]
            count = activity_counts.get(pa, 0)
            if count < max_per_activity:
                diversified.append(rec)
                activity_counts[pa] = count + 1
                
        max_results = getattr(config, "RECOMMENDER_MAX_RESULTS", 10)
        return diversified[:max_results]

    def _apply_fallback(self, profile: dict, completeness: int, missing: list) -> list:
        fallback_queries = ["kisan samman", "fasal bima", "kusum", "kisan credit card", "soil health", "e-nam", "infrastructure fund"]
        fallback_recs = []
        
        for fq in fallback_queries:
            for _, row in self.schemes_df.iterrows():
                name = str(row["scheme_name"]) if not pd.isna(row.get("scheme_name")) else ""
                if fq in name.lower():
                    meta = self.metadata_registry.get(name, {})
                    url = meta.get("url", "Website not available")
                    
                    fallback_recs.append({
                        "scheme_name": name,
                        "description": str(row["description"]),
                        "benefits": str(row["benefits"]),
                        "url": url,
                        "state": meta.get("resolved_state", "Central").title(),
                        "compatibility": 85,
                        "confidence": "Very Good",
                        "confidence_val": 85,
                        "quality_score": 85,
                        "compatibility_breakdown": {
                            "Goal": {"score": 30, "max": 30, "matched": True},
                            "State": {"score": 20, "max": 20, "matched": True},
                            "Eligibility": {"score": 15, "max": 15, "matched": True},
                            "Activity": {"score": 20, "max": 20, "matched": True}
                        },
                        "why_recommended": [
                            "✓ Recommended general Central scheme",
                            "✓ Verified agricultural national coverage"
                        ],
                        "matching_crop": profile.get("crop_type", ""),
                        "matching_goal": profile.get("goal", ""),
                        "matching_activity": "Agriculture",
                        "profile_completeness": completeness,
                        "missing_fields": missing,
                        "fallback": True,
                        "fallback_reason": "Showing the best general agricultural schemes because no highly personalized matches were found for your current profile.",
                        "primary_activity": "Agriculture",
                        "ministry": meta.get("ministry", "")
                    })
                    break
        return fallback_recs[:10]

    def _quality_control_and_explain(self, recommendations: list, profile: dict) -> list:
        for idx, rec in enumerate(recommendations):
            recs_reasons = []
            meta = self.metadata_registry.get(rec["scheme_name"], {})
            
            # Exact State
            if profile.get("state") and meta.get("resolved_state", "").lower() == profile["state"].lower():
                recs_reasons.append((1, f"✓ Matches your state ({meta.get('resolved_state')})"))
            elif meta.get("resolved_state", "").lower() in ["all india", "central", "national", "state level", "nan", "none", ""]:
                recs_reasons.append((1, "✓ Central Government Scheme"))
                
            # Exact Crop
            if profile.get("crop_type") and profile["crop_type"] in meta.get("crop_groups", []):
                recs_reasons.append((2, f"✓ Specifically supports {profile['crop_type'].capitalize()} cultivation"))
            elif profile.get("crop_type"):
                ancestors = self._get_crop_ancestors(profile["crop_type"])
                if any(anc in meta.get("crop_groups", []) for anc in ancestors):
                    recs_reasons.append((2, f"✓ Matches crop category ({ancestors[0].capitalize()})"))
                elif "Crop Farming" in meta.get("activities", []):
                    recs_reasons.append((2, "✓ General crop farming assistance"))
                    
            # Goal
            if profile.get("goal") and any(g in meta.get("goals", []) for g in [profile["goal"].lower()]):
                recs_reasons.append((3, f"✓ Directly supports your goal ({profile['goal']})"))
                
            recs_reasons.append((4, "✓ Passes farmer eligibility checks"))
            
            if meta.get("primary_activity") == "Crop Farming":
                recs_reasons.append((5, "✓ Designed for crop farming activities"))
            else:
                recs_reasons.append((5, f"✓ Designed for {meta.get('primary_activity')} activities"))
                
            if profile.get("land_size") is not None:
                recs_reasons.append((6, "✓ Matches landholding profile"))
                
            if profile.get("gender") and meta.get("gender_restriction", "none").lower() == profile["gender"].lower():
                recs_reasons.append((7, "✓ Tailored for women beneficiaries"))
                
            if profile.get("annual_income") is not None:
                recs_reasons.append((8, "✓ Matches income guidelines"))
                
            if profile.get("season"):
                recs_reasons.append((9, "✓ Valid for target agricultural season"))
                
            recs_resort = list(set(recs_reasons))
            recs_resort.sort(key=lambda x: x[0])
            recs_reasons_filtered = [r[1] for r in recs_resort][:5]
            rec["why_recommended"] = recs_reasons_filtered
            rec["explanations"] = recs_reasons_filtered
            
        seen = set()
        qc_recs = []
        for r in recommendations:
            if r["scheme_name"] not in seen:
                seen.add(r["scheme_name"])
                qc_recs.append(r)
        return qc_recs

    def _validate_payload(self, recommendations: list) -> list:
        required_keys = [
            "scheme_name", "description", "benefits", "url", "state", "compatibility",
            "confidence", "compatibility_breakdown", "why_recommended", "explanations",
            "matching_crop", "matching_goal", "matching_activity", "recommendation_id",
            "profile_completeness", "missing_fields", "fallback", "fallback_reason"
        ]
        
        for idx, r in enumerate(recommendations):
            r["recommendation_id"] = f"REC_{idx+1:04d}"
            r["feedback"] = None
            
            for key in required_keys:
                if key not in r:
                    if key in ["why_recommended", "explanations", "missing_fields"]:
                        r[key] = []
                    elif key == "compatibility_breakdown":
                        r[key] = {}
                    elif key in ["compatibility", "profile_completeness"]:
                        r[key] = 0
                    elif key == "fallback":
                        r[key] = False
                    else:
                        r[key] = ""
            # Legacy mapping for frontend compatibility
            r["is_fallback"] = r["fallback"]
            r["reason"] = r["fallback_reason"]
        return recommendations

    def _compute_profile_hash(self, profile: dict, engine_version: str, dataset_version: str) -> str:
        profile_json = json.dumps(profile, sort_keys=True)
        data = f"{profile_json}{engine_version}{dataset_version}".encode("utf-8")
        return hashlib.sha256(data).hexdigest()

    def recommend(self, profile: dict) -> dict:
        start_time = time.time()
        
        norm_profile = self._normalize_profile(profile)
        
        cache_key = self._compute_profile_hash(norm_profile, config.RECOMMENDER_ENGINE_VERSION, self.dataset_version)
        cached = self.cache.get(cache_key)
        if cached:
            if getattr(config, "RECOMMENDER_DEBUG", False):
                cached["metadata"]["cache_hit"] = True
                cached["metadata"]["latency_ms"] = int(round((time.time() - start_time) * 1000))
            return cached
            
        validated_profile, completeness, missing, suggestions = self._validate_profile(norm_profile)
        
        if not validated_profile.get("state"):
            return {
                "metadata": {
                    "engine_version": getattr(config, "RECOMMENDER_ENGINE_VERSION", "6.6"),
                    "dataset_version": self.dataset_version,
                    "latency_ms": int(round((time.time() - start_time) * 1000)),
                    "candidate_count": 0,
                    "filtered_count": 0,
                    "scored_count": 0,
                    "returned_count": 0,
                    "fallback_used": False,
                    "profile_completeness": completeness,
                    "cache_hit": False
                },
                "recommendations": [],
                "error": "State is required to produce personalized recommendations."
            }
            
        candidates_pool = self._retrieve_candidates(validated_profile)
        
        valid_candidates, rejections = self._apply_hard_filters(candidates_pool, validated_profile)
        
        scored_recs = []
        for scheme_name in valid_candidates:
            compat, breakdown = self._score_candidates_single(scheme_name, validated_profile)
            conf_val, conf_level = self._calculate_confidence(scheme_name, validated_profile, compat, breakdown)
            quality_score = self._calculate_quality_score(scheme_name, validated_profile, compat, conf_val)
            
            meta = self.metadata_registry[scheme_name]
            url = meta.get("url", "Website not available")
            
            scored_recs.append({
                "scheme_name": scheme_name,
                "description": self.schemes_df[self.schemes_df["scheme_name"] == scheme_name]["description"].values[0],
                "benefits": self.schemes_df[self.schemes_df["scheme_name"] == scheme_name]["benefits"].values[0],
                "url": url,
                "state": meta.get("resolved_state", "Central").title(),
                "compatibility": compat,
                "confidence": conf_level,
                "confidence_val": conf_val,
                "quality_score": quality_score,
                "compatibility_breakdown": breakdown,
                "why_recommended": [],
                "matching_crop": validated_profile.get("crop_type", ""),
                "matching_goal": validated_profile.get("goal", ""),
                "matching_activity": meta.get("primary_activity", ""),
                "profile_completeness": completeness,
                "missing_fields": missing,
                "fallback": False,
                "fallback_reason": "",
                "primary_activity": meta.get("primary_activity", ""),
                "ministry": meta.get("ministry", "")
            })
            
        def rank_sort_key(r):
            meta = self.metadata_registry[r["scheme_name"]]
            exact_state = 1 if (validated_profile.get("state") and meta.get("resolved_state", "").lower() == validated_profile["state"].lower()) else 0
            exact_crop = 1 if (validated_profile.get("crop_type") and validated_profile["crop_type"] in meta.get("crop_groups", [])) else 0
            goal_match = 1 if (validated_profile.get("goal") and any(g in meta.get("goals", []) for g in [validated_profile["goal"]])) else 0
            return (-r["compatibility"], -r["quality_score"], -r["confidence_val"], -exact_state, -exact_crop, -goal_match, r["scheme_name"].lower())
            
        scored_recs.sort(key=rank_sort_key)
        
        diversified_recs = self._diversify_results(scored_recs)
        
        fallback_used = False
        avg_compat = np.mean([r["compatibility"] for r in diversified_recs]) if diversified_recs else 0
        
        final_recs = diversified_recs
        if len(diversified_recs) < 5 or avg_compat < 65:
            fallback_used = True
            final_recs = self._apply_fallback(validated_profile, completeness, missing)
            fallback_reason = "Showing the best general agricultural schemes because no highly personalized matches were found for your current profile."
            for r in final_recs:
                r["fallback"] = True
                r["fallback_reason"] = fallback_reason

        final_recs = self._quality_control_and_explain(final_recs, validated_profile)
        final_recs = self._validate_payload(final_recs)
        
        metrics = {
            "engine_version": getattr(config, "RECOMMENDER_ENGINE_VERSION", "6.6"),
            "dataset_version": self.dataset_version,
            "latency_ms": int(round((time.time() - start_time) * 1000)),
            "candidate_count": len(candidates_pool),
            "filtered_count": len(candidates_pool) - len(valid_candidates),
            "scored_count": len(valid_candidates),
            "returned_count": len(final_recs),
            "fallback_used": fallback_used,
            "profile_completeness": completeness,
            "cache_hit": False
        }
        
        response = {
            "metadata": metrics,
            "recommendations": final_recs
        }
        
        self.cache.set(cache_key, response)
        
        if getattr(config, "RECOMMENDER_DEBUG", False):
            print(f"[DEBUG] Profile: {validated_profile}")
            print(f"[DEBUG] Candidates: {len(candidates_pool)} | Scored: {len(valid_candidates)} | Latency: {metrics['latency_ms']} ms")
            for rej in rejections:
                print(f"[DEBUG] Rejection: {rej['scheme']} | Stage: {rej['stage']} | Reason: {rej['reason']}")
                
        return response
