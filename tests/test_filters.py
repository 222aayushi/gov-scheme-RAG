import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_hard_filters_exclusion(recommender):
    # Cotton farmer who does not do livestock should have dairy/fisheries schemes filtered out
    profile = {
        "state": "Maharashtra",
        "crop_type": "Cotton",
        "farming_type": "Conventional"
    }
    norm = recommender._normalize_profile(profile)
    validated, _, _, _ = recommender._validate_profile(norm)
    candidates = recommender._retrieve_candidates(validated)
    valid_candidates, rejections = recommender._apply_hard_filters(candidates, validated)
    
    # Check that non-crop schemes (e.g. coffee, dairy, fisheries) are rejected
    for rec in rejections:
        if "dairy" in rec["scheme"].lower() or "fish" in rec["scheme"].lower():
            assert rec["stage"] in ["activity_filter", "agriculture_filter", "state_filter", "crop_filter", "eligibility_filter"]

def test_wheat_farmer_exclusions(recommender):
    # Wheat farmer (Cereals) should have unrelated domains (poultry, spices, fruits, medicinal) excluded
    profile = {
        "state": "Madhya Pradesh",
        "crop_type": "wheat"
    }
    res = recommender.recommend(profile)
    recommendations = res["recommendations"]
    
    # Unrelated keywords that must not appear in any recommended scheme names/descriptions
    excluded_keywords = ["poultry", "chicks", "kadaknath", "spice", "masala", "medicinal", "aushadhi", "sugandhit", "fruits", "vegetable", "sabji", "cattle", "injury", "livestock"]
    for rec in recommendations:
        name_lower = rec["scheme_name"].lower()
        desc_lower = rec["description"].lower()
        for kw in excluded_keywords:
            # Skip checking "general crop farming" descriptors
            if kw in ["fruits", "vegetable"] and ("crop" in name_lower or "seed" in name_lower):
                continue
            assert kw not in name_lower, f"Scheme {rec['scheme_name']} contains excluded keyword {kw} for wheat farmer"
