import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_confidence_calculations(recommender):
    profile = {
        "state": "Maharashtra",
        "crop_type": "Cotton",
        "goal": "irrigation"
    }
    norm = recommender._normalize_profile(profile)
    validated, _, _, _ = recommender._validate_profile(norm)
    
    for name in recommender.metadata_registry:
        if "cotton" in name.lower():
            compat, breakdown = recommender._score_candidates_single(name, validated)
            conf_val, conf_level = recommender._calculate_confidence(name, validated, compat, breakdown)
            assert conf_level in ["Excellent Match", "Very Good", "Good", "Moderate", "Weak"]
            break
