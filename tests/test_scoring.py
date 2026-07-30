import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_compatibility_scoring(recommender):
    profile = {
        "state": "Maharashtra",
        "crop_type": "Cotton",
        "goal": "irrigation"
    }
    norm = recommender._normalize_profile(profile)
    validated, _, _, _ = recommender._validate_profile(norm)
    
    # We find one scheme that matches state/crop
    for name, meta in recommender.metadata_registry.items():
        if "cotton" in name.lower() or any("cotton" in c for c in meta.get("crop_groups", [])):
            compat, breakdown = recommender._score_candidates_single(name, validated)
            assert compat >= 50
            assert "Goal" in breakdown or "Crop" in breakdown
            break
