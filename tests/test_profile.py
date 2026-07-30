import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_profile_normalization(recommender):
    raw_profile = {
        "state": " Maharashtra  ",
        "crop_type": "Cotton",
        "land_size": "2.5",
        "annual_income": None,
        "gender": "Female",
        "age": 45,
        "farming_type": "organic",
        "goal": "irrigation",
        "season": "kharif"
    }
    norm = recommender._normalize_profile(raw_profile)
    assert norm["state"] == "Maharashtra"
    assert norm["crop_type"] == "Cotton"
    assert norm["gender"] == "Female"
    assert norm["farming_type"] == "organic"
    assert norm["goal"] == "irrigation"
    assert norm["season"] == "kharif"

def test_profile_validation_invalid_values(recommender):
    bad_profile = {
        "state": "Maharashtra",
        "crop_type": "Cotton",
        "land_size": -5,
        "annual_income": -10000,
        "age": -12
    }
    norm = recommender._normalize_profile(bad_profile)
    validated, completeness, missing, suggestions = recommender._validate_profile(norm)
    assert validated["land_size"] is None
    assert validated["annual_income"] is None
    assert validated["age"] is None
    assert completeness > 0
    assert "✓ Farming goal" in suggestions
