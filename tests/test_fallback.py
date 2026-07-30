import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_smart_fallback(recommender):
    # Profile with very unlikely inputs to trigger fallback
    profile = {
        "state": "Maharashtra",
        "crop_type": "unknown-crop",
        "goal": "unknown-goal"
    }
    res = recommender.recommend(profile)
    assert res["metadata"]["fallback_used"] is True
    
    for rec in res["recommendations"]:
        assert rec["fallback"] is True
        assert rec["fallback_reason"] != ""
