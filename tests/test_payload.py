import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_response_payload_structure(recommender):
    profile = {
        "state": "Maharashtra",
        "crop_type": "Cotton",
        "goal": "irrigation"
    }
    res = recommender.recommend(profile)
    assert "metadata" in res
    assert "recommendations" in res
    
    meta = res["metadata"]
    assert meta["engine_version"] == "6.6"
    assert "dataset_version" in meta
    assert meta["returned_count"] > 0
    
    rec = res["recommendations"][0]
    required_keys = [
        "scheme_name", "description", "benefits", "url", "state", "compatibility",
        "confidence", "compatibility_breakdown", "why_recommended", "explanations",
        "matching_crop", "matching_goal", "matching_activity", "recommendation_id",
        "profile_completeness", "missing_fields", "fallback", "fallback_reason"
    ]
    for key in required_keys:
        assert key in rec
