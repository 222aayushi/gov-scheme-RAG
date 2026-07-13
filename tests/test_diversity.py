import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_diversification_limits(recommender):
    profile = {
        "state": "Maharashtra",
        "crop_type": "Cotton"
    }
    res = recommender.recommend(profile)
    recommendations = res["recommendations"]
    
    activity_counts = {}
    for r in recommendations[:5]:
        pa = r["primary_activity"]
        activity_counts[pa] = activity_counts.get(pa, 0) + 1
        
    for pa, count in activity_counts.items():
        assert count <= 2
