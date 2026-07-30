import os
import sys
import time
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_cache_hits_and_misses(recommender):
    profile = {
        "state": "Maharashtra",
        "crop_type": "Cotton"
    }
    # Initial request
    res1 = recommender.recommend(profile)
    assert res1["metadata"]["cache_hit"] is False
    
    # Second request (should be a cache hit)
    res2 = recommender.recommend(profile)
    assert res2["metadata"]["cache_hit"] is True
