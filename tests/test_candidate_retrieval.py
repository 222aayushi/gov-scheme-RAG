import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_candidate_retrieval(recommender):
    profile = {
        "state": "Maharashtra",
        "crop_type": "Cotton",
        "goal": "irrigation",
        "season": "kharif"
    }
    norm = recommender._normalize_profile(profile)
    validated, _, _, _ = recommender._validate_profile(norm)
    candidates = recommender._retrieve_candidates(validated)
    
    assert isinstance(candidates, list)
    assert len(candidates) <= 250
    # Ensure candidates list is not empty
    assert len(candidates) > 0
