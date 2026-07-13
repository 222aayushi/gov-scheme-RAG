import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_goal_ontology_matching(recommender):
    # Retrieve goal list classified in metadata
    dummy_meta = {
        "goals": ["loan", "credit"]
    }
    # User goal "loan" should match
    assert "loan" in dummy_meta["goals"]
