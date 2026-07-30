import os
import sys
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import FarmerRecommender
from config import CSV_DIR

@pytest.fixture(scope="module")
def recommender():
    return FarmerRecommender(CSV_DIR)

def test_crop_ontology_mapping(recommender):
    wheat_ancestors = recommender._get_crop_ancestors("Wheat")
    assert "cereal" in wheat_ancestors
    assert "rabi" in wheat_ancestors
    
    cotton_ancestors = recommender._get_crop_ancestors("Cotton")
    assert "cash crop" in cotton_ancestors
    assert "field crop" in cotton_ancestors
