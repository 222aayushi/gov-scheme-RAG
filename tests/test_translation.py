import pytest
from processing.language_detector import LanguageDetector

def test_language_detector_multilingual():
    detector = LanguageDetector()
    
    # 1. Test Marathi detection & translation
    mr_res = detector.detect("पीएम किसान योजना काय आहे?")
    assert mr_res["detected_language"] == "mr"
    assert "PM" in mr_res["normalized_query"] or "farmer" in mr_res["normalized_query"].lower()
    
    # 2. Test Gujarati detection & translation
    gu_res = detector.detect("પીએમ કિસાન યોજના શું છે?")
    assert gu_res["detected_language"] == "gu"
    assert "PM" in gu_res["normalized_query"] or "farmer" in gu_res["normalized_query"].lower()

    # 3. Test Punjabi detection & translation
    pa_res = detector.detect("ਪੀਐਮ ਕਿਸਾਨ ਯੋਜਨਾ ਕੀ ਹੈ?")
    assert pa_res["detected_language"] == "pa"
    assert "PM" in pa_res["normalized_query"] or "farmer" in pa_res["normalized_query"].lower()

    # 4. Test explicit client language override
    explicit_res = detector.detect("पीएम किसान", client_lang="mr")
    assert explicit_res["detected_language"] == "mr"

    # 5. Test Odia detection & translation
    or_res = detector.detect("ପିଏମ କିସାନ ଯୋଜନା କଣ ଅଟେ?")
    assert or_res["detected_language"] == "or"
    assert "PM" in or_res["normalized_query"] or "farmer" in or_res["normalized_query"].lower()

    # 6. Test Assamese detection & translation
    as_res = detector.detect("পিএম কিষাণ যোজনা কি?")
    assert as_res["detected_language"] == "as"
    assert "PM" in as_res["normalized_query"] or "farmer" in as_res["normalized_query"].lower()

    # 7. Test Urdu detection & translation
    ur_res = detector.detect("پی ایم کسان یوجنا کیا ہے؟")
    assert ur_res["detected_language"] == "ur"
    assert "PM" in ur_res["normalized_query"] or "farmer" in ur_res["normalized_query"].lower()

    # 8. Test Devanagari short query detection (override default detect behavior)
    hi_short_res = detector.detect("पीएम कुसुम")
    assert hi_short_res["detected_language"] == "hi"
    assert "kusum" in hi_short_res["normalized_query"].lower()

def test_category_query_handler():
    from processing.category_handler import CategoryQueryHandler
    from core.document_loader import DocumentLoader
    import os
    from config import CSV_DIR

    loader = DocumentLoader()
    csv_path = os.path.join(CSV_DIR, "government_schemes.csv")
    
    if os.path.exists(csv_path):
        chunks = loader.load_csv(csv_path)
        handler = CategoryQueryHandler(chunks)
        
        # Test category detection
        cat = handler.detect_category("List all schemes related to agriculture.")
        assert cat == "agriculture"
        
        # Test category handling
        res = handler.handle("agriculture")
        assert res is not None
        assert "answer" in res
        assert "| Scheme | Purpose |" in res["answer"]
        assert "PM Kisan Samman Nidhi" in res["answer"] or "Pradhan Mantri Kisan Samman Nidhi" in res["answer"]
