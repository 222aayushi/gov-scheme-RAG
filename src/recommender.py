def recommend(profile: dict) -> list[str]:
    """
    Determines personalized government scheme recommendations for a farmer
    based on their profile attributes (crop type).
    """
    crop = (profile.get("crop") or "").strip().lower()
    
    if not crop:
        return ["PM-KISAN", "KCC"]
        
    if "cotton" in crop:
        return ["PMFBY", "PM-KISAN", "KCC"]
    elif "wheat" in crop:
        return ["PM-KISAN", "RKVY", "KCC"]
    elif "rice" in crop or "paddy" in crop:
        return ["PMFBY", "PM-KISAN", "KCC"]
    elif "sugarcane" in crop:
        return ["PM-KISAN", "PMFBY", "KCC"]
    else:
        return ["PM-KISAN", "KCC"]
