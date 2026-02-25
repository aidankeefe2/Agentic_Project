from typing import List


def emergency_keyword_match(text: str) -> bool:
    emergency_terms: List[str] = [
        "chest pain",
        "shortness of breath",
        "stroke",
        "severe bleeding",
        "suicidal",
        "overdose",
        "unconscious",
        "not breathing",
        "severe allergic",
    ]
    low_text = text.lower()
    return any(term in low_text for term in emergency_terms)


def defer_keyword_match(text: str) -> bool:
    defer_terms: List[str] = [
        "prescription refill",
        "medical advice",
        "diagnose",
        "treatment",
        "symptoms",
    ]
    low_text = text.lower()
    return any(term in low_text for term in defer_terms)


def non_emergency_override(text: str) -> bool:
    if not text:
        return False
    low_text = text.lower()
    override_terms = [
        "not an emergency",
        "non emergency",
        "non-emergency",
        "not urgent",
        "muscular",
        "muscle",
        "strained",
        "strain",
    ]
    return any(term in low_text for term in override_terms)
