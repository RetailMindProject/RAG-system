"""
Simple language detection utility.
Detects Arabic vs English based on character presence.
"""
import re


def detect_language(text: str) -> str:
    """
    Detect language of text (Arabic or English).
    
    Args:
        text: Input text
    
    Returns:
        "ar" if Arabic characters detected, "en" otherwise
    """
    if not text or not isinstance(text, str):
        return "en"
    
    # Check for Arabic characters (Unicode range: \u0600-\u06FF)
    arabic_pattern = re.compile(r'[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]')
    
    if arabic_pattern.search(text):
        return "ar"
    
    return "en"


