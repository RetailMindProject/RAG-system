"""
Intent router for determining whether to use POS live APIs or RAG documents.
Uses keyword-based heuristics to route queries deterministically.
"""
import re
import logging


# Price keywords (English and Arabic)
PRICE_KEYWORDS = [
    # English
    "price", "cost", "how much", "pricing", "priced", "costs",
    "$", "₪", "usd", "ils", "shekel", "shekels", "dollar", "dollars",
    # Arabic
    "سعر", "أسعار", "بكم", "كم سعر", "التكلفة", "الثمن", "كم تكلف", "كم ثمن"
]

# Availability keywords (English and Arabic)
AVAILABILITY_KEYWORDS = [
    # English
    "available", "availability", "in stock", "out of stock", "stock",
    # NOTE: Avoid overly broad verbs like "have/has" because they incorrectly
    # route general questions (e.g., "I have a cracked phone screen") to POS.
    "carry", "carries", "sell", "sells",
    "unavailable", "not available", "discontinued",
    # Arabic
    "متوفر", "موجود", "غير متوفر", "نفد", "نفذ", "عندكم", "عندك",
    "يوجد", "لا يوجد", "متوفر عندكم", "موجود عندكم"
]

# Product lookup patterns
PRODUCT_LOOKUP_PATTERNS = [
    r'\b\d{8,}\b',  # Barcode-like (8+ digits)
    r'\b[A-Z]{2,}\d{3,}\b',  # SKU-like (e.g., "ABC123")
    r'\bdo you have\b',  # English pattern
    r'\bhave you\b',  # English pattern
    r'عندكم',  # Arabic "do you have"
    r'عندك',  # Arabic "do you have" (singular)
]


def route_intent(user_text: str) -> str:
    """
    Route user query to either POS_LIVE or RAG_DOCS based on keywords.
    
    Args:
        user_text: User's query text
    
    Returns:
        "POS_LIVE" if query is about prices/availability/products
        "RAG_DOCS" otherwise (for static info, policies, FAQ)
    """
    if not user_text or not isinstance(user_text, str):
        return "RAG_DOCS"
    
    text_lower = user_text.lower()
    text_original = user_text  # Keep original for Arabic matching
    
    # Check for price keywords
    for keyword in PRICE_KEYWORDS:
        if keyword in text_lower or keyword in text_original:
            return "POS_LIVE"
    
    # Check for availability keywords
    for keyword in AVAILABILITY_KEYWORDS:
        if keyword in text_lower or keyword in text_original:
            return "POS_LIVE"
    
    # Check for product lookup patterns
    for pattern in PRODUCT_LOOKUP_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE) or re.search(pattern, text_original):
            return "POS_LIVE"
    
    # Default to RAG for static information
    return "RAG_DOCS"


