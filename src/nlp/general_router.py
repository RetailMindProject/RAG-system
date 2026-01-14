"""
General intent router for customer service assistant.
Classifies queries into POS_LIVE, RAG_DOCS, GENERAL_QA, and FOLLOWUP.
"""
import re
import logging
from nlp.intent_router import (
    PRICE_KEYWORDS,
    AVAILABILITY_KEYWORDS,
    PRODUCT_LOOKUP_PATTERNS
)

logger = logging.getLogger(__name__)

# Store-related keywords (for RAG_DOCS)
STORE_INFO_KEYWORDS = [
    # English
    "store", "shop", "department", "section", "hours", "open", "close", "closed",
    "return", "returns", "refund", "policy", "policies", "location", "address",
    "phone", "contact", "delivery", "pickup", "warranty", "guarantee",
    # Arabic
    "متجر", "قسم", "قسم", "ساعات", "فتح", "إغلاق", "مغلق",
    "إرجاع", "استرجاع", "استرداد", "سياسة", "سياسات", "موقع", "عنوان",
    "هاتف", "اتصال", "توصيل", "استلام", "ضمان", "كفالة"
]

# Follow-up patterns (referential questions)
FOLLOWUP_PATTERNS = [
    # English
    r'\b(is|are|do|does|can|will)\s+(it|they|this|that|these|those)\s+',
    r'\b(how|what|when|where)\s+(about|is|are)\s+(it|they|this|that|these|those)',
    r'\b(it|they|this|that|these|those)\s+(is|are|available|in stock|out of stock)',
    # Arabic
    r'هل\s+(هي|هو|هم|هذه|هذا|هؤلاء)',
    r'(هي|هو|هم|هذه|هذا|هؤلاء)\s+(متوفرة|متوفر|متوفرون|متوفرة|متوفر)',
    r'كم\s+(سعر|ثمن)\s+(هي|هو|هم|هذه|هذا|هؤلاء)',
    r'(هي|هو|هم|هذه|هذا|هؤلاء)\s+(متوفرة|متوفر|متوفرون)'
]


def route_general_intent(user_text: str) -> str:
    """
    Route user query to appropriate handler.
    
    Args:
        user_text: User's query text
    
    Returns:
        "POS_LIVE" - Price/availability/product queries
        "RAG_DOCS" - Store info/departments/policies
        "GENERAL_QA" - General non-store questions
        "FOLLOWUP" - Referential short questions
    """
    if not user_text or not isinstance(user_text, str):
        return "GENERAL_QA"
    
    text_lower = user_text.lower()
    text_original = user_text  # Keep original for Arabic matching
    
    # Check for follow-up patterns first (most specific)
    for pattern in FOLLOWUP_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE) or re.search(pattern, text_original):
            return "FOLLOWUP"
    
    # Check for price/availability keywords (POS_LIVE)
    for keyword in PRICE_KEYWORDS:
        if keyword in text_lower or keyword in text_original:
            return "POS_LIVE"
    
    for keyword in AVAILABILITY_KEYWORDS:
        if keyword in text_lower or keyword in text_original:
            return "POS_LIVE"
    
    # Check for product lookup patterns (POS_LIVE)
    for pattern in PRODUCT_LOOKUP_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE) or re.search(pattern, text_original):
            return "POS_LIVE"
    
    # Check for store info keywords (RAG_DOCS)
    for keyword in STORE_INFO_KEYWORDS:
        if keyword in text_lower or keyword in text_original:
            return "RAG_DOCS"
    
    # Default to GENERAL_QA for non-store questions
    return "GENERAL_QA"

