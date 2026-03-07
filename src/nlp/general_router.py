"""
General intent router for customer service assistant.
Classifies queries into POS_LIVE, RAG_DOCS, GENERAL_QA, and FOLLOWUP.
"""
import re
import logging
from typing import Optional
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
    # Avoid matching generic "phone" (e.g., "I have a cracked phone screen") as store info.
    "phone number", "contact", "delivery", "pickup", "warranty", "guarantee",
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
    r'\b(how\s+much|what.*price|what.*cost)\s+(is|are)\s+(it|they|this|that|these|those)',
    r'\b(it|they|this|that|these|those)\s+(price|cost)',
    # Arabic - with separate pronouns
    r'هل\s+(هي|هو|هم|هذه|هذا|هؤلاء)',
    r'(هي|هو|هم|هذه|هذا|هؤلاء)\s+(متوفرة|متوفر|متوفرون|متوفرة|متوفر)',
    r'كم\s+(سعر|ثمن)\s+(هي|هو|هم|هذه|هذا|هؤلاء)',
    r'(هي|هو|هم|هذه|هذا|هؤلاء)\s+(متوفرة|متوفر|متوفرون)',
    # Arabic - with attached pronouns (possessive suffixes)
    r'كم\s+(سعره|سعرها|سعرهم|سعرهما|ثمنه|ثمنها|ثمنهم|ثمنهما)',
    r'(سعره|سعرها|سعرهم|سعرهما|ثمنه|ثمنها|ثمنهم|ثمنهما)',
    r'(متوفره|متوفرة|متوفرهم|متوفرها|متوفرهم)',
    # Short referential questions (common follow-ups)
    r'^(how\s+much|what.*price|what.*cost|كم\s+سعر|كم\s+ثمن)\s*\?*$',
    r'^(is\s+it|are\s+they|هل\s+هو|هل\s+هي|هل\s+هم)\s*\?*$',
    r'^(it|they|هو|هي|هم)\s*\?*$'
]


def route_general_intent(user_text: str, has_context: bool = False, last_data_source: Optional[str] = None) -> str:
    """
    Route user query to appropriate handler.
    
    Args:
        user_text: User's query text
        has_context: Whether user has previous context (for better follow-up detection)
        last_data_source: Last data source ("POS_LIVE", "RAG_DOCS", "LLM_GENERAL") if available
    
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
    text_stripped = text_original.strip()
    
    # Check for follow-up patterns first (most specific)
    for pattern in FOLLOWUP_PATTERNS:
        if re.search(pattern, text_lower, re.IGNORECASE) or re.search(pattern, text_original):
            return "FOLLOWUP"
    
    # Context-aware follow-up detection: if we have context and query is short with price/availability keywords
    # but no clear product name, it's likely a follow-up
    # Explicit check: if last_data_source is POS_LIVE and query is referential, route to FOLLOWUP
    if has_context and last_data_source == "POS_LIVE":
        # Check if query is referential (pronouns, "it", "its price", "سعره", etc.)
        is_referential = any(
            ref in text_lower or ref in text_original
            for ref in ["it", "its", "they", "their", "this", "that", "هو", "هي", "هم", "هذا", "هذه", "هؤلاء"]
        ) or any(
            re.search(pattern, text_original)
            for pattern in [
                r'(سعر|ثمن)[هه]',  # سعره/سعرها
                r'متوفر[هه]',  # متوفره/متوفرها
                r'كم\s+(سعر|ثمن)[هه]',  # كم سعره/سعرها
            ]
        )
        
        if is_referential:
            return "FOLLOWUP"
    
    if has_context:
        # Check if query is short (likely a follow-up question)
        word_count = len(text_stripped.split())
        is_short = word_count <= 5
        
        # Check if it contains price/availability keywords
        has_price_keyword = any(kw in text_lower or kw in text_original for kw in PRICE_KEYWORDS)
        has_availability_keyword = any(kw in text_lower or kw in text_original for kw in AVAILABILITY_KEYWORDS)
        
        # Check if it contains pronouns/references (common in follow-ups)
        has_pronoun = any(pronoun in text_lower or pronoun in text_original 
                         for pronoun in ["it", "they", "this", "that", "هو", "هي", "هم", "هذا", "هذه", "هؤلاء"])
        
        # If short query with price/availability keywords and pronoun/reference, likely follow-up
        if is_short and (has_price_keyword or has_availability_keyword) and has_pronoun:
            return "FOLLOWUP"
        
        # Also check for Arabic possessive suffixes (attached pronouns)
        if is_short and (has_price_keyword or has_availability_keyword):
            # Check for common Arabic follow-up patterns with attached pronouns
            arabic_followup_patterns = [
                r'كم\s+(سعر|ثمن)[هه]',  # كم سعره/سعرها
                r'(سعر|ثمن)[هه]',  # سعره/سعرها
                r'متوفر[هه]',  # متوفره/متوفرها
            ]
            for pattern in arabic_followup_patterns:
                if re.search(pattern, text_original):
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

