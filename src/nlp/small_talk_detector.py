"""
Small-talk detector for GENERAL_QA routing.
Detects greetings, thanks, and polite small talk that should be allowed.
"""
import re
from typing import Tuple

# Small-talk keywords (English and Arabic)
SMALL_TALK_KEYWORDS = [
    # Greetings (English)
    "hello", "hi", "hey", "good morning", "good afternoon", "good evening",
    "morning", "afternoon", "evening", "greetings",
    # Thanks (English)
    "thanks", "thank you", "thank", "appreciate", "grateful",
    # Polite responses (English)
    "how are you", "how's it going", "how do you do", "nice to meet you",
    "pleasure", "goodbye", "bye", "see you", "take care",
    # Greetings (Arabic)
    "مرحبا", "أهلا", "أهلا وسهلا", "السلام عليكم", "وعليكم السلام",
    "صباح الخير", "مساء الخير", "صباح النور", "مساء النور",
    # Thanks (Arabic)
    "شكرا", "شكرا لك", "شكرا جزيلا", "مشكور", "مشكورة", "يعطيك العافية",
    # Polite responses (Arabic)
    "كيف حالك", "كيفك", "أهلا بك", "أهلا وسهلا", "مع السلامة", "في أمان الله",
    "بالتوفيق", "الله يعطيك العافية"
]

# Store-scope keywords (questions that are clearly store-related)
STORE_SCOPE_KEYWORDS = [
    # English
    "store", "shop", "product", "price", "cost", "available", "stock",
    "location", "address", "hours", "open", "close", "return", "refund",
    "delivery", "pickup", "warranty", "guarantee", "policy", "policies",
    "department", "section", "catalog", "inventory", "item", "items",
    # Arabic
    "متجر", "محل", "منتج", "منتجات", "سعر", "أسعار", "متوفر", "موجود",
    "موقع", "عنوان", "ساعات", "فتح", "إغلاق", "إرجاع", "استرجاع",
    "توصيل", "استلام", "ضمان", "كفالة", "سياسة", "سياسات", "قسم", "أقسام",
    "كatalog", "مخزون", "صنف", "أصناف"
]


def is_small_talk(text: str) -> bool:
    """
    Detect if text is small talk (greetings, thanks, polite phrases).
    
    Args:
        text: User's input text
    
    Returns:
        True if text is small talk, False otherwise
    """
    if not text or not isinstance(text, str):
        return False
    
    text_lower = text.lower().strip()
    text_original = text.strip()
    
    # Check for exact matches or contained keywords
    for keyword in SMALL_TALK_KEYWORDS:
        keyword_lower = keyword.lower()
        # Check if keyword appears as whole word or phrase
        if keyword_lower in text_lower or keyword in text_original:
            # Additional check: if it's a standalone greeting/thanks
            if len(text_lower.split()) <= 5:  # Short phrases likely to be small talk
                return True
    
    # Check for common greeting patterns
    greeting_patterns = [
        r'^(hi|hello|hey|مرحبا|أهلا)\s*!?$',
        r'^(good\s+(morning|afternoon|evening)|صباح\s+(الخير|النور)|مساء\s+(الخير|النور))',
        r'^(thanks?|thank\s+you|شكرا|مشكور)',
    ]
    
    for pattern in greeting_patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return True
    
    return False


def is_store_scope(text: str) -> bool:
    """
    Detect if text is store-related (products, prices, policies, etc.).
    
    Args:
        text: User's input text
    
    Returns:
        True if text is store-related, False otherwise
    """
    if not text or not isinstance(text, str):
        return False
    
    text_lower = text.lower()
    text_original = text
    
    # Check for store-scope keywords
    for keyword in STORE_SCOPE_KEYWORDS:
        if keyword.lower() in text_lower or keyword in text_original:
            return True
    
    # Check for product-related patterns
    product_patterns = [
        r'\b(product|item|goods|merchandise|منتج|صنف)\b',
        r'\b(price|cost|pricing|سعر|ثمن)\b',
        r'\b(available|in stock|متوفر|موجود)\b',
        r'\b(store|shop|retailer|متجر|محل)\b',
    ]
    
    for pattern in product_patterns:
        if re.search(pattern, text_lower, re.IGNORECASE):
            return True
    
    return False


def classify_general_qa(text: str) -> Tuple[str, bool]:
    """
    Classify GENERAL_QA text into small-talk (allowed) or out-of-scope (refuse).
    
    Args:
        text: User's input text
    
    Returns:
        (classification: str, is_allowed: bool)
        - classification: "small_talk" | "out_of_scope" | "store_related"
        - is_allowed: True if should be answered, False if should be refused
    """
    if is_store_scope(text):
        return "store_related", True
    
    if is_small_talk(text):
        return "small_talk", True
    
    return "out_of_scope", False
