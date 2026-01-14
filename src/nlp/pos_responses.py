"""
Bilingual response templates for POS live queries.
Provides templates for different scenarios (not found, multiple matches, single match).
"""
from typing import List, Dict, Any


def format_not_found_response(language: str, query: str) -> str:
    """
    Format response when no products found.
    
    Args:
        language: "ar" or "en"
        query: Original user query
    
    Returns:
        Formatted response string
    """
    if language == "ar":
        return f"عذراً، لم أجد منتجاً يطابق '{query}'. يرجى المحاولة باسم المنتج أو العلامة التجارية أو الحجم."
    
    return f"I couldn't find a product matching '{query}'. Please try with the product name, brand, or size."


def format_multiple_matches_response(language: str, products: List[Dict[str, Any]]) -> str:
    """
    Format response when multiple products found.
    
    Args:
        language: "ar" or "en"
        products: List of product dicts (max 5)
    
    Returns:
        Formatted response string
    """
    if language == "ar":
        lines = ["وجدت عدة منتجات. يرجى اختيار واحد:"]
        for i, p in enumerate(products[:5], 1):
            status = "متوفر" if p.get("available") else "غير متوفر"
            price_str = f"{p.get('price', 0):.2f}"
            lines.append(f"{i}. {p.get('name', '')} - {price_str} ({status})")
        return "\n".join(lines)
    
    # English
    lines = ["I found multiple products. Please choose one:"]
    for i, p in enumerate(products[:5], 1):
        status = "Available" if p.get("available") else "Unavailable"
        price_str = f"{p.get('price', 0):.2f}"
        lines.append(f"{i}. {p.get('name', '')} - {price_str} ({status})")
    return "\n".join(lines)


def format_single_match_response(language: str, product: Dict[str, Any]) -> str:
    """
    Format response for single product match.
    
    Args:
        language: "ar" or "en"
        product: Product dict with id, name, price, available
    
    Returns:
        Formatted response string
    """
    name = product.get("name", "")
    price = product.get("price", 0.0)
    available = product.get("available", False)
    
    if language == "ar":
        status = "متوفر" if available else "غير متوفر"
        return f"{name}: {price:.2f} ({status})"
    
    # English
    status = "Available" if available else "Unavailable"
    return f"{name}: {price:.2f} ({status})"


def get_confidence_note(language: str, total: int) -> str:
    """
    Get confidence note for ambiguous queries.
    
    Args:
        language: "ar" or "en"
        total: Total number of results
    
    Returns:
        Confidence note string
    """
    if language == "ar":
        if total == 0:
            return "لم يتم العثور على منتجات مطابقة."
        return f"تم العثور على {total} منتج. يرجى تحديد المنتج المطلوب."
    
    # English
    if total == 0:
        return "No matching products found."
    return f"Found {total} products. Please specify the product you're looking for."

