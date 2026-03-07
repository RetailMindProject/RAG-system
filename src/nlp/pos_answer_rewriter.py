"""
POS answer rewriter that matches responses to user's question intent.
Only shows price if user asked about price, only shows availability if user asked about availability.
"""
from typing import List, Dict, Any, Optional
from nlp.product_query_parser import PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP


def rewrite_pos_answer(
    language: str,
    intent: str,
    products: List[Dict[str, Any]],
    total: int = 0
) -> str:
    """
    Rewrite POS answer to match user's question intent.
    
    Args:
        language: "ar" or "en"
        intent: PRICE_INQUIRY | AVAILABILITY_INQUIRY | PRODUCT_LOOKUP
        products: List of product dicts with {id, name, price, available}
        total: Total number of results (for multiple matches)
    
    Returns:
        Formatted answer string matching the intent
    """
    if not products:
        return _format_not_found(language)
    
    if len(products) == 1:
        return _format_single_product(language, intent, products[0])
    else:
        return _format_multiple_products(language, intent, products, total)


def _format_not_found(language: str) -> str:
    """Format not found response."""
    if language == "ar":
        return "عذراً، لم أجد منتجاً مطابقاً. يرجى المحاولة باسم المنتج أو العلامة التجارية أو الحجم."
    return "I couldn't find a matching product. Please try with the product name, brand, or size."


def _format_single_product(language: str, intent: str, product: Dict[str, Any]) -> str:
    """
    Format single product response based on intent.
    
    Args:
        language: "ar" or "en"
        intent: PRICE_INQUIRY | AVAILABILITY_INQUIRY | PRODUCT_LOOKUP
        product: Product dict with {id, name, price, available}
    
    Returns:
        Formatted answer string
    """
    name = product.get("name", "")
    price = product.get("price", 0.0)
    available = product.get("available", False)
    
    if language == "ar":
        if intent == PRICE_INQUIRY:
            # Price only
            return f"{name}: {price:.2f}"
        elif intent == AVAILABILITY_INQUIRY:
            # Availability only
            status = "متوفر" if available else "غير متوفر"
            return f"{name}: {status}"
        elif intent == PRODUCT_LOOKUP:
            # Both (product lookup implies user wants to know about the product)
            status = "متوفر" if available else "غير متوفر"
            return f"{name}: {price:.2f} ({status})"
        else:
            # Default: show both
            status = "متوفر" if available else "غير متوفر"
            return f"{name}: {price:.2f} ({status})"
    else:
        # English
        if intent == PRICE_INQUIRY:
            # Price only
            return f"{name}: {price:.2f}"
        elif intent == AVAILABILITY_INQUIRY:
            # Availability only
            status = "Available" if available else "Unavailable"
            return f"{name}: {status}"
        elif intent == PRODUCT_LOOKUP:
            # Both (product lookup implies user wants to know about the product)
            status = "Available" if available else "Unavailable"
            return f"{name}: {price:.2f} ({status})"
        else:
            # Default: show both
            status = "Available" if available else "Unavailable"
            return f"{name}: {price:.2f} ({status})"


def _format_multiple_products(
    language: str,
    intent: str,
    products: List[Dict[str, Any]],
    total: int
) -> str:
    """
    Format multiple products response based on intent.
    
    Args:
        language: "ar" or "en"
        intent: PRICE_INQUIRY | AVAILABILITY_INQUIRY | PRODUCT_LOOKUP
        products: List of product dicts (max 5)
        total: Total number of results
    
    Returns:
        Formatted answer string
    """
    if language == "ar":
        if intent == PRICE_INQUIRY:
            # Price only
            lines = ["وجدت عدة منتجات. يرجى اختيار واحد:"]
            for i, p in enumerate(products[:5], 1):
                lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f}")
            if total > 5:
                lines.append(f"(إجمالي {total} منتج)")
            return "\n".join(lines)
        elif intent == AVAILABILITY_INQUIRY:
            # Availability only
            lines = ["وجدت عدة منتجات. يرجى اختيار واحد:"]
            for i, p in enumerate(products[:5], 1):
                status = "متوفر" if p.get("available") else "غير متوفر"
                lines.append(f"{i}. {p.get('name', '')} - {status}")
            if total > 5:
                lines.append(f"(إجمالي {total} منتج)")
            return "\n".join(lines)
        else:
            # Both (PRODUCT_LOOKUP or default)
            lines = ["وجدت عدة منتجات. يرجى اختيار واحد:"]
            for i, p in enumerate(products[:5], 1):
                status = "متوفر" if p.get("available") else "غير متوفر"
                lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f} ({status})")
            if total > 5:
                lines.append(f"(إجمالي {total} منتج)")
            return "\n".join(lines)
    else:
        # English
        if intent == PRICE_INQUIRY:
            # Price only
            lines = ["I found multiple products. Please choose one:"]
            for i, p in enumerate(products[:5], 1):
                lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f}")
            if total > 5:
                lines.append(f"(Total: {total} products)")
            return "\n".join(lines)
        elif intent == AVAILABILITY_INQUIRY:
            # Availability only
            lines = ["I found multiple products. Please choose one:"]
            for i, p in enumerate(products[:5], 1):
                status = "Available" if p.get("available") else "Unavailable"
                lines.append(f"{i}. {p.get('name', '')} - {status}")
            if total > 5:
                lines.append(f"(Total: {total} products)")
            return "\n".join(lines)
        else:
            # Both (PRODUCT_LOOKUP or default)
            lines = ["I found multiple products. Please choose one:"]
            for i, p in enumerate(products[:5], 1):
                status = "Available" if p.get("available") else "Unavailable"
                lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f} ({status})")
            if total > 5:
                lines.append(f"(Total: {total} products)")
            return "\n".join(lines)
