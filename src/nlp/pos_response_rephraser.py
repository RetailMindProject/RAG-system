"""
POS Response Rephraser - Makes POS responses customer-friendly and intent-matched.
Uses LLM-based rephrasing with deterministic fallback.
"""
import logging
import asyncio
from typing import List, Dict, Any, Optional
from nlp.product_query_parser import PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP
from helpers.config import get_settings

logger = logging.getLogger(__name__)


def _deterministic_rephrase(
    language: str,
    intent: str,
    products: List[Dict[str, Any]],
    total: int = 0
) -> str:
    """
    Deterministic rephrasing (fallback when LLM unavailable).
    Customer-friendly formatting matching user intent.
    
    Args:
        language: "ar" or "en"
        intent: PRICE_INQUIRY | AVAILABILITY_INQUIRY | PRODUCT_LOOKUP
        products: List of product dicts with {id, name, price, available}
        total: Total number of results
    
    Returns:
        Customer-friendly answer string
    """
    if not products:
        if language == "ar":
            return "عذراً، لم أجد منتجاً مطابقاً. يرجى المحاولة باسم المنتج أو العلامة التجارية أو الحجم."
        return "I couldn't find a matching product. Please try with the product name, brand, or size."
    
    # Get currency symbol if configured
    settings = get_settings()
    currency = getattr(settings, 'STORE_CURRENCY', None) or ""
    if currency:
        currency = f" {currency}"
    
    if len(products) == 1:
        product = products[0]
        name = product.get("name", "")
        price = product.get("price", 0.0)
        available = product.get("available", False)
        
        if language == "ar":
            if intent == PRICE_INQUIRY:
                return f"سعر {name} هو {price:.2f}{currency}."
            elif intent == AVAILABILITY_INQUIRY:
                status = "متوفر" if available else "غير متوفر"
                return f"{name} {status}."
            else:  # PRODUCT_LOOKUP
                status = "متوفر" if available else "غير متوفر"
                return f"{name}: {price:.2f}{currency} ({status})"
        else:
            # English
            if intent == PRICE_INQUIRY:
                return f"The price of {name} is {price:.2f}{currency}."
            elif intent == AVAILABILITY_INQUIRY:
                status = "Available" if available else "Unavailable"
                return f"{name} is {status}."
            else:  # PRODUCT_LOOKUP
                status = "Available" if available else "Unavailable"
                return f"{name}: {price:.2f}{currency} ({status})"
    else:
        # Multiple products
        if language == "ar":
            if intent == PRICE_INQUIRY:
                lines = [f"وجدت {total} منتج. يرجى اختيار واحد:"]
                for i, p in enumerate(products[:5], 1):
                    lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f}{currency}")
                return "\n".join(lines)
            elif intent == AVAILABILITY_INQUIRY:
                lines = [f"وجدت {total} منتج. يرجى اختيار واحد:"]
                for i, p in enumerate(products[:5], 1):
                    status = "متوفر" if p.get("available") else "غير متوفر"
                    lines.append(f"{i}. {p.get('name', '')} - {status}")
                return "\n".join(lines)
            else:  # PRODUCT_LOOKUP
                lines = [f"وجدت {total} منتج. يرجى اختيار واحد:"]
                for i, p in enumerate(products[:5], 1):
                    status = "متوفر" if p.get("available") else "غير متوفر"
                    lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f}{currency} ({status})")
                return "\n".join(lines)
        else:
            # English
            if intent == PRICE_INQUIRY:
                lines = [f"I found {total} products. Please choose one:"]
                for i, p in enumerate(products[:5], 1):
                    lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f}{currency}")
                return "\n".join(lines)
            elif intent == AVAILABILITY_INQUIRY:
                lines = [f"I found {total} products. Please choose one:"]
                for i, p in enumerate(products[:5], 1):
                    status = "Available" if p.get("available") else "Unavailable"
                    lines.append(f"{i}. {p.get('name', '')} - {status}")
                return "\n".join(lines)
            else:  # PRODUCT_LOOKUP
                lines = [f"I found {total} products. Please choose one:"]
                for i, p in enumerate(products[:5], 1):
                    status = "Available" if p.get("available") else "Unavailable"
                    lines.append(f"{i}. {p.get('name', '')} - {p.get('price', 0):.2f}{currency} ({status})")
                return "\n".join(lines)


async def rephrase_pos_answer(
    user_text: str,
    parsed_intent: str,
    products: List[Dict[str, Any]],
    language: str,
    total: int = 0,
    llm_client=None,
    trace_id: str = "unknown"
) -> str:
    """
    Rephrase POS answer to be customer-friendly and match user intent.
    Uses LLM if available, falls back to deterministic formatting.
    
    Args:
        user_text: Original user query
        parsed_intent: PRICE_INQUIRY | AVAILABILITY_INQUIRY | PRODUCT_LOOKUP
        products: List of product dicts from POS
        language: "ar" or "en"
        total: Total number of results
        llm_client: LLM client (optional, for LLM-based rephrasing)
        trace_id: Trace ID for logging
    
    Returns:
        Customer-friendly answer string
    """
    # If no LLM client or products empty, use deterministic
    if not llm_client or not products:
        return _deterministic_rephrase(language, parsed_intent, products, total)
    
    # Try LLM-based rephrasing
    try:
        # Build rephrasing prompt
        if language == "ar":
            system_prompt = """أنت مساعد متجر مهذب. مهمتك هي إعادة صياغة معلومات المنتج بشكل ودود ومطابق لسؤال العميل.

القواعد:
1. أجب فقط على ما سأل عنه العميل (السعر فقط، التوفر فقط، أو كليهما)
2. استخدم لغة مهذبة وودودة
3. لا تخترع معلومات - استخدم فقط البيانات المتوفرة
4. إذا كان هناك عدة منتجات، اعرض قائمة مختصرة (3-5) واطلب من العميل الاختيار"""
            
            user_prompt = f"""سؤال العميل: {user_text}
نوع السؤال: {parsed_intent}
المنتجات:
{chr(10).join([f"- {p.get('name', '')}: {p.get('price', 0):.2f}, {'متوفر' if p.get('available') else 'غير متوفر'}" for p in products[:5]])}

أعد صياغة الإجابة بشكل ودود ومطابق لسؤال العميل."""
        else:
            system_prompt = """You are a polite store assistant. Your task is to rephrase product information in a friendly way that matches the customer's question.

Rules:
1. Answer only what the customer asked (price only, availability only, or both)
2. Use polite and friendly language
3. Don't invent information - use only the provided data
4. If multiple products, show a short list (3-5) and ask customer to choose"""
            
            user_prompt = f"""Customer question: {user_text}
Question type: {parsed_intent}
Products:
{chr(10).join([f"- {p.get('name', '')}: {p.get('price', 0):.2f}, {'available' if p.get('available') else 'unavailable'}" for p in products[:5]])}

Rephrase the answer in a friendly way that matches the customer's question."""
        
        # Call LLM
        try:
            llm_output = await asyncio.to_thread(
                llm_client.generate_text,
                prompt=user_prompt,
                chat_history=[
                    llm_client.construct_prompt(
                        prompt=system_prompt,
                        role=llm_client.enums.SYSTEM.value
                    )
                ],
                max_output_tokens=200,
                temperature=0.3
            )
        except AttributeError:
            # Fallback for Python < 3.9
            loop = asyncio.get_event_loop()
            llm_output = await loop.run_in_executor(
                None,
                lambda: llm_client.generate_text(
                    prompt=user_prompt,
                    chat_history=[
                        llm_client.construct_prompt(
                            prompt=system_prompt,
                            role=llm_client.enums.SYSTEM.value
                        )
                    ],
                    max_output_tokens=200,
                    temperature=0.3
                )
            )
        
        if llm_output and llm_output.strip():
            logger.info(f"[TRACE {trace_id}] POS_REPHRASE_LLM_SUCCESS output_len={len(llm_output)}")
            return llm_output.strip()
        else:
            logger.warning(f"[TRACE {trace_id}] POS_REPHRASE_LLM_EMPTY falling_back_to_deterministic")
            return _deterministic_rephrase(language, parsed_intent, products, total)
            
    except Exception as e:
        logger.warning(f"[TRACE {trace_id}] POS_REPHRASE_LLM_ERROR error={type(e).__name__} falling_back_to_deterministic")
        return _deterministic_rephrase(language, parsed_intent, products, total)
