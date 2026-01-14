"""
LLM-powered query normalizer for POS_LIVE search rescue.
Proposes alternative search queries when initial search returns 0 results.
"""
import json
import logging
import asyncio
import re
from typing import List, Optional
from helpers.debug_http import safe_body_preview

logger = logging.getLogger(__name__)

# Maximum lengths
MAX_QUERY_LENGTH = 50
MAX_ALTERNATIVES = 3


def _build_normalizer_prompt(user_text: str, product_query: str, language: str) -> str:
    """
    Build the query normalizer prompt.
    
    Args:
        user_text: Original user message
        product_query: Extracted product query that returned 0 results
        language: Detected language ("ar" or "en")
    
    Returns:
        Formatted prompt string
    """
    if language == "ar":
        system_instruction = """أنت مساعد لتصحيح وتحسين استعلامات البحث عن المنتجات.

مهمتك: اقترح استعلامات بديلة أفضل للبحث في كتالوج المتجر.

قواعد صارمة:
1. أعد JSON فقط: {{"queries": ["...", "...", "..."]}}
2. لا تذكر أسعار أو توفر - أنت تقترح كلمات بحث فقط
3. استعلامات فقط (كلمات مفتاحية) - لا جمل كاملة
4. كل استعلام <= 50 حرف
5. حتى 3 استعلامات كحد أقصى
6. إذا لم تجد بديل أفضل، أعد [] (قائمة فارغة)

يمكنك:
- تصحيح الأخطاء الإملائية (milke -> milk)
- ترجمة كلمات المنتج (حليب -> milk) إذا كان الكتالوج بالإنجليزية
- اقتراح مرادفات أو مصطلحات بديلة

أمثلة:
- "milke" -> {{"queries": ["milk"]}}
- "حليب" -> {{"queries": ["milk", "fresh milk"]}}
- "منسف" -> {{"queries": []}} (ليس منتج متجر)

النص الأصلي: {user_text}
الاستعلام الحالي (لم يعط نتائج): {product_query}

أعد JSON فقط:"""
    else:
        system_instruction = """You are a query normalizer for product search.

Your task: Propose alternative search queries to improve results in the store catalog.

Strict rules:
1. Return JSON only: {{"queries": ["...", "...", "..."]}}
2. Do NOT mention prices or availability - you only suggest search keywords
3. Keywords only (no full sentences)
4. Each query <= 50 characters
5. Up to 3 queries maximum
6. If no better alternative, return [] (empty list)

You can:
- Correct spelling (milke -> milk)
- Translate product words (حليب -> milk) if catalog is mostly English
- Suggest synonyms or alternative terms

Examples:
- "milke" -> {{"queries": ["milk"]}}
- "حليب" -> {{"queries": ["milk", "fresh milk"]}}
- "منسف" -> {{"queries": []}} (not a store product)

Original text: {user_text}
Current query (returned 0 results): {product_query}

Return JSON only:"""
    
    return system_instruction.format(user_text=user_text[:200], product_query=product_query[:100])


def _extract_queries_from_json(text: str) -> List[str]:
    """
    Extract queries list from LLM JSON output.
    
    Args:
        text: LLM output text
    
    Returns:
        List of query strings (sanitized, deduplicated, capped at MAX_ALTERNATIVES)
    """
    if not text or not isinstance(text, str):
        return []
    
    # Clean text: remove markdown, leading/trailing whitespace
    cleaned = text.strip()
    
    # Remove markdown code blocks
    if cleaned.startswith("```"):
        # Try to extract JSON from markdown
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, re.DOTALL)
        if json_match:
            cleaned = json_match.group(1)
        else:
            # Remove ``` markers
            cleaned = re.sub(r'^```[a-z]*\s*', '', cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r'\s*```$', '', cleaned)
    
    # Try to find JSON object
    json_match = re.search(r'\{[^{}]*"queries"[^{}]*\[[^\]]*\][^{}]*\}', cleaned, re.DOTALL)
    if json_match:
        cleaned = json_match.group(0)
    
    # Try to parse JSON
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and "queries" in parsed:
            queries = parsed["queries"]
            if isinstance(queries, list):
                # Sanitize: strip, filter empty, cap length, deduplicate
                sanitized = []
                seen = set()
                for q in queries:
                    if isinstance(q, str):
                        q_clean = q.strip()[:MAX_QUERY_LENGTH]
                        if q_clean and q_clean.lower() not in seen:
                            sanitized.append(q_clean)
                            seen.add(q_clean.lower())
                            if len(sanitized) >= MAX_ALTERNATIVES:
                                break
                return sanitized
    except json.JSONDecodeError:
        pass
    
    # Fallback: try to extract queries array directly
    array_match = re.search(r'\[(.*?)\]', cleaned, re.DOTALL)
    if array_match:
        array_content = array_match.group(1)
        # Extract quoted strings
        query_matches = re.findall(r'"([^"]+)"', array_content)
        if query_matches:
            sanitized = []
            seen = set()
            for q in query_matches:
                q_clean = q.strip()[:MAX_QUERY_LENGTH]
                if q_clean and q_clean.lower() not in seen:
                    sanitized.append(q_clean)
                    seen.add(q_clean.lower())
                    if len(sanitized) >= MAX_ALTERNATIVES:
                        break
            return sanitized
    
    return []


async def propose_alternative_queries(
    user_text: str,
    product_query: str,
    lang: str,
    llm_client,
    trace_id: str = "unknown"
) -> List[str]:
    """
    Propose alternative search queries using LLM when initial search returns 0 results.
    
    Args:
        user_text: Original user message
        product_query: Extracted product query that returned 0 results
        lang: Detected language ("ar" or "en")
        llm_client: LLM client instance (must have generate_text method)
        trace_id: Trace ID for logging
    
    Returns:
        List of alternative query strings (up to MAX_ALTERNATIVES, each <= MAX_QUERY_LENGTH)
        Returns empty list on failure or if LLM suggests no alternatives
    """
    # Validate input
    if not product_query or not isinstance(product_query, str) or not product_query.strip():
        logger.warning(f"[TRACE {trace_id}] QUERY_NORMALIZER_SKIP reason='empty_product_query'")
        return []
    
    if not user_text or not isinstance(user_text, str):
        user_text = product_query  # Fallback to product_query if user_text is invalid
    
    # Build prompt
    prompt = _build_normalizer_prompt(user_text, product_query, lang)
    
    # Prepare system message
    system_prompt = """You are a query normalizer. Return ONLY valid JSON. No text before or after. No markdown. No explanations.

Schema: {{"queries": ["string1", "string2", "string3"]}}

Rules:
- Return JSON only
- Up to 3 queries, each <= 50 chars
- Keywords only (no sentences)
- Can correct spelling or translate
- If no better alternative, return {{"queries": []}}"""
    
    chat_history = [
        llm_client.construct_prompt(
            prompt=system_prompt,
            role=llm_client.enums.SYSTEM.value
        )
    ]
    
    logger.info(f"[TRACE {trace_id}] QUERY_NORMALIZER_START user_text_len={len(user_text)} product_query='{product_query}' lang={lang}")
    
    try:
        # Call LLM (wrap synchronous call in async)
        try:
            llm_output = await asyncio.to_thread(
                llm_client.generate_text,
                prompt=prompt,
                chat_history=chat_history,
                max_output_tokens=150,  # Small output for JSON array
                temperature=0.2  # Low temperature for deterministic normalization
            )
        except AttributeError:
            # Fallback for Python < 3.9
            loop = asyncio.get_event_loop()
            llm_output = await loop.run_in_executor(
                None,
                lambda: llm_client.generate_text(
                    prompt=prompt,
                    chat_history=chat_history,
                    max_output_tokens=150,
                    temperature=0.2
                )
            )
        
        if not llm_output:
            logger.warning(f"[TRACE {trace_id}] QUERY_NORMALIZER_EMPTY output=None returning=[]")
            return []
        
        logger.info(f"[TRACE {trace_id}] QUERY_NORMALIZER_LLM_OUTPUT output_len={len(llm_output)} preview='{llm_output[:120]}'")
        
        # Extract queries from JSON
        queries = _extract_queries_from_json(llm_output)
        
        if queries:
            logger.info(f"[TRACE {trace_id}] QUERY_NORMALIZER_SUCCESS queries={queries} count={len(queries)}")
        else:
            logger.info(f"[TRACE {trace_id}] QUERY_NORMALIZER_NO_ALTERNATIVES returning=[]")
        
        return queries
        
    except Exception as e:
        error_type = type(e).__name__
        error_msg = str(e)[:200]
        logger.error(f"[TRACE {trace_id}] QUERY_NORMALIZER_ERROR error_type={error_type} error='{error_msg}' returning=[]")
        return []

