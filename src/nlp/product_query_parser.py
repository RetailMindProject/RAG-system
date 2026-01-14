"""
Strict LLM-based parser for product queries with anti-hallucination guardrails.
Extracts intent and product query from user messages. NEVER answers the user.
"""
import json
import logging
import asyncio
import re
from typing import Dict, Any, Optional
from enum import Enum
from helpers.debug_http import safe_url, safe_body_preview


logger = logging.getLogger(__name__)

# Maximum lengths
MAX_USER_TEXT_LENGTH = 400
MAX_PRODUCT_QUERY_LENGTH = 80

# Intent constants
PRICE_INQUIRY = "PRICE_INQUIRY"
AVAILABILITY_INQUIRY = "AVAILABILITY_INQUIRY"
PRODUCT_LOOKUP = "PRODUCT_LOOKUP"
UNKNOWN = "UNKNOWN"

ALLOWED_INTENTS = {PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP, UNKNOWN}


def _build_parser_prompt(user_text: str, language: str) -> str:
    """
    Build the strict parser prompt with anti-hallucination guardrails.
    
    Args:
        user_text: User's input message
        language: Detected language ("ar" or "en")
    
    Returns:
        Formatted prompt string
    """
    if language == "ar":
        system_instruction = """أنت محلل نصي صارم. مهمتك الوحيدة هي إرجاع JSON فقط.

قواعد صارمة:
1. أعد JSON فقط - لا نص، لا شرح، لا markdown
2. لا تجب على المستخدم - أنت محلل فقط
3. لا تذكر أسعار أو توفر - هذه تأتي من APIs فقط

المخطط المطلوب (بالضبط):
{{"intent":"PRICE_INQUIRY|AVAILABILITY_INQUIRY|PRODUCT_LOOKUP|UNKNOWN","product_query":"string","attributes":{{}}}}

Intent:
- PRICE_INQUIRY: سؤال عن السعر
- AVAILABILITY_INQUIRY: سؤال عن التوفر
- PRODUCT_LOOKUP: بحث عن منتج
- UNKNOWN: غير متأكد

أمثلة (الإخراج فقط):
"كم سعر milk" -> {{"intent":"PRICE_INQUIRY","product_query":"milk","attributes":{{}}}}
"هل عندكم حليب" -> {{"intent":"AVAILABILITY_INQUIRY","product_query":"حليب","attributes":{{}}}}
"coffee" -> {{"intent":"PRODUCT_LOOKUP","product_query":"coffee","attributes":{{}}}}
"كم سعر" -> {{"intent":"UNKNOWN","product_query":"","attributes":{{}}}}

النص: {user_text}

أعد JSON فقط (بدون ```json أو ```):"""
    else:
        system_instruction = """You are a strict parser. Your ONLY task is to return JSON.

STRICT RULES:
1. Return JSON ONLY - no text, no explanation, no markdown
2. NEVER answer the user - you are a parser only
3. NEVER mention prices or availability - this comes from APIs only

Required schema (exactly):
{{"intent":"PRICE_INQUIRY|AVAILABILITY_INQUIRY|PRODUCT_LOOKUP|UNKNOWN","product_query":"string","attributes":{{}}}}

Intent:
- PRICE_INQUIRY: asking about price
- AVAILABILITY_INQUIRY: asking about availability
- PRODUCT_LOOKUP: searching for product
- UNKNOWN: cannot determine

Examples (output only):
"price of milk" -> {{"intent":"PRICE_INQUIRY","product_query":"milk","attributes":{{}}}}
"do you have coffee" -> {{"intent":"AVAILABILITY_INQUIRY","product_query":"coffee","attributes":{{}}}}
"coca cola" -> {{"intent":"PRODUCT_LOOKUP","product_query":"coca cola","attributes":{{}}}}
"how much" -> {{"intent":"UNKNOWN","product_query":"","attributes":{{}}}}

Text: {user_text}

Return JSON only (no ```json or ```):"""
    
    return system_instruction.format(user_text=user_text)


def _extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
    """
    Extract JSON object from text, handling markdown, extra text, and incomplete JSON.
    
    Args:
        text: Text that may contain JSON
    
    Returns:
        Parsed JSON dict or None if extraction fails
    """
    if not text:
        return None
    
    # Remove markdown code blocks
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    
    cleaned = cleaned.strip()
    
    # Remove any leading text before JSON (e.g., "Okay, I understand...")
    # Find the first occurrence of {
    first_brace = cleaned.find('{')
    if first_brace > 0:
        cleaned = cleaned[first_brace:]
    
    # Try direct JSON parse
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    
    # Try to fix incomplete JSON (common issue: truncated at max_tokens)
    # Look for partial JSON structure and try to complete it
    if cleaned.startswith('{'):
        # Try to extract what we can - handle both complete and partial values
        # Look for intent field (may be truncated like "AVAIL" instead of "AVAILABILITY_INQUIRY")
        intent_match = re.search(r'"intent"\s*:\s*"([^"]*)', cleaned)
        product_query_match = re.search(r'"product_query"\s*:\s*"([^"]*)', cleaned)
        
        if intent_match or product_query_match:
            # Extract values (may be incomplete)
            intent_raw = intent_match.group(1) if intent_match else ""
            product_query_raw = product_query_match.group(1) if product_query_match else ""
            
            # Try to match partial intent values
            intent = UNKNOWN
            if intent_raw:
                # Check if it matches any allowed intent (even partially)
                for allowed_intent in ALLOWED_INTENTS:
                    if allowed_intent.startswith(intent_raw.upper()) or intent_raw.upper().startswith(allowed_intent[:4]):
                        intent = allowed_intent
                        break
                
                # If no match, check common partial patterns
                if intent == UNKNOWN:
                    intent_upper = intent_raw.upper()
                    if intent_upper.startswith("PRICE") or "PRICE" in intent_upper:
                        intent = PRICE_INQUIRY
                    elif intent_upper.startswith("AVAIL") or "AVAIL" in intent_upper:
                        intent = AVAILABILITY_INQUIRY
                    elif intent_upper.startswith("PRODUCT") or "PRODUCT" in intent_upper:
                        intent = PRODUCT_LOOKUP
                    elif intent_upper.startswith("UNKNOWN") or "UNKNOWN" in intent_upper:
                        intent = UNKNOWN
            
            return {
                "intent": intent,
                "product_query": product_query_raw,
                "attributes": {}
            }
    
    # Try to find JSON object in text using regex (more robust pattern)
    # Match from first { to last } with balanced braces
    json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
    matches = re.findall(json_pattern, cleaned, re.DOTALL)
    
    for match in matches:
        try:
            parsed = json.loads(match)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    
    # Last resort: try to extract fields individually and construct JSON
    intent_match = re.search(r'"intent"\s*:\s*"([^"]+)"', cleaned)
    product_query_match = re.search(r'"product_query"\s*:\s*"([^"]*)"', cleaned)
    
    if intent_match or product_query_match:
        intent = intent_match.group(1) if intent_match else UNKNOWN
        product_query = product_query_match.group(1) if product_query_match else ""
        
        if intent not in ALLOWED_INTENTS:
            intent = UNKNOWN
        
        return {
            "intent": intent,
            "product_query": product_query,
            "attributes": {}
        }
    
    return None


def _validate_parsed_result(parsed: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and sanitize parsed result with strict guardrails.
    
    Args:
        parsed: Parsed dict from LLM
    
    Returns:
        Validated dict with exact schema
    """
    result = {
        "intent": UNKNOWN,
        "product_query": "",
        "attributes": {}
    }
    
    # Validate intent
    intent = parsed.get("intent", "")
    if isinstance(intent, str) and intent in ALLOWED_INTENTS:
        result["intent"] = intent
    else:
        logger.warning(f"Invalid intent '{intent}', defaulting to UNKNOWN")
        result["intent"] = UNKNOWN
    
    # Validate and sanitize product_query
    product_query = parsed.get("product_query", "")
    if isinstance(product_query, str):
        # Sanitize: strip whitespace and enforce max length
        product_query = product_query.strip()[:MAX_PRODUCT_QUERY_LENGTH]
        result["product_query"] = product_query
    else:
        logger.warning(f"Invalid product_query type {type(product_query)}, defaulting to empty string")
        result["product_query"] = ""
    
    # Validate attributes (must be dict)
    attributes = parsed.get("attributes", {})
    if isinstance(attributes, dict):
        result["attributes"] = attributes
    else:
        logger.warning(f"Invalid attributes type {type(attributes)}, defaulting to empty dict")
        result["attributes"] = {}
    
    return result


async def parse_user_message(
    user_text: str,
    lang: str,
    llm_client,
    trace_id: str = "unknown"
) -> Dict[str, Any]:
    """
    Parse user message to extract intent and product query with strict guardrails.
    
    Args:
        user_text: User's input message
        lang: Detected language ("ar" or "en")
        llm_client: LLM client instance (must have generate_text method)
    
    Returns:
        Dict with exact keys:
        {
            "intent": "PRICE_INQUIRY|AVAILABILITY_INQUIRY|PRODUCT_LOOKUP|UNKNOWN",
            "product_query": "",
            "attributes": {}
        }
    """
    # Initialize default result
    default_result = {
        "intent": UNKNOWN,
        "product_query": "",
        "attributes": {}
    }
    
    # Validate input
    if not user_text or not isinstance(user_text, str):
        logger.warning("Invalid user_text provided")
        return default_result
    
    # Sanitize input: truncate if too long
    if len(user_text) > MAX_USER_TEXT_LENGTH:
        user_text = user_text[:MAX_USER_TEXT_LENGTH]
        logger.info(f"Truncated user_text to {MAX_USER_TEXT_LENGTH} characters")
    
    # Build prompt
    prompt = _build_parser_prompt(user_text, lang)
    
    # Prepare chat history with strict system message
    system_prompt = """You are a JSON parser. Return ONLY valid JSON. No text before or after. No markdown. No explanations.

Schema: {"intent":"PRICE_INQUIRY|AVAILABILITY_INQUIRY|PRODUCT_LOOKUP|UNKNOWN","product_query":"string","attributes":{}}

Rules:
- Return JSON only
- Never answer the user
- Never mention prices or availability
- If unsure: {"intent":"UNKNOWN","product_query":"","attributes":{}}"""
    chat_history = [
        llm_client.construct_prompt(
            prompt=system_prompt,
            role=llm_client.enums.SYSTEM.value
        )
    ]
    
    # Log LLM configuration
    provider_name = type(llm_client).__name__
    model_id = getattr(llm_client, 'generation_model_id', 'not_set')
    api_url = getattr(llm_client, 'api_url', None)
    timeout = getattr(llm_client, 'api_timeout', getattr(llm_client, 'timeout', 'unknown'))
    
    logger.info(f"[TRACE {trace_id}] LLM_PARSER_START provider={provider_name} model={model_id} api_url={safe_url(str(api_url)) if api_url else 'default'} timeout={timeout} input_len={len(user_text)} preview='{user_text[:60]}'")
    
    # Retry logic for transient LLM errors (e.g., 503 overloaded)
    max_retries = 2
    retry_delay = 0.5  # seconds
    
    for attempt in range(max_retries + 1):
        try:
            # Call LLM (wrap synchronous call in async)
            if attempt > 0:
                logger.info(f"[TRACE {trace_id}] LLM_PARSER_RETRY attempt={attempt + 1}/{max_retries + 1} delay={retry_delay * attempt}s")
                await asyncio.sleep(retry_delay * attempt)  # Exponential backoff
            else:
                logger.info(f"[TRACE {trace_id}] LLM_PARSER_CALL attempt=1")
            
            # Run synchronous generate_text in thread pool to make it async
            try:
                # Python 3.9+ approach
                llm_output = await asyncio.to_thread(
                    llm_client.generate_text,
                    prompt=prompt,
                    chat_history=chat_history,
                    max_output_tokens=200,  # Increased to prevent truncation
                    temperature=0.1  # Low temperature for deterministic parsing
                )
            except AttributeError:
                # Fallback for Python < 3.9
                loop = asyncio.get_event_loop()
                llm_output = await loop.run_in_executor(
                    None,
                    lambda: llm_client.generate_text(
                        prompt=prompt,
                        chat_history=chat_history,
                        max_output_tokens=200,
                        temperature=0.1
                    )
                )
            
            # If we got output, break out of retry loop
            if llm_output:
                logger.info(f"[TRACE {trace_id}] LLM_PARSER_SUCCESS output_len={len(llm_output)} preview='{llm_output[:120]}'")
                break
            
            # If no output and not last attempt, retry
            if attempt < max_retries:
                logger.warning(f"[TRACE {trace_id}] LLM_PARSER_EMPTY output=None will_retry=true attempt={attempt + 1}/{max_retries + 1}")
                continue
            else:
                logger.warning(f"[TRACE {trace_id}] LLM_PARSER_EMPTY output=None after_all_retries returning=UNKNOWN")
                return default_result
                
        except Exception as e:
            error_msg = str(e)
            error_type = type(e).__name__
            
            # Extract detailed error info based on provider
            status_code = None
            error_code = None
            retry_delay = None
            body_preview = ""
            
            # Try to extract error details from exception
            if hasattr(e, 'status_code'):
                status_code = e.status_code
            elif hasattr(e, 'response'):
                if hasattr(e.response, 'status_code'):
                    status_code = e.response.status_code
                if hasattr(e.response, 'text'):
                    body_preview = safe_body_preview(e.response.text, limit=500)
            
            # Check for Gemini-specific error details
            if provider_name == "GeminiProvider":
                if hasattr(e, 'error') and isinstance(e.error, dict):
                    error_code = e.error.get('code', '')
                    if 'retryDelay' in e.error:
                        retry_delay = e.error['retryDelay']
                elif isinstance(e, dict):
                    error_code = e.get('code', '')
                    if 'retryDelay' in e:
                        retry_delay = e['retryDelay']
            
            # Check for quota exhaustion (429) - don't retry immediately, quota is exhausted
            is_quota_exhausted = status_code == 429 or ("429" in error_msg and ("quota" in error_msg.lower() or "RESOURCE_EXHAUSTED" in error_msg))
            if is_quota_exhausted:
                logger.error(f"[TRACE {trace_id}] LLM_FAIL provider={provider_name} status=429 code={error_code or 'RESOURCE_EXHAUSTED'} model={model_id} retry_delay={retry_delay} body_preview='{body_preview[:200]}'")
                logger.error(f"[TRACE {trace_id}] LLM_QUOTA_EXHAUSTED returning=UNKNOWN")
                return default_result
            
            # Check if it's a transient error (503, etc.) that we should retry
            is_transient = status_code in [503, 502, 504] or any(code in error_msg for code in ["503", "overloaded", "UNAVAILABLE", "SERVICE_UNAVAILABLE"])
            
            if is_transient and attempt < max_retries:
                logger.warning(f"[TRACE {trace_id}] LLM_FAIL_TRANSIENT provider={provider_name} status={status_code} code={error_code} attempt={attempt + 1}/{max_retries + 1} will_retry=true error='{error_msg[:200]}'")
                continue
            else:
                # Log detailed failure
                logger.error(f"[TRACE {trace_id}] LLM_FAIL provider={provider_name} status={status_code} code={error_code} model={model_id} attempt={attempt + 1} error_type={error_type} error='{error_msg[:300]}' body_preview='{body_preview[:200]}'")
                return default_result
    
    # If we get here, we have llm_output (from successful call)
    if not llm_output:
        logger.warning(f"[TRACE {trace_id}] LLM_PARSER_NO_OUTPUT returning=UNKNOWN")
        return default_result
    
    # Extract JSON from LLM output
    logger.info(f"[TRACE {trace_id}] LLM_PARSER_EXTRACT_JSON output_len={len(llm_output)}")
    parsed = _extract_json_from_text(llm_output)
    
    if not parsed:
        # Last resort: try to extract partial data from very truncated output
        # This handles cases like {"intent":"AVAIL (truncated)
        intent_partial = re.search(r'"intent"\s*:\s*"([^"]*)', llm_output, re.IGNORECASE)
        if intent_partial:
            intent_raw = intent_partial.group(1).upper().strip()
            intent = UNKNOWN
            
            # Map partial intent to full intent
            if "PRICE" in intent_raw or intent_raw.startswith("PRICE"):
                intent = PRICE_INQUIRY
            elif "AVAIL" in intent_raw or intent_raw.startswith("AVAIL"):
                intent = AVAILABILITY_INQUIRY
            elif "PRODUCT" in intent_raw or intent_raw.startswith("PRODUCT"):
                intent = PRODUCT_LOOKUP
            elif "UNKNOWN" in intent_raw or intent_raw.startswith("UNKNOWN"):
                intent = UNKNOWN
            
            # Try to get product_query if present (may also be truncated)
            product_query_match = re.search(r'"product_query"\s*:\s*"([^"]*)', llm_output, re.IGNORECASE)
            product_query = product_query_match.group(1) if product_query_match else ""
            
            logger.info(f"Successfully extracted partial data from truncated JSON: intent={intent} (from partial '{intent_raw}'), product_query='{product_query}'")
            return {
                "intent": intent,
                "product_query": product_query,
                "attributes": {}
            }
        
        # Only log warning if we truly couldn't extract anything
        logger.warning(f"[TRACE {trace_id}] LLM_PARSER_JSON_FAIL output_len={len(llm_output)} output_preview='{llm_output[:300]}' returning=UNKNOWN")
        # Log full output for debugging if it's not too long
        if len(llm_output) < 500:
            logger.debug(f"[TRACE {trace_id}] LLM_PARSER_FULL_OUTPUT: {llm_output}")
        return default_result
    
    # Validate and sanitize
    result = _validate_parsed_result(parsed)
    
    logger.info(f"[TRACE {trace_id}] LLM_PARSER_RESULT intent={result['intent']} product_query='{result['product_query']}' query_len={len(result['product_query'])}")
    return result
