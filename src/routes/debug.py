"""
Debug endpoint for hybrid flow diagnostics.
"""
from fastapi import APIRouter, Request
from helpers.config import get_settings
from helpers.debug_http import mask_api_key, safe_url
import logging
import uuid
import httpx
from typing import Dict, Any

logger = logging.getLogger(__name__)

debug_router = APIRouter(
    prefix="/api/v1/debug",
    tags=["debug"],
)


@debug_router.get("/hybrid")
async def debug_hybrid(request: Request) -> Dict[str, Any]:
    """
    Debug self-test endpoint for hybrid flow diagnostics.
    Returns configuration and connectivity status for LLM and POS backends.
    """
    trace_id = uuid.uuid4().hex[:12]
    settings = get_settings()
    
    result = {
        "trace_id": trace_id,
        "env": {
            "GENERATION_BACKEND": getattr(settings, "GENERATION_BACKEND", "not_set"),
            "GENERATION_MODEL_ID": getattr(settings, "GENERATION_MODEL_ID", "not_set"),
            "OPENAI_API_URL_set": bool(getattr(settings, "OPENAI_API_URL", None)),
            "GOOGLE_API_KEY_set": bool(getattr(settings, "GOOGLE_API_KEY", None)),
            "POS_BASE_URL": getattr(settings, "POS_BASE_URL", "not_set"),
            "POS_API_KEY_set": bool(getattr(settings, "POS_API_KEY", None)),
        },
        "llm_ping": {"ok": False, "status": "not_tested", "reason": ""},
        "pos_ping": {"ok": False, "status": "not_tested", "reason": "", "sample_items": 0}
    }
    
    # Test LLM connectivity
    try:
        generation_client = request.app.generation_client
        if not generation_client:
            result["llm_ping"] = {"ok": False, "status": "error", "reason": "generation_client not initialized"}
        else:
            # Send minimal test prompt
            test_prompt = "test"
            try:
                output = generation_client.generate_text(
                    prompt=test_prompt,
                    max_output_tokens=10,
                    temperature=0.1
                )
                if output:
                    result["llm_ping"] = {"ok": True, "status": "success", "reason": "LLM responded successfully"}
                else:
                    result["llm_ping"] = {"ok": False, "status": "error", "reason": "LLM returned None"}
            except Exception as e:
                error_type = type(e).__name__
                error_msg = str(e)[:200]
                result["llm_ping"] = {
                    "ok": False,
                    "status": "error",
                    "reason": f"{error_type}: {error_msg}"
                }
    except Exception as e:
        result["llm_ping"] = {"ok": False, "status": "error", "reason": f"Failed to access generation_client: {str(e)[:200]}"}
    
    # Test POS connectivity
    pos_base_url = getattr(settings, "POS_BASE_URL", None)
    if not pos_base_url:
        result["pos_ping"] = {"ok": False, "status": "not_configured", "reason": "POS_BASE_URL not set"}
    else:
        try:
            timeout = getattr(settings, "POS_TIMEOUT_SECONDS", 5.0)
            api_key = getattr(settings, "POS_API_KEY", None)
            
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["X-API-Key"] = api_key
            
            url = f"{pos_base_url.rstrip('/')}/api/public/products/suggestions"
            params = {"query": "milk", "limit": 1}
            
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(url, params=params, headers=headers)
                
                if response.status_code == 200:
                    data = response.json()
                    items = data.get("items", [])
                    result["pos_ping"] = {
                        "ok": True,
                        "status": "success",
                        "reason": "POS API responded successfully",
                        "sample_items": len(items)
                    }
                else:
                    result["pos_ping"] = {
                        "ok": False,
                        "status": f"http_{response.status_code}",
                        "reason": f"POS API returned status {response.status_code}",
                        "sample_items": 0
                    }
        except httpx.TimeoutException:
            result["pos_ping"] = {"ok": False, "status": "timeout", "reason": f"POS API request timed out after {timeout}s", "sample_items": 0}
        except httpx.ConnectError as e:
            result["pos_ping"] = {"ok": False, "status": "connect_error", "reason": f"Failed to connect to POS API: {str(e)[:200]}", "sample_items": 0}
        except Exception as e:
            error_type = type(e).__name__
            result["pos_ping"] = {"ok": False, "status": "error", "reason": f"{error_type}: {str(e)[:200]}", "sample_items": 0}
    
    logger.info(f"[TRACE {trace_id}] DEBUG_HYBRID_TEST llm_ok={result['llm_ping']['ok']} pos_ok={result['pos_ping']['ok']}")
    return result

