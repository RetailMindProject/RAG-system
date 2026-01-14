"""
Customer authentication via POS backend JWT introspection.
"""
import hashlib
import logging
import time
from typing import Dict, Optional
from fastapi import Request, HTTPException
from helpers.config import get_settings

logger = logging.getLogger(__name__)

# In-memory cache for introspection results
# Key: token_hash, Value: (identity_dict, expires_at)
_introspect_cache: Dict[str, tuple] = {}
_cache_ttl = 60  # 60 seconds


def _hash_token(token: str) -> str:
    """Hash token for cache key (never store plaintext)."""
    return hashlib.sha256(token.encode()).hexdigest()


async def get_customer_identity(request: Request, pos_client) -> Dict:
    """
    Get customer identity from JWT token via POS backend introspection.
    
    Args:
        request: FastAPI request object
        pos_client: PosClient instance
    
    Returns:
        Dict with userId, email, firstName, lastName, role, expiresAt
    
    Raises:
        HTTPException(401): If Authorization header missing, invalid, or token invalid
    """
    # Read Authorization header
    auth_header = request.headers.get("Authorization", "")
    
    if not auth_header or not auth_header.startswith("Bearer "):
        settings = get_settings()
        default_lang = getattr(settings, "DEFAULT_LANG", "en")
        
        if default_lang == "ar":
            raise HTTPException(
                status_code=401,
                detail="الرجاء تسجيل الدخول للمتابعة."
            )
        else:
            raise HTTPException(
                status_code=401,
                detail="Please login to continue."
            )
    
    # Extract bearer token
    bearer_token = auth_header[7:].strip()  # Remove "Bearer " prefix
    
    if not bearer_token:
        settings = get_settings()
        default_lang = getattr(settings, "DEFAULT_LANG", "en")
        
        if default_lang == "ar":
            raise HTTPException(
                status_code=401,
                detail="الرجاء تسجيل الدخول للمتابعة."
            )
        else:
            raise HTTPException(
                status_code=401,
                detail="Please login to continue."
            )
    
    # Check cache
    token_hash = _hash_token(bearer_token)
    if token_hash in _introspect_cache:
        cached_identity, cache_expires_at = _introspect_cache[token_hash]
        
        # Check if cache is still valid
        if time.time() < cache_expires_at:
            logger.debug(f"Using cached introspection result for token hash: {token_hash[:8]}...")
            return cached_identity
        else:
            # Cache expired, remove it
            del _introspect_cache[token_hash]
    
    # Call POS introspection endpoint
    try:
        introspect_result = await pos_client.introspect_token(bearer_token)
    except Exception as e:
        logger.error(f"Failed to introspect token: {type(e).__name__}: {str(e)[:200]}")
        settings = get_settings()
        default_lang = getattr(settings, "DEFAULT_LANG", "en")
        
        if default_lang == "ar":
            raise HTTPException(
                status_code=401,
                detail="فشل التحقق من الهوية. يرجى تسجيل الدخول مرة أخرى."
            )
        else:
            raise HTTPException(
                status_code=401,
                detail="Failed to verify identity. Please login again."
            )
    
    # Check if token is valid
    if not introspect_result.get("valid", False):
        settings = get_settings()
        default_lang = getattr(settings, "DEFAULT_LANG", "en")
        
        if default_lang == "ar":
            raise HTTPException(
                status_code=401,
                detail="غير مصرح. يرجى تسجيل الدخول مرة أخرى."
            )
        else:
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: please login again."
            )
    
    # Check if role is CUSTOMER
    role = introspect_result.get("role", "")
    if role != "CUSTOMER":
        logger.warning(f"Token introspection returned non-CUSTOMER role: {role}")
        settings = get_settings()
        default_lang = getattr(settings, "DEFAULT_LANG", "en")
        
        if default_lang == "ar":
            raise HTTPException(
                status_code=401,
                detail="غير مصرح. يرجى تسجيل الدخول كعميل."
            )
        else:
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: customer access required."
            )
    
    # Build identity dict
    identity = {
        "userId": introspect_result.get("userId"),
        "email": introspect_result.get("email", ""),
        "firstName": introspect_result.get("firstName", ""),
        "lastName": introspect_result.get("lastName", ""),
        "role": role,
        "expiresAt": introspect_result.get("expiresAt")
    }
    
    # Cache the result
    cache_expires_at = time.time() + _cache_ttl
    _introspect_cache[token_hash] = (identity, cache_expires_at)
    
    # Clean up expired cache entries (simple cleanup every 100 calls)
    if len(_introspect_cache) > 1000:
        current_time = time.time()
        expired_keys = [
            key for key, (_, exp_at) in _introspect_cache.items()
            if exp_at < current_time
        ]
        for key in expired_keys:
            del _introspect_cache[key]
    
    logger.info(f"Token introspection successful for userId: {identity.get('userId')}")
    return identity

