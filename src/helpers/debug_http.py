"""
Debug helpers for safe HTTP logging (no secrets).
"""
import re
from typing import Dict, Any, Optional


def safe_url(url: str) -> str:
    """
    Sanitize URL for logging (remove API keys from query params).
    
    Args:
        url: Full URL string
    
    Returns:
        Sanitized URL with sensitive params masked
    """
    if not url:
        return ""
    
    # Remove common API key patterns from URL
    patterns = [
        (r'[?&]api[_-]?key=([^&]+)', r'?api_key=***'),
        (r'[?&]token=([^&]+)', r'?token=***'),
        (r'[?&]auth=([^&]+)', r'?auth=***'),
    ]
    
    safe = url
    for pattern, replacement in patterns:
        safe = re.sub(pattern, replacement, safe, flags=re.IGNORECASE)
    
    return safe


def safe_headers(headers: Dict[str, Any]) -> Dict[str, str]:
    """
    Sanitize headers for logging (mask auth tokens).
    
    Args:
        headers: Headers dict
    
    Returns:
        Sanitized headers dict with sensitive values masked
    """
    if not headers:
        return {}
    
    safe = {}
    sensitive_keys = ['authorization', 'api-key', 'x-api-key', 'x-auth-token', 'cookie']
    
    for key, value in headers.items():
        key_lower = key.lower()
        if any(sensitive in key_lower for sensitive in sensitive_keys):
            if isinstance(value, str) and len(value) > 4:
                safe[key] = f"{value[:4]}***"
            else:
                safe[key] = "***"
        else:
            safe[key] = str(value)[:200]  # Truncate long values
    
    return safe


def safe_body_preview(text: Optional[str], limit: int = 500) -> str:
    """
    Get safe preview of response body for logging.
    
    Args:
        text: Body text (may be None)
        limit: Max characters to return
    
    Returns:
        Preview string (truncated if needed)
    """
    if not text:
        return ""
    
    # Remove potential secrets (API keys, tokens)
    text = str(text)
    
    # Mask common secret patterns
    patterns = [
        (r'"api[_-]?key"\s*:\s*"[^"]+"', '"api_key": "***"'),
        (r'"token"\s*:\s*"[^"]+"', '"token": "***"'),
        (r'"auth"\s*:\s*"[^"]+"', '"auth": "***"'),
        (r'sk-[a-zA-Z0-9]{20,}', 'sk-***'),
        (r'AIza[0-9A-Za-z_-]{35}', 'AIza***'),
    ]
    
    for pattern, replacement in patterns:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    return text[:limit]


def mask_api_key(key: Optional[str]) -> str:
    """
    Mask API key showing only last 4 chars.
    
    Args:
        key: API key string
    
    Returns:
        Masked key (e.g., "***abcd" or "not_set")
    """
    if not key:
        return "not_set"
    
    key_str = str(key)
    if len(key_str) <= 4:
        return "***"
    
    return f"***{key_str[-4:]}"

