"""
Rate limiting for API endpoints.
Supports in-memory and Redis-based rate limiting.
"""
import time
import logging
from typing import Optional, Dict, Tuple
from collections import defaultdict, deque
from helpers.config import get_settings

logger = logging.getLogger(__name__)

# In-memory rate limiter (per instance)
_memory_store: Dict[str, deque] = defaultdict(deque)
_memory_lock = {}  # Simple dict for tracking (not thread-safe, but acceptable for single-instance)

# Redis client (optional)
_redis_client = None


def _init_redis():
    """Initialize Redis client if available."""
    global _redis_client
    if _redis_client is not None:
        return _redis_client
    
    try:
        settings = get_settings()
        redis_url = getattr(settings, "REDIS_URL", None)
        if redis_url:
            import redis.asyncio as redis
            _redis_client = redis.from_url(redis_url, decode_responses=True)
            logger.info("Redis rate limiter initialized")
            return _redis_client
    except ImportError:
        logger.debug("Redis not available, using in-memory rate limiter")
    except Exception as e:
        logger.warning(f"Failed to initialize Redis: {e}, using in-memory rate limiter")
    
    return None


def _memory_rate_limit(key: str, max_requests: int, window_seconds: int) -> Tuple[bool, Optional[int]]:
    """
    In-memory rate limiting using sliding window.
    
    Args:
        key: Rate limit key (e.g., "user_id:project_id")
        max_requests: Maximum requests allowed
        window_seconds: Time window in seconds
    
    Returns:
        (allowed: bool, retry_after: Optional[int])
    """
    now = time.time()
    cutoff = now - window_seconds
    
    # Get or create deque for this key
    requests = _memory_store[key]
    
    # Remove old requests (before cutoff)
    while requests and requests[0] < cutoff:
        requests.popleft()
    
    # Check if limit exceeded
    if len(requests) >= max_requests:
        # Calculate retry_after (seconds until oldest request expires)
        if requests:
            retry_after = int(requests[0] + window_seconds - now) + 1
            retry_after = max(1, retry_after)  # At least 1 second
        else:
            retry_after = window_seconds
        return False, retry_after
    
    # Add current request
    requests.append(now)
    return True, None


async def _redis_rate_limit(key: str, max_requests: int, window_seconds: int) -> Tuple[bool, Optional[int]]:
    """
    Redis-based rate limiting using sliding window.
    
    Args:
        key: Rate limit key (e.g., "user_id:project_id")
        max_requests: Maximum requests allowed
        window_seconds: Time window in seconds
    
    Returns:
        (allowed: bool, retry_after: Optional[int])
    """
    redis_key = f"rate_limit:{key}"
    now = time.time()
    cutoff = now - window_seconds
    
    try:
        redis = _init_redis()
        if not redis:
            # Fallback to memory
            return _memory_rate_limit(key, max_requests, window_seconds)
        
        # Use sorted set to store timestamps
        pipe = redis.pipeline()
        
        # Remove old entries
        pipe.zremrangebyscore(redis_key, 0, cutoff)
        
        # Count current entries
        pipe.zcard(redis_key)
        
        # Add current request
        pipe.zadd(redis_key, {str(now): now})
        
        # Set expiry
        pipe.expire(redis_key, window_seconds)
        
        results = await pipe.execute()
        count = results[1]  # zcard result
        
        if count >= max_requests:
            # Get oldest entry to calculate retry_after
            oldest = await redis.zrange(redis_key, 0, 0, withscores=True)
            if oldest:
                oldest_time = oldest[0][1]
                retry_after = int(oldest_time + window_seconds - now) + 1
                retry_after = max(1, retry_after)
            else:
                retry_after = window_seconds
            return False, retry_after
        
        return True, None
        
    except Exception as e:
        logger.warning(f"Redis rate limit error: {e}, falling back to memory")
        return _memory_rate_limit(key, max_requests, window_seconds)


async def check_rate_limit(
    identifier: str,
    max_requests: int = 30,
    window_seconds: int = 60,
    use_redis: bool = False
) -> Tuple[bool, Optional[int]]:
    """
    Check if request is within rate limit.
    
    Args:
        identifier: Unique identifier (e.g., "user_id:project_id" or IP address)
        max_requests: Maximum requests allowed in window
        window_seconds: Time window in seconds
        use_redis: Whether to use Redis (if available)
    
    Returns:
        (allowed: bool, retry_after: Optional[int])
        - allowed: True if request is allowed, False if rate limited
        - retry_after: Seconds to wait before retry (if rate limited)
    """
    if use_redis:
        return await _redis_rate_limit(identifier, max_requests, window_seconds)
    else:
        return _memory_rate_limit(identifier, max_requests, window_seconds)


def cleanup_memory_store(max_age_seconds: int = 3600):
    """Clean up old entries from memory store."""
    now = time.time()
    cutoff = now - max_age_seconds
    
    keys_to_remove = []
    for key, requests in _memory_store.items():
        # Remove old requests
        while requests and requests[0] < cutoff:
            requests.popleft()
        
        # Remove key if deque is empty
        if not requests:
            keys_to_remove.append(key)
    
    for key in keys_to_remove:
        del _memory_store[key]
    
    if keys_to_remove:
        logger.debug(f"Cleaned up {len(keys_to_remove)} rate limit entries")
