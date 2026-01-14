"""
User-scoped context store with TTL cache.
Keyed by (project_id, user_id) for 15 minutes.
"""
import time
import logging
from typing import Dict, Optional, Any

logger = logging.getLogger(__name__)

# In-memory context store
# Key: (project_id, user_id), Value: (context_dict, expires_at)
_context_store: Dict[tuple, tuple] = {}
_context_ttl = 15 * 60  # 15 minutes in seconds


def set_context(project_id: str, user_id: int, ctx: Dict[str, Any]) -> None:
    """
    Set user context for a project.
    
    Args:
        project_id: Project identifier
        user_id: User ID from JWT introspection
        ctx: Context dictionary with fields:
            - last_route: "POS_LIVE" | "RAG_DOCS" | "LLM_GENERAL"
            - last_pos_query: str (optional)
            - last_pos_results: list[dict] (optional, top 5 products)
            - last_entities: list[str] (optional)
            - updated_at: float (timestamp)
    """
    key = (project_id, user_id)
    expires_at = time.time() + _context_ttl
    
    # Ensure required fields
    ctx["updated_at"] = time.time()
    
    _context_store[key] = (ctx, expires_at)
    logger.debug(f"Context saved for project_id={project_id}, user_id={user_id}, route={ctx.get('last_route')}")


def get_context(project_id: str, user_id: int) -> Optional[Dict[str, Any]]:
    """
    Get user context for a project.
    
    Args:
        project_id: Project identifier
        user_id: User ID from JWT introspection
    
    Returns:
        Context dictionary or None if not found/expired
    """
    key = (project_id, user_id)
    
    if key not in _context_store:
        return None
    
    ctx, expires_at = _context_store[key]
    
    # Check if expired
    if time.time() >= expires_at:
        del _context_store[key]
        logger.debug(f"Context expired for project_id={project_id}, user_id={user_id}")
        return None
    
    logger.debug(f"Context retrieved for project_id={project_id}, user_id={user_id}, route={ctx.get('last_route')}")
    return ctx


def clear_context(project_id: str, user_id: int) -> None:
    """
    Clear user context for a project.
    
    Args:
        project_id: Project identifier
        user_id: User ID from JWT introspection
    """
    key = (project_id, user_id)
    if key in _context_store:
        del _context_store[key]
        logger.debug(f"Context cleared for project_id={project_id}, user_id={user_id}")


def cleanup_expired_contexts() -> None:
    """Clean up expired context entries."""
    current_time = time.time()
    expired_keys = [
        key for key, (_, exp_at) in _context_store.items()
        if exp_at < current_time
    ]
    for key in expired_keys:
        del _context_store[key]
    
    if expired_keys:
        logger.debug(f"Cleaned up {len(expired_keys)} expired context entries")


# Periodic cleanup (call this from a background task if needed)
# For now, cleanup happens on-demand when store size > 1000
def _auto_cleanup_if_needed():
    """Auto-cleanup if store is too large."""
    if len(_context_store) > 1000:
        cleanup_expired_contexts()

