"""
Backward-compatible user-scoped context store API.

Historically this module was in-memory only. It now delegates to a ContextStore
implementation:
- Redis (shared/persistent) when `REDIS_URL` is configured
- In-memory fallback when Redis is not configured/available

Public function signatures are preserved to avoid breaking existing callers/tests.
"""

import logging
import time
from typing import Dict, Optional, Any

from helpers.context_store import get_context_store_bundle
from helpers.config import get_settings

logger = logging.getLogger(__name__)

# Local in-process mirror for immediate read-after-write.
# This preserves historical behavior (sync set/get) while still persisting to Redis
# when configured. Key: (project_id, user_id) -> (ctx, expires_at)
_local_store: Dict[tuple, tuple] = {}

# Backward-compat test hooks: some legacy tests import these symbols directly.
# Expose the local mirror under the old names.
_context_store = _local_store
_context_ttl = 15 * 60


def _local_ttl_seconds() -> int:
    settings = get_settings()
    return int(getattr(settings, "CONTEXT_TTL_SECONDS", 15 * 60))


def _local_set(project_id: str, user_id: int, ctx: Dict[str, Any]) -> None:
    key = (project_id, int(user_id))
    exp = time.time() + _local_ttl_seconds()
    # shallow copy to avoid external mutation
    _local_store[key] = (dict(ctx or {}), exp)


def _local_get(project_id: str, user_id: int) -> Optional[Dict[str, Any]]:
    key = (project_id, int(user_id))
    item = _local_store.get(key)
    if not item:
        return None
    ctx, exp = item
    if time.time() >= exp:
        _local_store.pop(key, None)
        return None
    return dict(ctx)


def _local_clear(project_id: str, user_id: int) -> None:
    _local_store.pop((project_id, int(user_id)), None)


def cleanup_expired_contexts() -> None:
    """Clean up local mirror (Redis uses TTL)."""
    now = time.time()
    expired = [k for k, (_, exp) in _local_store.items() if exp <= now]
    for k in expired:
        _local_store.pop(k, None)


def set_context(project_id: str, user_id: int, ctx: Dict[str, Any]) -> None:
    """
    Set user context for a project.

    NOTE: This function is sync for backward compatibility; it schedules an async write.
    """
    # Always write to local mirror synchronously for deterministic behavior and tests.
    _local_set(project_id, int(user_id), ctx)

    bundle = get_context_store_bundle()
    try:
        import asyncio

        loop = asyncio.get_event_loop()
        if loop.is_running():
            loop.create_task(bundle.primary.set(project_id, int(user_id), ctx))
        else:
            loop.run_until_complete(bundle.primary.set(project_id, int(user_id), ctx))
    except Exception:
        # If we can't persist (e.g., already in an event loop in sync context),
        # the local mirror still provides correct behavior.
        logger.debug("set_context persist failed; local mirror still set")


def get_context(project_id: str, user_id: int) -> Optional[Dict[str, Any]]:
    """
    Get user context for a project.

    NOTE: Sync wrapper for backward compatibility.
    """
    # Prefer local mirror for immediate follow-up behavior.
    local = _local_get(project_id, int(user_id))
    if local is not None:
        return local

    bundle = get_context_store_bundle()
    try:
        import asyncio

        loop = asyncio.get_event_loop()
        if loop.is_running():
            ctx = asyncio.run_coroutine_threadsafe(
                bundle.primary.get(project_id, int(user_id)), loop
            ).result(timeout=0.25)
        else:
            ctx = loop.run_until_complete(bundle.primary.get(project_id, int(user_id)))

        if ctx is not None:
            _local_set(project_id, int(user_id), ctx)
        return ctx
    except Exception:
        return None


def clear_context(project_id: str, user_id: int) -> None:
    """Clear user context for a project."""
    _local_clear(project_id, int(user_id))
    bundle = get_context_store_bundle()
    try:
        import asyncio

        loop = asyncio.get_event_loop()
        if loop.is_running():
            loop.create_task(bundle.primary.clear(project_id, int(user_id)))
        else:
            loop.run_until_complete(bundle.primary.clear(project_id, int(user_id)))
    except Exception:
        try:
            import asyncio

            asyncio.run(bundle.fallback.clear(project_id, int(user_id)))
        except Exception:
            pass

