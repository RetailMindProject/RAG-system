import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol

from helpers.config import get_settings

logger = logging.getLogger(__name__)


class ContextStore(Protocol):
    async def get(self, project_id: str, user_id: int) -> Optional[Dict[str, Any]]: ...
    async def set(self, project_id: str, user_id: int, ctx: Dict[str, Any]) -> None: ...
    async def clear(self, project_id: str, user_id: int) -> None: ...


def _now_ts() -> float:
    return time.time()


def _normalize_context(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """
    Normalize context schema while preserving backward-compatible keys.

    Required v2 fields (best-effort, additive):
    - last_intent
    - last_products (full objects if available)
    - last_docs
    - language
    - timestamp
    """
    out = dict(ctx or {})

    # timestamps
    out["timestamp"] = float(out.get("timestamp") or _now_ts())
    # keep legacy updated_at field used by previous in-memory store
    out["updated_at"] = float(out.get("updated_at") or out["timestamp"])

    # language (best-effort, controllers pass it; fallback to DEFAULT_LANG)
    if not out.get("language"):
        settings = get_settings()
        out["language"] = getattr(settings, "DEFAULT_LANG", "en")

    # last_intent (best-effort mapping)
    if not out.get("last_intent"):
        out["last_intent"] = out.get("last_data_source") or out.get("last_route")

    # last_products (full schema) + keep existing lightweight last_products used by follow-up code/tests
    # If last_pos_results exist, they usually contain full {id,name,price,available} objects.
    last_pos_results = out.get("last_pos_results") or []
    if isinstance(last_pos_results, list) and last_pos_results:
        full = []
        for p in last_pos_results[:5]:
            if not isinstance(p, dict):
                continue
            full.append(
                {
                    "id": p.get("id"),
                    "name": p.get("name"),
                    "price": p.get("price"),
                    "available": p.get("available"),
                }
            )
        out.setdefault("last_products_full", full)

    # v2 required name "last_products": prefer full if caller didn't provide something else.
    # If legacy code/tests set last_products as lightweight, we preserve it and store full separately.
    if "last_products" not in out:
        out["last_products"] = out.get("last_products_full", [])

    # docs follow-up context (best-effort)
    if "last_docs" not in out:
        out["last_docs"] = []

    return out


class InMemoryContextStore:
    def __init__(self, ttl_seconds: int):
        self._ttl_seconds = int(ttl_seconds)
        # Key: (project_id, user_id) -> (ctx, expires_at)
        self._store: Dict[tuple, tuple] = {}

    async def get(self, project_id: str, user_id: int) -> Optional[Dict[str, Any]]:
        key = (project_id, int(user_id))
        item = self._store.get(key)
        if not item:
            return None
        ctx, expires_at = item
        if _now_ts() >= expires_at:
            try:
                del self._store[key]
            except KeyError:
                pass
            return None
        return dict(ctx)

    async def set(self, project_id: str, user_id: int, ctx: Dict[str, Any]) -> None:
        key = (project_id, int(user_id))
        normalized = _normalize_context(ctx)
        expires_at = _now_ts() + self._ttl_seconds
        self._store[key] = (normalized, expires_at)

        # opportunistic cleanup if too large
        if len(self._store) > 2000:
            await self._cleanup_expired()

    async def clear(self, project_id: str, user_id: int) -> None:
        key = (project_id, int(user_id))
        self._store.pop(key, None)

    async def _cleanup_expired(self) -> None:
        now = _now_ts()
        expired = [k for k, (_, exp) in self._store.items() if exp <= now]
        for k in expired:
            self._store.pop(k, None)


class RedisContextStore:
    def __init__(self, redis_url: str, ttl_seconds: int):
        self._redis_url = redis_url
        self._ttl_seconds = int(ttl_seconds)
        self._client = None

    def _key(self, project_id: str, user_id: int) -> str:
        return f"context:{project_id}:{int(user_id)}"

    def _get_client(self):
        if self._client is not None:
            return self._client
        import redis.asyncio as redis  # optional dependency

        self._client = redis.from_url(self._redis_url, decode_responses=True)
        return self._client

    async def get(self, project_id: str, user_id: int) -> Optional[Dict[str, Any]]:
        try:
            raw = await self._get_client().get(self._key(project_id, user_id))
            if not raw:
                return None
            ctx = json.loads(raw)
            if not isinstance(ctx, dict):
                return None
            return _normalize_context(ctx)
        except Exception as e:
            logger.warning(f"RedisContextStore.get failed ({type(e).__name__}); falling back to None")
            return None

    async def set(self, project_id: str, user_id: int, ctx: Dict[str, Any]) -> None:
        normalized = _normalize_context(ctx)
        try:
            await self._get_client().set(
                self._key(project_id, user_id),
                json.dumps(normalized, ensure_ascii=False),
                ex=self._ttl_seconds,
            )
        except Exception as e:
            logger.warning(f"RedisContextStore.set failed ({type(e).__name__}); dropping write")

    async def clear(self, project_id: str, user_id: int) -> None:
        try:
            await self._get_client().delete(self._key(project_id, user_id))
        except Exception as e:
            logger.warning(f"RedisContextStore.clear failed ({type(e).__name__}); ignored")


@dataclass(frozen=True)
class ContextStoreBundle:
    primary: ContextStore
    fallback: ContextStore


_bundle: Optional[ContextStoreBundle] = None


def get_context_store_bundle() -> ContextStoreBundle:
    """
    Returns a primary + fallback context store.
    - Primary: Redis (if configured and dependency available)
    - Fallback: In-memory
    """
    global _bundle
    if _bundle is not None:
        return _bundle

    settings = get_settings()
    ttl = int(getattr(settings, "CONTEXT_TTL_SECONDS", 15 * 60))
    mem = InMemoryContextStore(ttl_seconds=ttl)

    redis_url = getattr(settings, "REDIS_URL", None)
    if redis_url:
        try:
            # import check
            import redis.asyncio as _  # noqa: F401

            primary: ContextStore = RedisContextStore(redis_url=redis_url, ttl_seconds=ttl)
            _bundle = ContextStoreBundle(primary=primary, fallback=mem)
            logger.info("Context store initialized: Redis primary + in-memory fallback")
            return _bundle
        except Exception as e:
            logger.warning(f"Context store Redis init failed ({type(e).__name__}); using in-memory only")

    _bundle = ContextStoreBundle(primary=mem, fallback=mem)
    logger.info("Context store initialized: in-memory only")
    return _bundle

