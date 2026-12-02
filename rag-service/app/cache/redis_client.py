"""One shared Redis client for the caches, with a small circuit breaker.

The caches are only an optimization. If Redis is down, a call fails once
(fast: no client-side retries, short timeouts) and Redis is then skipped
for COOLDOWN_SECONDS, so an outage costs one short delay instead of a
timeout on every request.
"""

import logging
import time

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.core.config import settings


_log = logging.getLogger(__name__)

COOLDOWN_SECONDS = 30

def key_prefix() -> str:
    """Namespace of every key SnapRAG writes (the Redis may be shared)."""
    return settings.REDIS_KEY_PREFIX


def _build_client() -> redis.Redis:
    options = dict(
        decode_responses=True,
        socket_connect_timeout=settings.REDIS_TIMEOUT_SECONDS,
        socket_timeout=settings.REDIS_TIMEOUT_SECONDS,
        retry=Retry(NoBackoff(), 0),
    )

    # A rediss:// URL (Upstash) turns TLS on by itself. Built lazily: no
    # connection is opened until the first command.
    if settings.REDIS_URL:
        return redis.Redis.from_url(settings.REDIS_URL, **options)

    return redis.Redis(
        host=settings.REDIS_HOST,
        port=settings.REDIS_PORT,
        db=settings.REDIS_DB,
        **options,
    )


redis_client = _build_client()

_skip_until = 0.0


def redis_call(operation, on_failure: str):
    """Run `operation(redis_client)` and return its result, or None when Redis
    is unavailable (now, or within the cooldown after a recent failure)."""

    global _skip_until

    if time.monotonic() < _skip_until:
        return None

    try:
        return operation(redis_client)
    except redis.RedisError as exc:
        _skip_until = time.monotonic() + COOLDOWN_SECONDS
        _log.warning(
            "Redis unavailable (%s); %s. Skipping Redis for %ds.",
            exc, on_failure, COOLDOWN_SECONDS,
        )
        return None
