"""Redis cache for answers.

Same question (case/whitespace-insensitive) + same documents + same LLM
-> served from Redis, without hitting pgvector or the LLM again.
If Redis isn't running, the app still works, just uncached.
"""

import hashlib
import json
import logging

import config

log = logging.getLogger("rag.cache")
VERSION_KEY = "rag:docs_version"   # bumped on every ingest -> old answers stop matching


class AnswerCache:
    def __init__(self, client=None):
        self.client = client
        if self.client is None:
            try:
                import redis
                self.client = redis.Redis.from_url(config.REDIS_URL, decode_responses=True, socket_timeout=1)
                self.client.ping()
            except Exception as e:                      # Redis down / not installed
                log.warning("Redis unavailable (%s) - running without cache", e)
                self.client = None

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def _key(self, question: str) -> str:
        version = self.client.get(VERSION_KEY) or "0"
        normalized = " ".join(question.lower().split())
        digest = hashlib.sha256(f"{config.LLM_PROVIDER}|{version}|{normalized}".encode()).hexdigest()
        return f"rag:answer:{digest}"

    def get(self, question: str):
        if not self.enabled:
            return None
        try:
            raw = self.client.get(self._key(question))
            return json.loads(raw) if raw else None
        except Exception as e:
            log.warning("cache read failed: %s", e)
            return None

    def set(self, question: str, value: dict):
        if not self.enabled:
            return
        try:
            self.client.set(self._key(question), json.dumps(value), ex=config.CACHE_TTL_SECONDS)
        except Exception as e:
            log.warning("cache write failed: %s", e)

    def invalidate(self):
        """Call after ingesting documents: answers may change."""
        if self.enabled:
            try:
                self.client.incr(VERSION_KEY)
            except Exception as e:
                log.warning("cache invalidate failed: %s", e)
