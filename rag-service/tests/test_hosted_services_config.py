"""Hosted Qdrant / Redis configuration and the Redis key namespace."""

import asyncio

import redis

from app.api.dependencies import qdrant as qdrant_dependency
from app.cache import cache_service, embedding_cache, redis_client as redis_module
from app.core.config import settings


class FakeRedis:
    """Just the commands the caches use. A shared Redis holds a foreign key."""

    def __init__(self):
        self.data = {"other_project:session:1": "keep", "answer_cache:legacy": "keep"}
        self.flushed = False

    def get(self, key):
        return self.data.get(key)

    def setex(self, key, ttl, value):
        self.data[key] = value

    def set(self, key, value, ex=None):
        self.data[key] = value

    def scan_iter(self, match):
        prefix = match.rstrip("*")
        return [k for k in list(self.data) if k.startswith(prefix)]

    def delete(self, key):
        self.data.pop(key, None)

    def flushdb(self):
        self.flushed = True

    flushall = flushdb


def use_fake_redis(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr(redis_module, "redis_client", fake)
    monkeypatch.setattr(redis_module, "_skip_until", 0.0)
    return fake


def test_keys_are_namespaced_and_clearing_touches_only_ours(monkeypatch):
    fake = use_fake_redis(monkeypatch)

    cache_service.set_cache("what is x?", {"answer": "x"})
    embedding_cache.set_embedding("what is x?", [0.1])

    ours = [k for k in fake.data if k.startswith(settings.REDIS_KEY_PREFIX)]
    assert len(ours) == 2
    assert settings.REDIS_KEY_PREFIX == "snaprag:"

    cache_service.clear_all_cache()

    assert "other_project:session:1" in fake.data
    assert "answer_cache:legacy" in fake.data  # unprefixed key: not ours
    assert not any(k.startswith("snaprag:answer_cache:") for k in fake.data)
    assert any(k.startswith("snaprag:embedding:") for k in fake.data)
    assert fake.flushed is False


def test_a_redis_outage_is_fail_open(monkeypatch):
    class Down:
        def get(self, key):
            raise redis.ConnectionError("down")

    monkeypatch.setattr(redis_module, "redis_client", Down())
    monkeypatch.setattr(redis_module, "_skip_until", 0.0)

    assert cache_service.get_cache("q") is None
    assert embedding_cache.get_embedding("q") is None


def test_redis_url_selects_a_tls_client(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", "rediss://default:pw@example.upstash.io:6379")

    client = redis_module._build_client()
    kwargs = client.connection_pool.connection_kwargs

    assert kwargs["host"] == "example.upstash.io"
    assert client.connection_pool.connection_class is redis.SSLConnection
    assert kwargs["socket_timeout"] == settings.REDIS_TIMEOUT_SECONDS


def test_without_redis_url_host_and_port_are_used(monkeypatch):
    monkeypatch.setattr(settings, "REDIS_URL", "")
    monkeypatch.setattr(settings, "REDIS_HOST", "somehost")

    kwargs = redis_module._build_client().connection_pool.connection_kwargs

    assert kwargs["host"] == "somehost"


def test_qdrant_url_and_key_are_used_when_set(monkeypatch):
    seen = {}
    monkeypatch.setattr(qdrant_dependency, "QdrantClient", lambda **kw: seen.update(kw) or "client")
    monkeypatch.setattr(settings, "QDRANT_URL", "https://x.cloud.qdrant.io:6333")
    monkeypatch.setattr(settings, "QDRANT_API_KEY", "secret")

    assert qdrant_dependency._build_client() == "client"
    assert seen == {"url": "https://x.cloud.qdrant.io:6333", "api_key": "secret"}


def test_qdrant_falls_back_to_host_and_port(monkeypatch):
    seen = {}
    monkeypatch.setattr(qdrant_dependency, "QdrantClient", lambda **kw: seen.update(kw) or "client")
    monkeypatch.setattr(settings, "QDRANT_URL", "")

    qdrant_dependency._build_client()

    assert seen == {"host": settings.QDRANT_HOST, "port": settings.QDRANT_PORT}


def test_filtered_fields_get_payload_indexes_for_qdrant_cloud():
    from app.repositories import vector_repository

    calls = []

    class Recorder:
        def get_collections(self):
            return type("C", (), {"collections": []})()

        def create_collection(self, **kwargs):
            pass

        def create_payload_index(self, collection_name, field_name, field_schema):
            calls.append((collection_name, field_name))

    original = vector_repository.client
    vector_repository.client = Recorder()
    try:
        vector_repository.create_collection()
    finally:
        vector_repository.client = original

    # Every field the repository filters on, including the tenant owner.
    fields = {field for _, field in calls}
    assert {"owner_key", "document_name", "batch_id", "page"} <= fields


def test_existing_collection_gets_owner_index_without_recreation(monkeypatch):
    from qdrant_client.models import PayloadSchemaType
    from app.repositories import vector_repository

    calls = []

    class ExistingCollection:
        def get_collections(self):
            name = vector_repository.COLLECTION_NAME
            return type("C", (), {"collections": [type("N", (), {"name": name})]})()

        def create_collection(self, **kwargs):
            raise AssertionError("an existing collection must not be recreated")

        def create_payload_index(self, collection_name, field_name, field_schema):
            calls.append((collection_name, field_name, field_schema))

    monkeypatch.setattr(vector_repository, "client", ExistingCollection())

    vector_repository.create_collection()

    assert (vector_repository.COLLECTION_NAME, "owner_key", PayloadSchemaType.KEYWORD) in calls


def test_service_startup_ensures_qdrant_payload_indexes(monkeypatch):
    import importlib

    lifespan = importlib.import_module("app.core.lifespan")
    calls = []
    monkeypatch.setattr(lifespan, "get_embedding_model", lambda: None)
    monkeypatch.setattr(lifespan, "get_cross_encoder", lambda: None)
    monkeypatch.setattr(lifespan, "create_collection", lambda: calls.append("ensure"))
    monkeypatch.setattr(lifespan.os, "makedirs", lambda *_args, **_kwargs: None)

    async def start_and_stop():
        async with lifespan.lifespan(None):
            pass

    asyncio.run(start_and_stop())

    assert calls == ["ensure"]
