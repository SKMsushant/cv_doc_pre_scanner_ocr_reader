import os
import pytest
import pytest_asyncio
from redis import asyncio as aioredis

from config.settings import settings
from gateway.mock_kyc_provider import MockKYCProvider


def _build_test_redis_url() -> str:
    explicit = os.getenv("TEST_REDIS_URL")
    if explicit:
        return explicit
    base = getattr(settings, "REDIS_URL", "redis://localhost:6379/0").rsplit("/", 1)[0]
    return f"{base}/15"  # Isolated test DB index 15 (never touches /0)


TEST_REDIS_URL = _build_test_redis_url()


@pytest_asyncio.fixture
async def real_redis():
    if TEST_REDIS_URL.rstrip("/").endswith("/0"):
        raise RuntimeError("Unsafe TEST_REDIS_URL ending in /0; use a dedicated index like /15.")

    client = aioredis.from_url(TEST_REDIS_URL, decode_responses=True, socket_connect_timeout=5.0)
    assert await client.ping() is True
    await client.flushdb()
    try:
        yield client
    finally:
        await client.flushdb()
        await client.aclose()


@pytest.mark.redis
@pytest.mark.asyncio
async def test_real_redis_caches_token_and_consent_with_ttl(real_redis, monkeypatch, tmp_path):
    monkeypatch.setattr("gateway.mock_kyc_provider.mock_client_redis", real_redis)

    # Isolate in-memory fallback cache so we prove cache hits come from real Redis
    provider = MockKYCProvider(records_path=tmp_path / "missing.json", photo_dir=tmp_path)
    provider._TOKEN_CACHE = {"token": None, "expires_at": 0.0}
    provider._CONSENT_CACHE = {"consent_id": None, "exp": 0.0}

    first = await provider.initiate_digilocker_consent(consent="allow")
    second = await provider.initiate_digilocker_consent(consent="allow")

    assert first.consent_id is not None
    assert first.consent_id == second.consent_id

    cached_consent = await real_redis.get("mock:consent_id:_mock_consent_id_")
    ttl = await real_redis.ttl("mock:consent_id:_mock_consent_id_")
    assert cached_consent == first.consent_id
    assert 0 < ttl <= 3600


@pytest.mark.unit
@pytest.mark.asyncio
async def test_redis_down_falls_back_to_memory_cache_without_crashing(monkeypatch, tmp_path):
    # Closed port 6399 simulates Redis outage (tests MockKYCProvider fallback path)
    dead_redis = aioredis.from_url("redis://127.0.0.1:6399/15", decode_responses=True, socket_connect_timeout=0.2)
    monkeypatch.setattr("gateway.mock_kyc_provider.mock_client_redis", dead_redis)

    provider = MockKYCProvider(records_path=tmp_path / "missing.json", photo_dir=tmp_path)
    provider._TOKEN_CACHE = {"token": None, "expires_at": 0.0}
    provider._CONSENT_CACHE = {"consent_id": None, "exp": 0.0}

    try:
        res = await provider.initiate_digilocker_consent(consent="allow")
        assert res.user_local_consent_given is True
        assert res.consent_id.startswith("mock_consent_")
    finally:
        await dead_redis.aclose()