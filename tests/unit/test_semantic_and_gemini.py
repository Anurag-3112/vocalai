"""Unit tests for GeminiClient, BudgetLimiter, CircuitBreaker, and cache key isolation."""

import json

import httpx
import pytest

from vocalai.semantic import (
    BudgetConfig,
    BudgetLimiter,
    CircuitBreaker,
    FakeClock,
    GeminiClient,
    LLMCircuitOpenError,
    LLMDailyBudgetError,
    LLMMissingKeyError,
    compute_cache_key,
)


async def test_gemini_client_success_and_retry_and_circuit_breaker() -> None:
    clock = FakeClock()
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.headers["x-goog-api-key"] == "test-key"
        if attempts == 1:
            return httpx.Response(503, json={"error": {"message": "temporary"}})
        payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "results": [
                                            {
                                                "rule_id": "P10",
                                                "verdict": "pass",
                                                "turn_indexes": [0],
                                                "quoted_evidence": "",
                                                "reason": "Clean",
                                            }
                                        ]
                                    }
                                )
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {"totalTokenCount": 142},
        }
        return httpx.Response(200, json=payload)

    async_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        client = GeminiClient(
            api_key="test-key",
            clock=clock,
            max_retries=2,
            http_client=async_client,
        )
        completion = await client.complete(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
            json_schema={"type": "OBJECT"},
        )
        assert completion.tokens_used == 142
        assert attempts == 2
    finally:
        await async_client.aclose()


async def test_gemini_missing_key_and_daily_quota_and_circuit_open() -> None:
    empty_client = GeminiClient(api_key="")
    with pytest.raises(LLMMissingKeyError):
        await empty_client.complete([{"role": "user", "content": "hi"}], json_schema={})

    clock = FakeClock()
    breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=clock)
    breaker.record_failure()
    breaker.record_failure()
    assert breaker.state == "open"
    with pytest.raises(LLMCircuitOpenError):
        breaker.before_request()
    clock.advance(31.0)
    assert breaker.state == "half_open"

    limiter = BudgetLimiter(BudgetConfig(rpm=5, tpm=5000, rpd=1, tpd=5000), clock=clock)
    await limiter.acquire(100)
    with pytest.raises(LLMDailyBudgetError):
        await limiter.acquire(100)


def test_cache_key_includes_policy_hash() -> None:
    k1 = compute_cache_key(
        input_hash="h1",
        policy_version="1.0.0",
        policy_hash="sha256:aaa",
        model="gemini-2.5-flash",
        prompt_version="v2",
    )
    k2 = compute_cache_key(
        input_hash="h1",
        policy_version="1.0.0",
        policy_hash="sha256:bbb",
        model="gemini-2.5-flash",
        prompt_version="v2",
    )
    assert k1 != k2
