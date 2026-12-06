"""LLMClient protocol, optional async GeminiClient (httpx), and deterministic FakeLLMClient."""

import logging
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from vocalai.evaluators.base import mask_sensitive_text
from vocalai.semantic.clock import Clock, SystemClock
from vocalai.semantic.limiter import BudgetConfig, BudgetLimiter, CircuitBreaker
from vocalai.semantic.schemas import (
    LLMCompletion,
    LLMDailyBudgetError,
    LLMMissingKeyError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
)

logger = logging.getLogger("vocalai.semantic")


class LLMClient(Protocol):
    """Async protocol for structured semantic completions."""

    @property
    def model_name(self) -> str:
        """Configured model identifier."""
        ...

    async def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        """Execute a single temperature=0 completion returning structured JSON."""
        ...


_RETRY_AFTER_TEXT_RE = re.compile(r"retry\s+in\s+(?P<secs>\d+(?:\.\d+)?)s", re.IGNORECASE)


def _extract_gemini_error(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    error = body.get("error")
    if isinstance(error, dict):
        return f"{error.get('status', '')} {error.get('message', '')}".strip()
    return str(error or "")


class GeminiClient:
    """Async Google Gemini REST client with budget limiting, retries, and circuit breaker."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.5-flash",
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        timeout_seconds: float = 15.0,
        max_retries: int = 2,
        max_retry_after_seconds: float = 65.0,
        clock: Clock | None = None,
        budget_limiter: BudgetLimiter | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        http_client: httpx.AsyncClient | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self._api_key = api_key.strip()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._max_retry_after_seconds = max_retry_after_seconds
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._budget = (
            budget_limiter
            if budget_limiter is not None
            else BudgetLimiter(BudgetConfig(), clock=self._clock)
        )
        self._circuit = (
            circuit_breaker
            if circuit_breaker is not None
            else CircuitBreaker(clock=self._clock)
        )
        self._external_http_client = http_client
        self._rng = rng if rng is not None else random.Random(0)
        self._warned_missing_key = False

    @property
    def model_name(self) -> str:
        return self._model

    def _estimate_tokens(self, messages: Sequence[dict[str, str]]) -> int:
        total_chars = sum(len(m.get("content", "")) for m in messages)
        return max(64, total_chars // 4 + 256)

    def _backoff_seconds(self, attempt: int) -> float:
        base = min(8.0, 0.5 * float(2**attempt))
        return base + self._rng.uniform(0.0, 0.25)

    def _parse_retry_after(self, response: httpx.Response, attempt: int) -> float | None:
        raw = response.headers.get("retry-after")
        if raw is not None:
            try:
                delay = float(raw.strip())
            except ValueError:
                delay = self._backoff_seconds(attempt)
            if delay < 0:
                return 0.0
            if delay > self._max_retry_after_seconds:
                return None
            return delay

        details = _extract_gemini_error(response)
        match = _RETRY_AFTER_TEXT_RE.search(details)
        if match is not None:
            buffered = max(0.0, float(match.group("secs"))) + 0.25
            return None if buffered > self._max_retry_after_seconds else buffered
        return self._backoff_seconds(attempt)

    @staticmethod
    def _is_daily_quota(response: httpx.Response) -> bool:
        details = _extract_gemini_error(response)
        return bool(
            details
            and re.search(r"\b(perday|per_day|rpd|tpd|daily)\b", details, re.IGNORECASE)
        )

    async def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        if not self._api_key:
            if not self._warned_missing_key:
                logger.warning(
                    "GEMINI_API_KEY is missing; semantic rules fall back to local/fail-closed mode."
                )
                self._warned_missing_key = True
            raise LLMMissingKeyError("GEMINI_API_KEY is not set.")

        self._circuit.before_request()
        reservation = await self._budget.acquire(self._estimate_tokens(messages))

        system_parts = [
            {"text": m["content"]}
            for m in messages
            if m.get("role") == "system" and m.get("content")
        ]
        user_parts = [
            {"text": m["content"]}
            for m in messages
            if m.get("role") != "system" and m.get("content")
        ]

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": user_parts}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "responseSchema": json_schema,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        url = f"{self._base_url}/models/{self._model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self._api_key,
        }

        owns_client = self._external_http_client is None
        client = (
            self._external_http_client
            if self._external_http_client is not None
            else httpx.AsyncClient(timeout=self._timeout_seconds)
        )

        try:
            for attempt in range(self._max_retries + 1):
                try:
                    response = await client.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=self._timeout_seconds,
                    )
                except httpx.TimeoutException as exc:
                    if attempt < self._max_retries:
                        await self._clock.sleep(self._backoff_seconds(attempt))
                        continue
                    self._circuit.record_failure()
                    raise LLMTimeoutError(
                        f"Gemini request timed out after {self._timeout_seconds}s."
                    ) from exc
                except httpx.HTTPError as exc:
                    if attempt < self._max_retries:
                        await self._clock.sleep(self._backoff_seconds(attempt))
                        continue
                    self._circuit.record_failure()
                    raise LLMResponseError(
                        f"Gemini transport error: {mask_sensitive_text(type(exc).__name__)}"
                    ) from exc

                if response.status_code == 429:
                    if self._is_daily_quota(response):
                        raise LLMDailyBudgetError("Gemini daily quota exhausted.")
                    retry_delay = self._parse_retry_after(response, attempt)
                    if retry_delay is not None and attempt < self._max_retries:
                        await self._clock.sleep(retry_delay)
                        continue
                    self._circuit.record_failure()
                    raise LLMRateLimitError("Gemini rate limit (429) exceeded.")

                if response.status_code >= 500:
                    if attempt < self._max_retries:
                        await self._clock.sleep(self._backoff_seconds(attempt))
                        continue
                    self._circuit.record_failure()
                    raise LLMResponseError(f"Gemini server error: HTTP {response.status_code}.")

                if response.status_code != 200:
                    self._circuit.record_failure()
                    raise LLMResponseError(f"Gemini API error: HTTP {response.status_code}.")

                try:
                    body = response.json()
                    candidates = body["candidates"]
                    parts = candidates[0]["content"]["parts"]
                    content = "".join(str(p.get("text", "")) for p in parts)
                    if not content:
                        raise ValueError("Empty Gemini candidate text.")
                    usage = body.get("usageMetadata") or {}
                    total_tokens = int(usage.get("totalTokenCount", 0))
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    self._circuit.record_failure()
                    raise LLMResponseError("Malformed JSON envelope from Gemini API.") from exc

                await self._budget.record_actual_tokens(reservation, total_tokens)
                self._circuit.record_success()
                return LLMCompletion(
                    raw_text=content,
                    tokens_used=max(0, total_tokens),
                    model=self._model,
                )

            self._circuit.record_failure()
            raise LLMResponseError("Gemini request failed after retries.")
        finally:
            if owns_client:
                await client.aclose()


@dataclass(frozen=True, slots=True)
class RecordedLLMRequest:
    """Captured request metadata recorded by FakeLLMClient."""

    messages: tuple[dict[str, str], ...]
    json_schema: dict[str, Any]


FakeHandler = Callable[
    [Sequence[dict[str, str]], dict[str, Any]],
    LLMCompletion | BaseException,
]


class FakeLLMClient:
    """Deterministic offline LLMClient for unit, invariant, and adversarial tests."""

    def __init__(
        self,
        *,
        model: str = "fake-gemini-2.5-flash",
        handler: FakeHandler | None = None,
        responses: Sequence[LLMCompletion | BaseException] = (),
        budget_limiter: BudgetLimiter | None = None,
    ) -> None:
        self._model = model
        self._handler = handler
        self._responses = list(responses)
        self._budget = budget_limiter
        self._requests: list[RecordedLLMRequest] = []

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def requests(self) -> tuple[RecordedLLMRequest, ...]:
        return tuple(self._requests)

    async def complete(
        self,
        messages: Sequence[dict[str, str]],
        *,
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        if self._budget is not None:
            total_chars = sum(len(m.get("content", "")) for m in messages)
            reservation = await self._budget.acquire(max(64, total_chars // 4 + 256))
        else:
            reservation = None

        self._requests.append(
            RecordedLLMRequest(
                messages=tuple(dict(m) for m in messages),
                json_schema=json_schema,
            )
        )

        outcome: LLMCompletion | BaseException
        if self._handler is not None:
            outcome = self._handler(messages, json_schema)
        elif self._responses:
            outcome = self._responses.pop(0)
        else:
            raise LLMResponseError("FakeLLMClient exhausted configured responses.")

        if isinstance(outcome, BaseException):
            raise outcome

        if reservation is not None and self._budget is not None:
            await self._budget.record_actual_tokens(reservation, outcome.tokens_used)
        return outcome
