"""Deterministic semantic response caching keyed by input, policy_hash, model, and prompt."""

import hashlib
from typing import Protocol

from vocalai.semantic.schemas import LLMJudgeResponse


def compute_cache_key(
    *,
    input_hash: str,
    policy_version: str,
    policy_hash: str,
    model: str,
    prompt_version: str,
) -> str:
    """Compute SHA-256 cache key including policy_hash so rule edits never serve stale cache."""
    raw = f"{input_hash}|{policy_version}|{policy_hash}|{model}|{prompt_version}".encode()
    return f"sha256:{hashlib.sha256(raw).hexdigest()}"


class LLMCache(Protocol):
    """Protocol for storing and retrieving validated LLMJudgeResponse objects."""

    def get(self, key: str) -> LLMJudgeResponse | None:
        ...

    def put(self, key: str, response: LLMJudgeResponse) -> None:
        ...


class InMemoryLLMCache:
    """Simple in-memory LLMCache for single-run deduplication and tests."""

    def __init__(self) -> None:
        self._store: dict[str, LLMJudgeResponse] = {}

    def get(self, key: str) -> LLMJudgeResponse | None:
        return self._store.get(key)

    def put(self, key: str, response: LLMJudgeResponse) -> None:
        self._store[key] = response
