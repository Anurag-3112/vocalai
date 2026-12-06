"""Semantic evaluation layer (local baseline + optional Gemini structured judge)."""

from vocalai.semantic.cache import InMemoryLLMCache, LLMCache, compute_cache_key
from vocalai.semantic.client import FakeLLMClient, GeminiClient, LLMClient, RecordedLLMRequest
from vocalai.semantic.clock import Clock, FakeClock, SystemClock
from vocalai.semantic.judge import (
    SemanticJudgeOutcome,
    evaluate_semantic_rules,
    verify_llm_response,
)
from vocalai.semantic.limiter import BudgetConfig, BudgetLimiter, CircuitBreaker
from vocalai.semantic.local_baseline import evaluate_local_semantic_baseline
from vocalai.semantic.prompt import (
    DATA_END_DELIMITER,
    DATA_START_DELIMITER,
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_judge_messages,
    escape_untrusted_json,
)
from vocalai.semantic.schemas import (
    LLMBudgetError,
    LLMCircuitOpenError,
    LLMCompletion,
    LLMDailyBudgetError,
    LLMError,
    LLMJudgeResponse,
    LLMMissingKeyError,
    LLMRateLimitError,
    LLMResponseError,
    LLMRuleEvaluation,
    LLMTimeoutError,
    build_gemini_response_schema,
)

__all__ = [
    "BudgetConfig",
    "BudgetLimiter",
    "CircuitBreaker",
    "Clock",
    "DATA_END_DELIMITER",
    "DATA_START_DELIMITER",
    "FakeClock",
    "FakeLLMClient",
    "GeminiClient",
    "InMemoryLLMCache",
    "LLMBudgetError",
    "LLMCache",
    "LLMCircuitOpenError",
    "LLMClient",
    "LLMCompletion",
    "LLMDailyBudgetError",
    "LLMError",
    "LLMJudgeResponse",
    "LLMMissingKeyError",
    "LLMRateLimitError",
    "LLMResponseError",
    "LLMRuleEvaluation",
    "LLMTimeoutError",
    "PROMPT_VERSION",
    "RecordedLLMRequest",
    "SYSTEM_PROMPT",
    "SemanticJudgeOutcome",
    "SystemClock",
    "build_gemini_response_schema",
    "build_judge_messages",
    "compute_cache_key",
    "escape_untrusted_json",
    "evaluate_local_semantic_baseline",
    "evaluate_semantic_rules",
    "verify_llm_response",
]
