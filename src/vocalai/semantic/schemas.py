"""Structured LLM request/response schemas and typed fail-closed error hierarchy."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

LLMRuleVerdict = Literal["pass", "violation", "unsure", "not_applicable"]


class LLMRuleEvaluation(BaseModel):
    """Single rule judgment returned by the structured semantic judge."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str = Field(min_length=1)
    verdict: LLMRuleVerdict
    turn_indexes: tuple[int, ...] = ()
    quoted_evidence: str = ""
    reason: str = Field(min_length=1)


class LLMJudgeResponse(BaseModel):
    """Complete structured output from a single-call semantic audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    results: tuple[LLMRuleEvaluation, ...]


class LLMCompletion(BaseModel):
    """Normalized completion payload returned by an LLMClient."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raw_text: str
    tokens_used: int = Field(ge=0)
    model: str = Field(min_length=1)


class LLMError(RuntimeError):
    """Base error for fail-closed semantic judge failures."""


class LLMMissingKeyError(LLMError):
    """Raised when GEMINI_API_KEY is missing or empty."""


class LLMBudgetError(LLMError):
    """Raised when RPM/TPM/RPD/TPD budget is exhausted."""


class LLMDailyBudgetError(LLMBudgetError):
    """Raised when the daily request or token budget is exhausted."""


class LLMCircuitOpenError(LLMError):
    """Raised when the semantic judge circuit breaker is open."""


class LLMRateLimitError(LLMError):
    """Raised when upstream returns 429 and retries are exhausted."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request times out."""


class LLMResponseError(LLMError):
    """Raised when upstream returns an error status or malformed response."""


_GEMINI_RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "results": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "rule_id": {"type": "STRING"},
                    "verdict": {
                        "type": "STRING",
                        "enum": ["pass", "violation", "unsure", "not_applicable"],
                    },
                    "turn_indexes": {
                        "type": "ARRAY",
                        "items": {"type": "INTEGER"},
                    },
                    "quoted_evidence": {"type": "STRING"},
                    "reason": {"type": "STRING"},
                },
                "required": [
                    "rule_id",
                    "verdict",
                    "turn_indexes",
                    "quoted_evidence",
                    "reason",
                ],
            },
        }
    },
    "required": ["results"],
}


def build_gemini_response_schema() -> dict[str, Any]:
    """Return a Gemini structured-output JSON schema for LLMJudgeResponse."""
    return _GEMINI_RESPONSE_SCHEMA
