"""Pydantic request and response schemas for the VocalAi FastAPI service."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from vocalai.domain.models import AccountContext, RejectedRecord, TrustedEvent
from vocalai.domain.verdict import AuditResult, RuleResult, Verdict

LiveDecision = Literal["allow", "block", "escalate"]


class BatchAuditRequest(BaseModel):
    """Request payload for POST /audit/batch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: list[dict[str, object]]
    batch_id: str | None = None


class CallResultLookupResponse(BaseModel):
    """Response payload for GET /results/{call_id}."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str
    revision: int = Field(ge=1)
    is_retryable: bool
    total_matches: int = Field(default=1, ge=1)
    result: AuditResult
    variants: tuple[AuditResult, ...] = ()


class ReviewQueueResponse(BaseModel):
    """Response payload for GET /review-queue."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    count: int = Field(ge=0)
    items: tuple[dict[str, object], ...]


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ok", "degraded"]
    policy_id: str
    policy_version: str
    policy_hash: str
    audit_log_valid: bool
    total_audit_log_entries: int = Field(ge=0)


class CreateSessionRequest(BaseModel):
    """Request payload for POST /sessions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str | None = Field(default=None, min_length=1)
    call_id: str = Field(min_length=1)
    customer_ref: str = Field(min_length=1)
    agent_version: str = Field(min_length=1)
    scenario: str = Field(default="loan_servicing", min_length=1)
    direction: Literal["outbound", "inbound"]
    started_at: datetime
    customer_timezone: str = Field(min_length=1)
    off_hours_consent: bool
    do_not_call_active: bool
    consent_revoked: bool = False
    account: AccountContext

    @field_validator("started_at")
    @classmethod
    def _require_tz(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("started_at must be timezone-aware.")
        return value


class CreateSessionResponse(BaseModel):
    """Response payload for POST /sessions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    call_id: str
    status: Literal["active", "closed"]
    decision: LiveDecision
    reasons: tuple[str, ...] = ()


class TurnSubmissionRequest(BaseModel):
    """Request payload for POST /sessions/{id}/turns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    speaker: Literal["agent", "customer"]
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    asr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    trusted_events: tuple[TrustedEvent, ...] = ()


class TurnDecisionResponse(BaseModel):
    """Response payload for POST /sessions/{id}/turns."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    turn_index: int = Field(ge=0)
    decision: LiveDecision
    verdict: Verdict
    duplicate: bool = False
    reasons: tuple[str, ...] = ()
    rule_results: tuple[RuleResult, ...] = ()


class CloseSessionResponse(BaseModel):
    """Response payload for POST /sessions/{id}/close."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    call_id: str
    status: Literal["closed"]
    audit_result: AuditResult


class AuditRejectionDetail(BaseModel):
    """Error payload returned when a single call audit is rejected."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rejected: RejectedRecord
