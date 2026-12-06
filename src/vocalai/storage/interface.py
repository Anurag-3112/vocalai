"""Storage interfaces and immutable record types for VocalAi audit persistence."""

from collections.abc import Iterable
from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from vocalai.domain.models import RejectedRecord
from vocalai.domain.verdict import AuditResult
from vocalai.evaluators.base import AttemptRecord


class AuditLookupKey(BaseModel):
    """Composite idempotency key for invariant I5."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    input_hash: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    model: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)


class StoredAuditRecord(BaseModel):
    """Persisted audit record paired with retryability and revision metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: AuditLookupKey
    is_retryable: bool
    revision: int = Field(ge=1)
    result: AuditResult


class AuditLogVerification(BaseModel):
    """Result of verifying the SHA-256 hash-chained audit_log."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    valid: bool
    total_entries: int = Field(ge=0)
    head_hash: str
    error: str | None = None


class AuditStorage(Protocol):
    """Persistence contract for idempotent audits, attempts, rejections, and audit_log."""

    def get_audit(self, key: AuditLookupKey) -> StoredAuditRecord | None:
        ...

    def get_results_by_call_id(
        self,
        call_id: str,
        *,
        input_hash: str | None = None,
    ) -> tuple[StoredAuditRecord, ...]:
        ...

    def get_history(self, key: AuditLookupKey) -> tuple[StoredAuditRecord, ...]:
        ...

    def save_audit(
        self,
        key: AuditLookupKey,
        result: AuditResult,
        *,
        is_retryable: bool,
        recorded_at: datetime,
    ) -> StoredAuditRecord:
        ...

    def record_attempts(self, attempts: Iterable[AttemptRecord]) -> None:
        ...

    def list_attempts(self, customer_refs: Iterable[str]) -> tuple[AttemptRecord, ...]:
        ...

    def record_rejected(
        self,
        batch_id: str,
        rejected: RejectedRecord,
        *,
        recorded_at: datetime,
    ) -> None:
        ...

    def list_active_audits(self) -> tuple[StoredAuditRecord, ...]:
        ...

    def list_rejected(self, batch_id: str | None = None) -> tuple[RejectedRecord, ...]:
        ...

    def get_verdict_counts(self) -> dict[str, int]:
        ...

    def list_review_audits(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[StoredAuditRecord, ...]:
        ...

    def verify_audit_log(self) -> AuditLogVerification:
        ...

    def close(self) -> None:
        ...
