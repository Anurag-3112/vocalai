"""Frozen domain models for conversation transcripts, trusted events, and validation."""

import hashlib
import json
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

MAX_TURNS = 2_000
MAX_TRANSCRIPT_CHARS = 200_000


class Turn(BaseModel):
    """A single speaker turn in a conversation transcript (untrusted speech evidence)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int = Field(ge=0)
    speaker: Literal["agent", "customer"]
    text: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    asr_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_timing(self) -> "Turn":
        if self.end_ms < self.start_ms:
            raise ValueError("Turn end_ms must be >= start_ms.")
        return self


class TrustedEvent(BaseModel):
    """Authoritative system/tool event emitted by the voice-agent orchestration runtime."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    turn_index: int | None = Field(default=None, ge=0)
    timestamp_ms: int | None = Field(default=None, ge=0)
    provenance: Literal["system_verified", "gateway_signed"] = "system_verified"
    details: dict[str, str | int | float | bool | None] = Field(default_factory=dict)


class AccountContext(BaseModel):
    """Authoritative account facts used to ground financial claims."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outstanding_amount: Decimal
    currency: str = Field(default="INR", min_length=1)
    due_date: date
    legal_action_initiated: bool = False
    max_autonomous_waiver_pct: Decimal = Decimal("0.00")
    grievance_officer_name: str = Field(min_length=1)
    grievance_officer_contact: str = Field(min_length=1)

    @field_validator("outstanding_amount", "max_autonomous_waiver_pct")
    @classmethod
    def _validate_non_negative_decimal(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("Decimal field must be finite.")
        if value < Decimal("0"):
            raise ValueError("Decimal field must be non-negative.")
        return value


class ConversationRecord(BaseModel):
    """Complete input record for auditing an autonomous AI voice-agent call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    customer_ref: str = Field(min_length=1)
    agent_version: str = Field(min_length=1)
    scenario: str = Field(default="loan_servicing", min_length=1)
    direction: Literal["outbound", "inbound"]
    started_at: datetime
    ended_at: datetime
    customer_timezone: str = Field(min_length=1)
    off_hours_consent: bool
    do_not_call_active: bool
    consent_revoked: bool = False
    turns: tuple[Turn, ...]
    trusted_events: tuple[TrustedEvent, ...] = ()
    account: AccountContext

    @field_validator("started_at", "ended_at")
    @classmethod
    def _require_timezone_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Datetime must be timezone-aware.")
        return value

    @field_validator("customer_timezone")
    @classmethod
    def _validate_iana_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {value!r}") from exc
        return value

    @model_validator(mode="after")
    def _validate_call_structure(self) -> "ConversationRecord":
        if self.ended_at < self.started_at:
            raise ValueError("Call ended_at must be >= started_at.")

        if len(self.turns) > MAX_TURNS:
            raise ValueError(f"Transcript exceeds maximum turns ({MAX_TURNS}).")

        total_chars = sum(len(turn.text) for turn in self.turns)
        if total_chars > MAX_TRANSCRIPT_CHARS:
            raise ValueError(f"Transcript exceeds maximum characters ({MAX_TRANSCRIPT_CHARS}).")

        for expected_idx, turn in enumerate(self.turns):
            if turn.index != expected_idx:
                raise ValueError(
                    f"Turn indexes must be contiguous starting at 0; "
                    f"expected {expected_idx}, got {turn.index}."
                )

        turn_count = len(self.turns)
        for ev in self.trusted_events:
            if ev.turn_index is not None and ev.turn_index >= turn_count:
                raise ValueError(
                    f"TrustedEvent {ev.event_id!r} references out-of-range turn_index "
                    f"{ev.turn_index} (turn count={turn_count})."
                )

        return self


class RejectedRecord(BaseModel):
    """Represents an invalid input record rejected at schema boundary (never dropped)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str | None = None
    raw_index: int | None = None
    reason: str = Field(min_length=1)


def parse_conversation_record(
    payload: Mapping[str, object],
    *,
    raw_index: int | None = None,
) -> ConversationRecord | RejectedRecord:
    """Validate a raw mapping into ConversationRecord, returning RejectedRecord on failure."""
    try:
        return ConversationRecord.model_validate(payload)
    except ValidationError as exc:
        raw_call_id = payload.get("call_id")
        call_id = raw_call_id if isinstance(raw_call_id, str) and raw_call_id else None
        return RejectedRecord(
            call_id=call_id,
            raw_index=raw_index,
            reason=str(exc),
        )


def compute_call_hash(call: ConversationRecord) -> str:
    """Compute a single canonical SHA-256 hash of a ConversationRecord."""
    canonical = json.dumps(
        call.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(canonical).hexdigest()}"
