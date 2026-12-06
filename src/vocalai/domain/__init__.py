"""Frozen domain models for VocalAi conversations, trusted events, and verdicts."""

from vocalai.domain.models import (
    MAX_TRANSCRIPT_CHARS,
    MAX_TURNS,
    AccountContext,
    ConversationRecord,
    RejectedRecord,
    TrustedEvent,
    Turn,
    compute_call_hash,
    parse_conversation_record,
)
from vocalai.domain.verdict import (
    AuditResult,
    EvalSource,
    Evidence,
    FSMTrace,
    RuleResult,
    RuleSeverity,
    StateTransition,
    TemporalViolation,
    Verdict,
    aggregate,
)

__all__ = [
    "MAX_TRANSCRIPT_CHARS",
    "MAX_TURNS",
    "AccountContext",
    "AuditResult",
    "ConversationRecord",
    "EvalSource",
    "Evidence",
    "FSMTrace",
    "RejectedRecord",
    "RuleResult",
    "RuleSeverity",
    "StateTransition",
    "TemporalViolation",
    "TrustedEvent",
    "Turn",
    "Verdict",
    "aggregate",
    "compute_call_hash",
    "parse_conversation_record",
]
