"""Shared evaluator protocols, attempt history repository, and fail-closed runner."""

import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from vocalai.domain.models import ConversationRecord, compute_call_hash
from vocalai.domain.verdict import FSMTrace, RuleResult, Verdict
from vocalai.policy.models import RuleSpec

logger = logging.getLogger("vocalai.evaluators")

_DIGIT_SEQUENCE_RE = re.compile(r"\b\d{6,18}\b")


def mask_sensitive_text(text: str) -> str:
    """Mask long numeric identifiers (phone/account/card numbers) before logging."""

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        return f"{'*' * (len(raw) - 4)}{raw[-4:]}"

    return _DIGIT_SEQUENCE_RE.sub(_replace, text)


@dataclass(frozen=True, slots=True)
class AttemptRecord:
    """Minimal immutable attempt metadata used by contact-frequency checks."""

    call_id: str
    customer_ref: str
    started_at: datetime
    input_hash: str = ""


class AttemptHistoryRepository(Protocol):
    """Read-only repository providing call attempt history for a customer."""

    def list_attempts(self, customer_ref: str) -> Sequence[AttemptRecord]:
        """Return known call attempts for the given customer_ref."""
        ...


class InMemoryAttemptRepository:
    """Deterministic in-memory AttemptHistoryRepository for batches and tests."""

    def __init__(self, attempts: Iterable[AttemptRecord] = ()) -> None:
        by_customer: dict[str, dict[tuple[str, str, str], AttemptRecord]] = {}
        for attempt in attempts:
            bucket = by_customer.setdefault(attempt.customer_ref, {})
            key = (attempt.call_id, attempt.started_at.isoformat(), attempt.input_hash)
            bucket[key] = attempt
        self._by_customer: dict[str, tuple[AttemptRecord, ...]] = {
            customer_ref: tuple(bucket.values())
            for customer_ref, bucket in by_customer.items()
        }

    @classmethod
    def from_calls(
        cls,
        calls: Iterable[ConversationRecord],
        prior_attempts: Iterable[AttemptRecord] = (),
    ) -> "InMemoryAttemptRepository":
        """Preload history from prior attempts plus a whole input batch."""
        combined: list[AttemptRecord] = list(prior_attempts)
        for call in calls:
            combined.append(
                AttemptRecord(
                    call_id=call.call_id,
                    customer_ref=call.customer_ref,
                    started_at=call.started_at,
                    input_hash=compute_call_hash(call),
                )
            )
        return cls(combined)

    def list_attempts(self, customer_ref: str) -> Sequence[AttemptRecord]:
        """Return preloaded attempts for customer_ref."""
        return self._by_customer.get(customer_ref, ())


@dataclass(frozen=True, slots=True)
class EvalContext:
    """Injected read-only dependencies for deterministic and FSM evaluation."""

    attempt_repo: AttemptHistoryRepository = field(default_factory=InMemoryAttemptRepository)
    fsm_trace: FSMTrace | None = None


class Evaluator(Protocol):
    """Protocol implemented by deterministic and FSM rule evaluators."""

    def __call__(
        self,
        call: ConversationRecord,
        rule: RuleSpec,
        context: EvalContext,
        /,
    ) -> RuleResult:
        """Evaluate a rule against a single conversation and return a RuleResult."""
        ...


def run_evaluator_safely(
    evaluator: Evaluator,
    call: ConversationRecord,
    rule: RuleSpec,
    context: EvalContext,
) -> RuleResult:
    """Execute an evaluator and convert any unexpected exception into NEEDS_REVIEW (I1)."""
    try:
        return evaluator(call, rule, context)
    except Exception as exc:
        masked_err = mask_sensitive_text(str(exc))
        logger.exception(
            "Evaluator %s failed for rule=%s call_id=%s: %s: %s",
            rule.evaluator,
            rule.id,
            mask_sensitive_text(call.call_id),
            type(exc).__name__,
            masked_err,
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="deterministic",
            confidence=0.0,
            reason=f"Evaluator execution error ({type(exc).__name__}): {masked_err or 'error'}",
        )
