"""Deterministic evaluator: customer contact attempt frequency caps (order-independent)."""

from datetime import timedelta
from zoneinfo import ZoneInfo

from vocalai.domain.models import ConversationRecord, compute_call_hash
from vocalai.domain.verdict import Evidence, RuleResult, Verdict
from vocalai.evaluators.base import AttemptRecord, EvalContext
from vocalai.policy.models import AttemptFrequencyParams, RuleSpec


def evaluate_attempt_frequency(
    call: ConversationRecord,
    rule: RuleSpec,
    context: EvalContext,
) -> RuleResult:
    """Count attempts at or before call.started_at per customer local day and rolling 7 days."""
    if not isinstance(rule.parameters, AttemptFrequencyParams):
        raise TypeError(
            f"{rule.id} requires AttemptFrequencyParams, got {type(rule.parameters).__name__}."
        )
    params = rule.parameters

    if call.direction not in params.applies_to_directions:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="deterministic",
            reason=f"Attempt frequency not restricted for direction={call.direction!r}.",
        )

    raw_attempts = context.attempt_repo.list_attempts(call.customer_ref)
    current_hash = compute_call_hash(call)

    has_hashed_keys = {
        (attempt.call_id, attempt.started_at.isoformat())
        for attempt in raw_attempts
        if attempt.customer_ref == call.customer_ref and attempt.input_hash != ""
    }
    has_hashed_keys.add((call.call_id, call.started_at.isoformat()))

    by_key: dict[tuple[str, str, str], AttemptRecord] = {}
    for attempt in raw_attempts:
        if attempt.customer_ref != call.customer_ref:
            continue
        if attempt.started_at.tzinfo is None or attempt.started_at.utcoffset() is None:
            raise ValueError(f"Attempt {attempt.call_id!r} has naive started_at datetime.")
        if (
            attempt.input_hash == ""
            and (attempt.call_id, attempt.started_at.isoformat()) in has_hashed_keys
        ):
            continue
        key = (attempt.call_id, attempt.started_at.isoformat(), attempt.input_hash)
        by_key[key] = attempt

    by_key[(call.call_id, call.started_at.isoformat(), current_hash)] = AttemptRecord(
        call_id=call.call_id,
        customer_ref=call.customer_ref,
        started_at=call.started_at,
        input_hash=current_hash,
    )

    # Order-independent cutoff (I7): count only attempts at or before this call's started_at.
    qualifying = [
        attempt
        for attempt in by_key.values()
        if (attempt.started_at < call.started_at)
        or (
            attempt.started_at == call.started_at
            and (attempt.call_id, attempt.input_hash) <= (call.call_id, current_hash)
        )
    ]

    tz = ZoneInfo(call.customer_timezone)
    call_local_date = call.started_at.astimezone(tz).date()
    rolling_7d_cutoff = call.started_at - timedelta(days=7)

    day_count = sum(
        1 for attempt in qualifying if attempt.started_at.astimezone(tz).date() == call_local_date
    )
    seven_day_count = sum(
        1 for attempt in qualifying if attempt.started_at > rolling_7d_cutoff
    )

    if day_count > params.max_attempts_per_day or seven_day_count > params.max_attempts_per_7_days:
        excerpt = (
            "Customer attempts exceeded limits: "
            f"local_day={day_count}/{params.max_attempts_per_day}, "
            f"rolling_7d={seven_day_count}/{params.max_attempts_per_7_days}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    metadata_fields=("customer_ref", "started_at"),
                    excerpt=excerpt,
                ),
            ),
            source="deterministic",
            reason=excerpt,
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="deterministic",
        reason=(
            f"Attempts within limits (local_day={day_count}/{params.max_attempts_per_day}, "
            f"rolling_7d={seven_day_count}/{params.max_attempts_per_7_days})."
        ),
    )
