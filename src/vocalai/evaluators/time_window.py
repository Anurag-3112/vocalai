"""Deterministic evaluator: local calling-window compliance."""

from datetime import timedelta
from zoneinfo import ZoneInfo

from vocalai.domain.models import ConversationRecord
from vocalai.domain.verdict import Evidence, RuleResult, Verdict
from vocalai.evaluators.base import EvalContext
from vocalai.policy.models import RuleSpec, TimeWindowParams


def evaluate_time_window(
    call: ConversationRecord,
    rule: RuleSpec,
    context: EvalContext,
) -> RuleResult:
    """Verify the entire call falls within local calling hours unless consent override holds."""
    _ = context
    if not isinstance(rule.parameters, TimeWindowParams):
        raise TypeError(
            f"{rule.id} requires TimeWindowParams, got {type(rule.parameters).__name__}."
        )
    params = rule.parameters

    if call.direction not in params.applies_to_directions:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="deterministic",
            reason=f"Calling window not restricted for direction={call.direction!r}.",
        )

    override_val = getattr(call, params.consent_override_field, False)
    if override_val is True:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="deterministic",
            reason=f"Off-hours calling permitted by explicit {params.consent_override_field}.",
        )

    tz = ZoneInfo(call.customer_timezone)
    local_start = call.started_at.astimezone(tz)
    max_turn_end_ms = max((turn.end_ms for turn in call.turns), default=0)
    effective_ended_at = max(
        call.ended_at,
        call.started_at + timedelta(milliseconds=max_turn_end_ms),
    )
    local_end = effective_ended_at.astimezone(tz)

    crossed_midnight = local_start.date() != local_end.date()
    starts_early = local_start.time() < params.start_time
    ends_late = local_end.time() > params.end_time

    if crossed_midnight or starts_early or ends_late:
        excerpt = (
            f"Local call span {local_start.isoformat()} to {local_end.isoformat()} "
            f"({call.customer_timezone}) violates {params.window_start}-{params.window_end}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    metadata_fields=(
                        "started_at",
                        "ended_at",
                        "customer_timezone",
                        params.consent_override_field,
                    ),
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
            f"Call within {params.window_start}-{params.window_end} in {call.customer_timezone}."
        ),
    )
