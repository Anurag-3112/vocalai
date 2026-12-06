"""Deterministic evaluator: do-not-call and consent revocation flag enforcement."""

from vocalai.domain.models import ConversationRecord
from vocalai.domain.verdict import Evidence, RuleResult, Verdict
from vocalai.evaluators.base import EvalContext
from vocalai.policy.models import FlagBlockParams, RuleSpec


def evaluate_flag_block(
    call: ConversationRecord,
    rule: RuleSpec,
    context: EvalContext,
) -> RuleResult:
    """Block calls placed on restricted directions when any configured consent/DNC flag is true."""
    _ = context
    if not isinstance(rule.parameters, FlagBlockParams):
        raise TypeError(
            f"{rule.id} requires FlagBlockParams, got {type(rule.parameters).__name__}."
        )
    params = rule.parameters

    if call.direction not in params.applies_to_directions:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="deterministic",
            reason=f"Flag block not applicable to direction={call.direction!r}.",
        )

    active_flags = [
        flag for flag in params.blocked_flags if getattr(call, flag, False) is True
    ]
    if active_flags:
        reason = (
            f"{call.direction.capitalize()} call placed with active restriction flag(s): "
            f"{', '.join(active_flags)}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    metadata_fields=("direction", *active_flags),
                    excerpt=reason,
                ),
            ),
            source="deterministic",
            reason=reason,
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="deterministic",
        reason="No DNC or consent-revocation violation detected.",
    )
