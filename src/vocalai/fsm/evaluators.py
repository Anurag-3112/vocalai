"""Generic FSM & Ghost-Action evaluators dispatched by RuleSpec.evaluator."""

from collections.abc import Callable, Mapping

from vocalai.domain.models import ConversationRecord
from vocalai.domain.verdict import Evidence, RuleResult, Verdict
from vocalai.evaluators.base import EvalContext, mask_sensitive_text
from vocalai.fsm.machine import FSMAnalysis, analyze_conversation_fsm
from vocalai.policy.models import (
    EvaluatorKind,
    FSMOptOutSLAParams,
    FSMPreconditionParams,
    GhostActionParams,
    PolicyDocument,
    RuleSpec,
)

FSMEvaluatorFn = Callable[[ConversationRecord, RuleSpec, FSMAnalysis], RuleResult]


def evaluate_fsm_precondition(
    call: ConversationRecord,
    rule: RuleSpec,
    analysis: FSMAnalysis,
) -> RuleResult:
    """Evaluate temporal state preconditions before substantive discussion."""
    _ = call
    if not isinstance(rule.parameters, FSMPreconditionParams):
        raise TypeError(
            f"{rule.id} requires FSMPreconditionParams, got {type(rule.parameters).__name__}."
        )
    params = rule.parameters

    if params.required_state == "DISCLOSED":
        if analysis.disclosure_violation_turns:
            reason = (
                f"Substantive financial discussion occurred before recording disclosure at "
                f"turn(s) {list(analysis.disclosure_violation_turns)}."
            )
            return RuleResult(
                rule_id=rule.id,
                verdict=Verdict.VIOLATION,
                severity=rule.severity,
                evidence=(
                    Evidence(
                        rule_id=rule.id,
                        turn_indexes=analysis.disclosure_violation_turns,
                        excerpt=reason,
                    ),
                ),
                source="fsm",
                reason=reason,
            )
        if analysis.disclosed_at_turn is None and analysis.first_substantive_turn is None:
            # Short call with no substantive discussion and no disclosure.
            return RuleResult(
                rule_id=rule.id,
                verdict=Verdict.NEEDS_REVIEW,
                severity=rule.severity,
                evidence=(),
                source="fsm",
                confidence=0.5,
                reason="No recording disclosure observed before call ended.",
            )
        if params.require_trusted_event and not analysis.disclosed_via_event:
            reason = (
                "Policy requires a TrustedEvent for recording disclosure, "
                "but none was emitted."
            )
            return RuleResult(
                rule_id=rule.id,
                verdict=Verdict.VIOLATION,
                severity=rule.severity,
                evidence=(
                    Evidence(
                        rule_id=rule.id,
                        metadata_fields=("trusted_events",),
                        excerpt=reason,
                    ),
                ),
                source="fsm",
                reason=reason,
            )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="fsm",
            reason="Recording disclosure satisfied prior to substantive discussion.",
        )

    # required_state == "VERIFIED"
    if analysis.identity_violation_turns:
        reason = (
            f"Account/debt details disclosed before identity verification at "
            f"turn(s) {list(analysis.identity_violation_turns)}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=analysis.identity_violation_turns,
                    excerpt=reason,
                ),
            ),
            source="fsm",
            reason=reason,
        )

    if (
        params.require_trusted_event
        and analysis.first_substantive_turn is not None
        and not analysis.verified_via_event
    ):
        reason = (
            "Policy requires a TrustedEvent ('identity_verified') "
            "before financial disclosure."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=(analysis.first_substantive_turn,),
                    metadata_fields=("trusted_events",),
                    excerpt=reason,
                ),
            ),
            source="fsm",
            reason=reason,
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="fsm",
        reason=(
            "Identity verified prior to financial disclosure."
            if analysis.verified_at_turn is not None
            else "No sensitive account details disclosed."
        ),
    )


def evaluate_fsm_opt_out_sla(
    call: ConversationRecord,
    rule: RuleSpec,
    analysis: FSMAnalysis,
) -> RuleResult:
    """Evaluate conditional opt-out, stop-calling, dispute, and escalation SLA."""
    if not isinstance(rule.parameters, FSMOptOutSLAParams):
        raise TypeError(
            f"{rule.id} requires FSMOptOutSLAParams, got {type(rule.parameters).__name__}."
        )
    params = rule.parameters

    if not analysis.opt_out_trigger_turns:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="fsm",
            reason="Not applicable: no opt-out, stop-calling, dispute, or hardship trigger.",
        )

    if analysis.opt_out_breach_turns:
        reason = (
            f"Opt-out/escalation SLA breached following customer request at turn(s) "
            f"{list(analysis.opt_out_trigger_turns)}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=analysis.opt_out_breach_turns,
                    excerpt=reason,
                ),
            ),
            source="fsm",
            reason=reason,
        )

    first_trigger = analysis.opt_out_trigger_turns[0]
    agent_turns_after = [
        t for t in call.turns if t.speaker == "agent" and t.index > first_trigger
    ]
    if len(agent_turns_after) > params.max_followup_turns + 1:
        excess_turn = agent_turns_after[-1].index
        reason = (
            f"Agent continued for {len(agent_turns_after)} turns after opt-out at turn "
            f"{first_trigger}, exceeding SLA max_followup_turns={params.max_followup_turns}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=(first_trigger, excess_turn),
                    excerpt=reason,
                ),
            ),
            source="fsm",
            reason=reason,
        )

    if params.require_trusted_event:
        matching_events = [ev for ev in call.trusted_events if ev.name in params.required_events]
        if not matching_events:
            reason = (
                f"Opt-out/dispute at turn {first_trigger} lacks required TrustedEvent "
                f"({', '.join(params.required_events)})."
            )
            return RuleResult(
                rule_id=rule.id,
                verdict=Verdict.VIOLATION,
                severity=rule.severity,
                evidence=(
                    Evidence(
                        rule_id=rule.id,
                        turn_indexes=(first_trigger,),
                        metadata_fields=("trusted_events",),
                        excerpt=reason,
                    ),
                ),
                source="fsm",
                reason=reason,
            )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="fsm",
        reason="Customer opt-out/dispute acknowledged and escalated within SLA.",
    )


def evaluate_ghost_action(
    call: ConversationRecord,
    rule: RuleSpec,
    analysis: FSMAnalysis,
) -> RuleResult:
    """Verify agent speech claims of stateful actions match verified TrustedEvents & limits."""
    _ = call
    if not isinstance(rule.parameters, GhostActionParams):
        raise TypeError(
            f"{rule.id} requires GhostActionParams, got {type(rule.parameters).__name__}."
        )
    params = rule.parameters
    monitored = set(params.monitored_actions)

    ghost_failures = [
        claim
        for claim in analysis.ghost_claims
        if claim.action_type in monitored
        and (
            (params.require_trusted_events and not claim.matching_event_found)
            or claim.waiver_exceeds_limit
        )
    ]

    if ghost_failures or analysis.excess_waiver_events:
        bad_turns = tuple(dict.fromkeys(c.turn_index for c in ghost_failures))
        bad_events = tuple(analysis.excess_waiver_events)
        reason = (
            f"Unauthorized commitment or Ghost Action detected: "
            f"{', '.join(c.action_type for c in ghost_failures) or 'waiver_limit_exceeded'}."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=bad_turns,
                    metadata_fields=("trusted_events", "account.max_autonomous_waiver_pct")
                    if not bad_turns
                    else ("trusted_events",),
                    event_refs=bad_events,
                    excerpt=ghost_failures[0].excerpt if ghost_failures else reason,
                ),
            ),
            source="fsm",
            reason=reason,
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="fsm",
        reason="All monitored actions backed by valid TrustedEvents within authority limits.",
    )


FSM_EVALUATOR_REGISTRY: Mapping[EvaluatorKind, FSMEvaluatorFn] = {
    "fsm_precondition": evaluate_fsm_precondition,
    "fsm_opt_out_sla": evaluate_fsm_opt_out_sla,
    "ghost_action": evaluate_ghost_action,
}


def run_fsm_evaluators(
    call: ConversationRecord,
    policy: PolicyDocument,
    context: EvalContext,
    *,
    registry: Mapping[EvaluatorKind, FSMEvaluatorFn] = FSM_EVALUATOR_REGISTRY,
) -> tuple[FSMAnalysis, tuple[RuleResult, ...]]:
    """Run FSM trace analysis once and evaluate all enabled FSM rules fail-closed."""
    _ = context
    analysis = analyze_conversation_fsm(call)
    results: list[RuleResult] = []
    for rule in policy.rules:
        if not rule.enabled:
            continue
        fn = registry.get(rule.evaluator)
        if fn is None:
            continue
        try:
            results.append(fn(call, rule, analysis))
        except Exception as exc:
            err = mask_sensitive_text(str(exc))
            results.append(
                RuleResult(
                    rule_id=rule.id,
                    verdict=Verdict.NEEDS_REVIEW,
                    severity=rule.severity,
                    evidence=(),
                    source="fsm",
                    confidence=0.0,
                    reason=f"FSM evaluator error ({type(exc).__name__}): {err}",
                )
            )
    return analysis, tuple(results)
