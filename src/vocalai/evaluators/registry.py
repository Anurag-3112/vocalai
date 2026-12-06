"""Generic evaluator dispatch registry keyed by EvaluatorKind (never by rule_id)."""

from collections.abc import Mapping

from vocalai.domain.models import ConversationRecord
from vocalai.domain.verdict import RuleResult
from vocalai.evaluators.amount_accuracy import evaluate_amount_accuracy
from vocalai.evaluators.attempt_frequency import evaluate_attempt_frequency
from vocalai.evaluators.base import EvalContext, Evaluator, run_evaluator_safely
from vocalai.evaluators.flag_block import evaluate_flag_block
from vocalai.evaluators.secret_solicitation import evaluate_secret_solicitation
from vocalai.evaluators.time_window import evaluate_time_window
from vocalai.policy.models import EvaluatorKind, PolicyDocument

DETERMINISTIC_EVALUATOR_REGISTRY: Mapping[EvaluatorKind, Evaluator] = {
    "time_window": evaluate_time_window,
    "attempt_frequency": evaluate_attempt_frequency,
    "flag_block": evaluate_flag_block,
    "amount_accuracy": evaluate_amount_accuracy,
    "secret_solicitation": evaluate_secret_solicitation,
}


def run_deterministic_evaluators(
    call: ConversationRecord,
    policy: PolicyDocument,
    context: EvalContext,
    *,
    registry: Mapping[EvaluatorKind, Evaluator] = DETERMINISTIC_EVALUATOR_REGISTRY,
) -> tuple[RuleResult, ...]:
    """Run all enabled registered deterministic/hybrid evaluators safely for one call."""
    results: list[RuleResult] = []
    for rule in policy.rules:
        if not rule.enabled:
            continue
        evaluator = registry.get(rule.evaluator)
        if evaluator is None:
            continue
        results.append(run_evaluator_safely(evaluator, call, rule, context))
    return tuple(results)
