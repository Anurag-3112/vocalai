"""Evaluation, capacity sizing, and benchmarking suite for VocalAi."""

from vocalai.eval.capacity import CapacityEstimate, CapacityInputs, calculate_capacity
from vocalai.eval.metrics import (
    RuleEvalMetrics,
    SplitEvalReport,
    WilsonInterval,
    evaluate_split_metrics,
    wilson_interval,
)
from vocalai.eval.runner import EvalRunReport, run_evaluation

__all__ = [
    "CapacityEstimate",
    "CapacityInputs",
    "EvalRunReport",
    "RuleEvalMetrics",
    "SplitEvalReport",
    "WilsonInterval",
    "calculate_capacity",
    "evaluate_split_metrics",
    "run_evaluation",
    "wilson_interval",
]
