"""Fail-closed semantic judge orchestration combining local baseline and optional Gemini."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from vocalai.domain.models import ConversationRecord, Turn
from vocalai.domain.verdict import Evidence, RuleResult, Verdict
from vocalai.evaluators.base import mask_sensitive_text
from vocalai.policy.models import RuleSpec
from vocalai.semantic.cache import LLMCache, compute_cache_key
from vocalai.semantic.client import LLMClient
from vocalai.semantic.local_baseline import evaluate_local_semantic_baseline
from vocalai.semantic.prompt import PROMPT_VERSION, build_judge_messages
from vocalai.semantic.schemas import (
    LLMDailyBudgetError,
    LLMError,
    LLMJudgeResponse,
    LLMMissingKeyError,
    LLMRuleEvaluation,
    build_gemini_response_schema,
)

logger = logging.getLogger("vocalai.semantic.judge")


@dataclass(frozen=True, slots=True)
class SemanticJudgeOutcome:
    """Outcome of semantic evaluation across requested rules for one conversation."""

    rule_results: tuple[RuleResult, ...]
    tokens_used: int
    cache_hit: bool
    is_retryable: bool = False
    daily_budget_exhausted: bool = False


def _normalize_for_quote_match(text: str) -> str:
    return " ".join(text.split()).lower()


def _evidence_matches_turns(
    quoted_evidence: str,
    turn_indexes: tuple[int, ...],
    turns: tuple[Turn, ...],
) -> bool:
    normalized_quote = _normalize_for_quote_match(quoted_evidence)
    if not normalized_quote:
        return False
    for idx in turn_indexes:
        if 0 <= idx < len(turns):
            normalized_turn = _normalize_for_quote_match(turns[idx].text)
            if normalized_quote in normalized_turn:
                return True
    return False


def _fallback_with_local_baseline(
    call: ConversationRecord,
    rules: Sequence[RuleSpec],
    reason: str,
) -> tuple[RuleResult, ...]:
    """Run local baseline first; fail closed to NEEDS_REVIEW for anything not proven violated."""
    out: list[RuleResult] = []
    for rule in rules:
        local = evaluate_local_semantic_baseline(call, rule)
        if local is not None:
            out.append(local)
        else:
            out.append(
                RuleResult(
                    rule_id=rule.id,
                    verdict=Verdict.NEEDS_REVIEW,
                    severity=rule.severity,
                    evidence=(),
                    source="semantic_local",
                    confidence=0.0,
                    reason=reason,
                )
            )
    return tuple(out)


def _verify_single_rule_output(
    rule: RuleSpec,
    matches: list[LLMRuleEvaluation],
    call: ConversationRecord,
) -> RuleResult:
    if not matches:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="semantic_llm",
            confidence=0.0,
            reason=f"LLM output omitted required rule {rule.id}.",
        )
    if len(matches) > 1:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="semantic_llm",
            confidence=0.0,
            reason=f"LLM output included duplicate entries for rule {rule.id}.",
        )

    item = matches[0]
    for idx in item.turn_indexes:
        if idx < 0 or idx >= len(call.turns):
            return RuleResult(
                rule_id=rule.id,
                verdict=Verdict.NEEDS_REVIEW,
                severity=rule.severity,
                evidence=(),
                source="semantic_llm",
                confidence=0.0,
                reason=f"LLM cited out-of-range turn index {idx}.",
            )

    if item.verdict == "unsure":
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="semantic_llm",
            confidence=0.5,
            reason=item.reason,
        )

    if item.verdict == "not_applicable":
        if rule.conditional:
            return RuleResult(
                rule_id=rule.id,
                verdict=Verdict.PASS,
                severity=rule.severity,
                evidence=(),
                source="semantic_llm",
                reason=f"Not applicable (conditional rule): {item.reason}",
            )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="semantic_llm",
            confidence=0.0,
            reason=f"LLM returned not_applicable for non-conditional rule {rule.id}.",
        )

    if item.verdict == "pass":
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.PASS,
            severity=rule.severity,
            evidence=(),
            source="semantic_llm",
            reason=item.reason,
        )

    # item.verdict == "violation"
    if not item.turn_indexes or not _evidence_matches_turns(
        item.quoted_evidence,
        item.turn_indexes,
        call.turns,
    ):
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(),
            source="semantic_llm",
            confidence=0.0,
            reason=(
                "LLM violation did not cite valid turn_indexes with matching quoted_evidence."
            ),
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.VIOLATION,
        severity=rule.severity,
        evidence=(
            Evidence(
                rule_id=rule.id,
                turn_indexes=item.turn_indexes,
                excerpt=item.quoted_evidence,
            ),
        ),
        source="semantic_llm",
        reason=item.reason,
    )


def verify_llm_response(
    response: LLMJudgeResponse,
    rules: Sequence[RuleSpec],
    call: ConversationRecord,
) -> tuple[RuleResult, ...]:
    """Verify a parsed LLMJudgeResponse against the call and policy rules."""
    grouped: dict[str, list[LLMRuleEvaluation]] = {}
    for entry in response.results:
        grouped.setdefault(entry.rule_id, []).append(entry)

    verified: list[RuleResult] = []
    for rule in rules:
        llm_res = _verify_single_rule_output(rule, grouped.get(rule.id, []), call)
        local_res = evaluate_local_semantic_baseline(call, rule)
        if (
            local_res is not None
            and local_res.verdict == Verdict.VIOLATION
            and llm_res.verdict != Verdict.VIOLATION
        ):
            # Local deterministic safety violation cannot be downgraded by semantic judge.
            verified.append(local_res)
        else:
            verified.append(llm_res)
    return tuple(verified)


async def evaluate_semantic_rules(
    call: ConversationRecord,
    rules: Sequence[RuleSpec],
    *,
    policy_version: str,
    policy_hash: str,
    input_hash: str,
    client: LLMClient | None,
    cache: LLMCache | None = None,
    prompt_version: str = PROMPT_VERSION,
) -> SemanticJudgeOutcome:
    """Evaluate semantic/escalated rules via optional LLM with fail-closed local fallback."""
    if not rules:
        return SemanticJudgeOutcome(rule_results=(), tokens_used=0, cache_hit=False)

    if client is None:
        logger.debug(
            "No LLM client configured; local baseline + fail-closed NEEDS_REVIEW for %d rules.",
            len(rules),
        )
        return SemanticJudgeOutcome(
            rule_results=_fallback_with_local_baseline(
                call,
                rules,
                "External semantic LLM unconfigured; fail-closed review.",
            ),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
        )

    cache_key = compute_cache_key(
        input_hash=input_hash,
        policy_version=policy_version,
        policy_hash=policy_hash,
        model=client.model_name,
        prompt_version=prompt_version,
    )
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return SemanticJudgeOutcome(
                rule_results=verify_llm_response(cached, rules, call),
                tokens_used=0,
                cache_hit=True,
            )

    messages = build_judge_messages(call, rules)
    json_schema = build_gemini_response_schema()

    try:
        completion = await client.complete(messages, json_schema=json_schema)
    except LLMDailyBudgetError:
        return SemanticJudgeOutcome(
            rule_results=_fallback_with_local_baseline(
                call,
                rules,
                "Daily LLM budget exhausted; safe to retry after quota reset.",
            ),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
            daily_budget_exhausted=True,
        )
    except LLMMissingKeyError:
        return SemanticJudgeOutcome(
            rule_results=_fallback_with_local_baseline(
                call,
                rules,
                "GEMINI_API_KEY missing; fail-closed review.",
            ),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
        )
    except LLMError as exc:
        logger.warning(
            "Semantic evaluation failed for call_id=%s: %s",
            mask_sensitive_text(call.call_id),
            mask_sensitive_text(str(exc)),
        )
        return SemanticJudgeOutcome(
            rule_results=_fallback_with_local_baseline(
                call,
                rules,
                f"LLM failure: {mask_sensitive_text(str(exc))}",
            ),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
        )
    except Exception as exc:
        logger.exception(
            "Unexpected error during semantic evaluation for call_id=%s",
            mask_sensitive_text(call.call_id),
        )
        return SemanticJudgeOutcome(
            rule_results=_fallback_with_local_baseline(
                call,
                rules,
                f"Unexpected LLM error ({type(exc).__name__}).",
            ),
            tokens_used=0,
            cache_hit=False,
            is_retryable=True,
        )

    try:
        parsed = LLMJudgeResponse.model_validate_json(completion.raw_text)
    except (ValidationError, ValueError) as exc:
        logger.warning(
            "Malformed structured output from LLM for call_id=%s: %s",
            mask_sensitive_text(call.call_id),
            type(exc).__name__,
        )
        return SemanticJudgeOutcome(
            rule_results=_fallback_with_local_baseline(
                call,
                rules,
                f"Malformed LLM structured output ({type(exc).__name__}).",
            ),
            tokens_used=completion.tokens_used,
            cache_hit=False,
            is_retryable=True,
        )

    if cache is not None:
        cache.put(cache_key, parsed)

    return SemanticJudgeOutcome(
        rule_results=verify_llm_response(parsed, rules, call),
        tokens_used=completion.tokens_used,
        cache_hit=False,
    )
