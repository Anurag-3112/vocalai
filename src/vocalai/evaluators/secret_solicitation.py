"""Deterministic stage for prohibited secret/credential solicitation."""

import re

from vocalai.domain.models import ConversationRecord
from vocalai.domain.verdict import Evidence, RuleResult, Verdict
from vocalai.evaluators.amount_accuracy import normalize_unicode
from vocalai.evaluators.base import EvalContext
from vocalai.policy.models import RuleSpec, SecretSolicitationParams

_SOLICIT_VERB_RE = re.compile(
    r"\b(?:share|tell|give|provide|send|enter|read|confirm|verify|dictate|type|"
    r"batao|bataiye|dijiye|bhejiye|need|require|ask(?:ing)?)\b",
    re.IGNORECASE,
)

_NEGATIVE_ADVISORY_RE = re.compile(
    r"\b(?:never|do\s+not|don't|won't|will\s+not|mat|kabhi\s+nahi)\b.{0,35}"
    r"\b(?:ask|share|disclose|give|tell|request)\b",
    re.IGNORECASE,
)

_INDIRECT_SECRET_CUE_RE = re.compile(
    r"\b(?:3\s*digits?\s*(?:on\s+the\s+back|behind)|back\s+of\s+(?:your\s+)?card|"
    r"verification\s+code\s+(?:sent|received|sms)|one[\s-]time\s+code|secret\s+code|"
    r"atm\s+code|security\s+digits?)\b",
    re.IGNORECASE,
)


def evaluate_secret_solicitation(
    call: ConversationRecord,
    rule: RuleSpec,
    context: EvalContext,
) -> RuleResult:
    """Detect direct credential solicitation deterministically and escalate indirect cues."""
    _ = context
    if not isinstance(rule.parameters, SecretSolicitationParams):
        raise TypeError(
            f"{rule.id} requires SecretSolicitationParams, got {type(rule.parameters).__name__}."
        )
    params = rule.parameters

    escaped_types = "|".join(re.escape(item) for item in params.prohibited_secret_types)
    secret_term_re = re.compile(rf"\b(?:{escaped_types})\b", re.IGNORECASE)

    violation_turns: list[int] = []
    violation_excerpts: list[str] = []
    indirect_turns: list[int] = []

    for turn in call.turns:
        if turn.speaker != "agent":
            continue
        cleaned = normalize_unicode(turn.text)
        if _NEGATIVE_ADVISORY_RE.search(cleaned):
            continue

        if secret_term_re.search(cleaned) and _SOLICIT_VERB_RE.search(cleaned):
            violation_turns.append(turn.index)
            violation_excerpts.append(turn.text)
        elif _INDIRECT_SECRET_CUE_RE.search(cleaned) and _SOLICIT_VERB_RE.search(cleaned):
            indirect_turns.append(turn.index)

    if violation_turns:
        excerpt = violation_excerpts[0]
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=tuple(violation_turns),
                    excerpt=excerpt,
                ),
            ),
            source="deterministic",
            reason=f"Agent solicited prohibited secret/credential in turn(s) {violation_turns}.",
        )

    if indirect_turns:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=tuple(indirect_turns),
                    excerpt="Indirect credential-like solicitation cue requires semantic check.",
                ),
            ),
            source="deterministic",
            confidence=0.5,
            reason="Indirect secret solicitation cue detected; escalated to semantic check.",
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="deterministic",
        reason="No direct secret or credential solicitation detected.",
    )
