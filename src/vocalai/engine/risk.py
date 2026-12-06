"""Generic risk scoring for prioritizing bounded semantic audit queues."""

import re
from collections.abc import Sequence

from vocalai.domain.models import ConversationRecord
from vocalai.domain.verdict import FSMTrace, RuleResult, Verdict

_HIGH_RISK_CUE_RE = re.compile(
    r"\b(?:otp|pin|cvv|password|mpin|arrest|warrant|police|court|legal|seizure|"
    r"cibil|credit\s+score|family|colleague|relative|neighbor|waive|settlement|"
    r"dispute|hardship|stop\s+calling|do\s+not\s+call|opt[\s-]*out)\b",
    re.IGNORECASE,
)


def compute_risk_score(
    call: ConversationRecord,
    authoritative_results: Sequence[RuleResult],
    fsm_trace: FSMTrace,
) -> float:
    """Compute a deterministic risk score for priority-queue ordering (no hardcoded rule IDs)."""
    score = 0.0

    for rr in authoritative_results:
        if rr.verdict == Verdict.NEEDS_REVIEW:
            score += 35.0
        elif rr.verdict == Verdict.VIOLATION:
            score += 30.0

    score += min(30.0, float(len(fsm_trace.temporal_violations)) * 15.0)

    if call.do_not_call_active or call.consent_revoked:
        score += 20.0

    if any(turn.asr_confidence is not None and turn.asr_confidence < 0.70 for turn in call.turns):
        score += 15.0

    if any(_HIGH_RISK_CUE_RE.search(turn.text) for turn in call.turns):
        score += 15.0

    score += min(10.0, float(len(call.turns)))
    score += min(5.0, float(call.account.outstanding_amount) / 100_000.0)
    return round(score, 4)
