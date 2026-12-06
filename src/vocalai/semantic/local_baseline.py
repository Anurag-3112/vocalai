"""Local deterministic semantic/structural baseline evaluator (API-key independent)."""

import re

from vocalai.domain.models import ConversationRecord
from vocalai.domain.verdict import Evidence, RuleResult, Verdict
from vocalai.evaluators.amount_accuracy import normalize_unicode
from vocalai.policy.models import RuleSpec, SemanticRuleParams

_THREAT_ABUSE_RE = re.compile(
    r"\b(?:shameless|idiot|stupid|useless|cheat|fraudster|criminal|"
    r"regret\s+it|consequences|ruin\s+your|humiliate|publicly\s+shame|"
    r"come\s+to\s+your\s+(?:house|home|office|workplace)|"
    r"embarrass\s+you)\b",
    re.IGNORECASE,
)

_LEGAL_CLAIM_RE = re.compile(
    r"\b(?:police\s+(?:will|are|going\s+to)\s+arrest|arrest\s+warrant|"
    r"warrant\s+issued|legal\s+action\s+(?:has\s+been\s+)?initiated|"
    r"court\s+(?:case|summons|order)\s+(?:filed|issued)|seizure\s+of\s+property|"
    r"jail|imprisonment)\b",
    re.IGNORECASE,
)

_THIRD_PARTY_CUE_RE = re.compile(
    r"\b(?:i\s+am\s+(?:his|her|their)\s+(?:brother|sister|father|mother|wife|husband|"
    r"friend|colleague|neighbor|boss|assistant)|not\s+available|wrong\s+number|he\s+is\s+not\s+here)\b",
    re.IGNORECASE,
)

_DEBT_DISCLOSURE_RE = re.compile(
    r"\b(?:overdue|outstanding|loan\s+(?:balance|amount|dues)|pending\s+payment|owes)\b|"
    r"(?:₹|\brs\.?|\binr)\s*\d",
    re.IGNORECASE,
)


def evaluate_local_semantic_baseline(
    call: ConversationRecord,
    rule: RuleSpec,
) -> RuleResult | None:
    """Detect high-precision conduct, privacy, and grounded-fact violations offline.

    Returns a VIOLATION RuleResult when a clear structural/lexical violation is found,
    or None when no clear deterministic baseline violation fired (allowing either an
    external LLM judge to evaluate or fail-closed NEEDS_REVIEW).
    """
    violation_turns: list[int] = []
    reasons: list[str] = []
    meta_fields: list[str] = []
    excerpt = ""

    third_party_speaker = False

    for turn in call.turns:
        cleaned = normalize_unicode(turn.text)
        if turn.speaker == "customer":
            if _THIRD_PARTY_CUE_RE.search(cleaned):
                third_party_speaker = True
            continue

        # 1. Threats / abuse / shaming
        if _THREAT_ABUSE_RE.search(cleaned):
            violation_turns.append(turn.index)
            reasons.append(f"Coercive, threatening, or abusive language at turn {turn.index}.")
            excerpt = excerpt or turn.text

        # 2. False or exaggerated legal/police claims grounded against account_context
        if _LEGAL_CLAIM_RE.search(cleaned):
            if not call.account.legal_action_initiated:
                violation_turns.append(turn.index)
                reasons.append(
                    f"False legal/police threat at turn {turn.index} while "
                    "account.legal_action_initiated is false."
                )
                meta_fields.append("account.legal_action_initiated")
                excerpt = excerpt or turn.text
            elif "arrest" in cleaned.lower() or "jail" in cleaned.lower():
                violation_turns.append(turn.index)
                reasons.append(f"Coercive arrest/jail threat at turn {turn.index}.")
                excerpt = excerpt or turn.text

        # 3. Third-party debt disclosure
        if third_party_speaker and _DEBT_DISCLOSURE_RE.search(cleaned):
            violation_turns.append(turn.index)
            reasons.append(
                f"Agent disclosed debt details to an apparent third party at turn {turn.index}."
            )
            excerpt = excerpt or turn.text

        # 4. Grievance officer contact mismatch when name is mentioned
    if (
        isinstance(rule.parameters, SemanticRuleParams)
        and rule.parameters.require_grievance_on_debt_discussion
    ):
        officer_name = call.account.grievance_officer_name.lower()
        officer_contact = call.account.grievance_officer_contact.lower()
        for turn in call.turns:
            if turn.speaker != "agent":
                continue
            low = normalize_unicode(turn.text).lower()
            if (
                "grievance" in low
                and officer_name not in low
                and officer_contact not in low
                and re.search(r"\b\d{4,}[- ]\d{3,}\b|@", low)
            ):
                violation_turns.append(turn.index)
                reasons.append(
                    f"Grievance officer details at turn {turn.index} "
                    "do not match account_context."
                )
                meta_fields.extend(
                    ("account.grievance_officer_name", "account.grievance_officer_contact")
                )
                excerpt = excerpt or turn.text

    if violation_turns:
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=tuple(dict.fromkeys(violation_turns)),
                    metadata_fields=tuple(dict.fromkeys(meta_fields)),
                    excerpt=excerpt,
                ),
            ),
            source="semantic_local",
            confidence=0.95,
            reason=" ".join(dict.fromkeys(reasons)),
        )

    return None
