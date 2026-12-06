"""Deterministic stage for financial figure accuracy with Unicode & compound Indian parsing."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from vocalai.domain.models import ConversationRecord
from vocalai.domain.verdict import Evidence, RuleResult, Verdict
from vocalai.evaluators.base import EvalContext
from vocalai.policy.models import AmountAccuracyParams, RuleSpec

_SCALE_MULTIPLIERS: dict[str, Decimal] = {
    "k": Decimal("1000"),
    "thousand": Decimal("1000"),
    "lac": Decimal("100000"),
    "lacs": Decimal("100000"),
    "lakh": Decimal("100000"),
    "lakhs": Decimal("100000"),
    "crore": Decimal("10000000"),
    "crores": Decimal("10000000"),
}

_SCALE_RANK: dict[str, int] = {
    "crore": 3,
    "crores": 3,
    "lakh": 2,
    "lakhs": 2,
    "lac": 2,
    "lacs": 2,
    "thousand": 1,
    "k": 1,
}

_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_SLASH_DATE_RE = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_PERCENT_RE = re.compile(r"\b\d+(?:\.\d+)?%")

_PREFIX_DASH_AMOUNT_RE = re.compile(
    r"(?:₹|\brs\.?|\binr|\$)\s*[-–—−]+\s*\d",
    re.IGNORECASE,
)

# Compound scale expressions such as "₹1 lakh 50 thousand" or "2 crore 5 lakh".
_COMPOUND_SCALE_RE = re.compile(
    r"(?:₹\s*|\brs\.?\s*|\binr\s*)?"
    r"(\d[\d,]*(?:\.\d+)?)\s*(crores?|lakhs?|lacs?)"
    r"(?:\s+(?:and\s+)?(\d[\d,]*(?:\.\d+)?)\s*(lakhs?|lacs?|thousands?|k))"
    r"(?:\s+(?:and\s+)?(\d[\d,]*(?:\.\d+)?)\s*(thousands?|k))?\b",
    re.IGNORECASE,
)

_PREFIX_AMOUNT_RE = re.compile(
    r"(?:₹\s*|\brs\.?\s*|\binr\s*|\$\s*)(\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(lakh|lakhs|lac|lacs|crore|crores|thousand|k))?\b",
    re.IGNORECASE,
)

_SUFFIX_AMOUNT_RE = re.compile(
    r"\b(\d[\d,]*(?:\.\d+)?)\s*"
    r"(lakh|lakhs|lac|lacs|crore|crores|thousand|rupees|rupaye|inr|dollars)\b",
    re.IGNORECASE,
)

_SHORTHAND_K_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\s*k\b", re.IGNORECASE)
_BARE_NUMBER_RE = re.compile(r"\b(\d[\d,]*(?:\.\d+)?)\b")
_TIME_OR_COUNT_UNIT_FOLLOW_RE = re.compile(
    r"^\s*(?:day|days|week|weeks|month|months|year|years|hour|hours|"
    r"minute|minutes|second|seconds|time|times|attempt|attempts)\b",
    re.IGNORECASE,
)

_DEBT_CONTEXT_RE = re.compile(
    r"\b(?:owe|owed|owes|due|overdue|outstanding|balance|payable|"
    r"amount|pending|rashi|baaki|karz|loan|emi|installment)\b",
    re.IGNORECASE,
)

_UNCLEAR_QUALIFIER_RE = re.compile(
    r"\b(?:minimum|partial|part|settlement|waiver|discount|rebate|"
    r"penalty|late\s+fee|fee|interest|installment|emi|monthly|"
    r"per\s+month|approx|approximately|around|roughly|almost|about|"
    r"plus|additional|extra|twice|double|another|each|tranche|split)\b",
    re.IGNORECASE,
)

_NUMBER_WORD = (
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"ek|do|teen|chaar|paanch|chhah|saat|aath|nau|das|bees|tees|chalis|pachaas|dedh|dhai)"
)
_WORD_AMOUNT_WITH_UNIT_RE = re.compile(
    rf"\b{_NUMBER_WORD}(?:\s+(?:and|point|{_NUMBER_WORD}|hundred|thousand|sau|hazaar|hazar))*"
    r"\s+(?:hundred|thousand|lakh|lakhs|crore|crores|rupees|rupaye|inr|sau|hazaar|hazar)\b",
    re.IGNORECASE,
)
_BARE_SCALE_WORD_RE = re.compile(
    r"(?<!\d\s)\b(?:lakh|lakhs|lac|lacs|crore|crores)\b",
    re.IGNORECASE,
)

_CONFUSABLES_TRANS = str.maketrans(
    {
        "\u0410": "A",
        "\u0412": "B",
        "\u0415": "E",
        "\u041a": "K",
        "\u041c": "M",
        "\u041d": "H",
        "\u041e": "O",
        "\u0420": "P",
        "\u0421": "C",
        "\u0422": "T",
        "\u0425": "X",
        "\u0405": "S",
        "\u0406": "I",
        "\u0430": "a",
        "\u0435": "e",
        "\u0456": "i",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0445": "x",
        "\u0455": "s",
        "\u2212": "-",
        "\u2010": "-",
        "\u2011": "-",
        "\u2013": "-",
        "\u2014": "-",
    }
)
_BLANK_FILLERS = frozenset({"\u2800", "\u3164", "\uffa0", "\u115f", "\u1160"})


@dataclass(frozen=True, slots=True)
class ParsedTurnAmounts:
    """Amounts and uncertainty cues extracted from a single agent turn."""

    amounts: tuple[Decimal, ...]
    has_uncertain_signal: bool
    uncertain_reason: str


def normalize_unicode(text: str) -> str:
    """Decompose NFKD, strip format/combining marks, fold homoglyphs, and NFKC."""
    decomposed = unicodedata.normalize("NFKD", text)
    chars: list[str] = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn", "Me"):
            continue
        if cat == "Zs" or ch in _BLANK_FILLERS:
            chars.append(" ")
        else:
            chars.append(ch)
    cleaned = unicodedata.normalize("NFKC", "".join(chars))
    return cleaned.translate(_CONFUSABLES_TRANS)


def _sanitize_for_amount_scan(text: str) -> str:
    normalized = normalize_unicode(text)
    cleaned = _ISO_DATE_RE.sub(" <DATE> ", normalized)
    cleaned = _SLASH_DATE_RE.sub(" <DATE> ", cleaned)
    cleaned = _TIME_RE.sub(" <TIME> ", cleaned)
    cleaned = _PERCENT_RE.sub(" <PCT> ", cleaned)
    return cleaned


def _parse_numeric_decimal(digits_str: str, scale_word: str | None) -> Decimal | None:
    normalized = digits_str.replace(",", "")
    try:
        base = Decimal(normalized)
    except InvalidOperation:
        return None
    if not base.is_finite():
        return None
    if scale_word:
        multiplier = _SCALE_MULTIPLIERS.get(scale_word.lower())
        if multiplier is None:
            return None
        return base * multiplier
    return base


def _overlaps(span: tuple[int, int], consumed: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(not (end <= cs or start >= ce) for cs, ce in consumed)


def extract_turn_amounts(
    text: str,
    *,
    call_has_debt_context: bool = False,
) -> ParsedTurnAmounts:
    """Extract unambiguous digit/Indian-scale/compound amounts and detect uncertain phrasing."""
    sanitized = _sanitize_for_amount_scan(text)

    if _PREFIX_DASH_AMOUNT_RE.search(sanitized):
        return ParsedTurnAmounts(
            amounts=(),
            has_uncertain_signal=True,
            uncertain_reason="Hyphenated or negative currency expression requires review.",
        )

    consumed_spans: list[tuple[int, int]] = []
    extracted: list[Decimal] = []

    for match in _COMPOUND_SCALE_RE.finditer(sanitized):
        pairs: list[tuple[str, str]] = [(match.group(1), match.group(2))]
        if match.group(3) and match.group(4):
            pairs.append((match.group(3), match.group(4)))
        if match.group(5) and match.group(6):
            pairs.append((match.group(5), match.group(6)))

        ranks = [_SCALE_RANK.get(unit.lower(), 0) for _, unit in pairs]
        if ranks == sorted(ranks, reverse=True) and len(set(ranks)) == len(ranks):
            parts = [_parse_numeric_decimal(num, unit) for num, unit in pairs]
            if all(p is not None for p in parts):
                total = sum((p for p in parts if p is not None), Decimal("0"))
                extracted.append(total)
                consumed_spans.append(match.span())

    for match in _PREFIX_AMOUNT_RE.finditer(sanitized):
        if _overlaps(match.span(), consumed_spans):
            continue
        val = _parse_numeric_decimal(match.group(1), match.group(2))
        if val is not None:
            extracted.append(val)
            consumed_spans.append(match.span())

    for match in _SUFFIX_AMOUNT_RE.finditer(sanitized):
        if _overlaps(match.span(), consumed_spans):
            continue
        scale_or_currency = match.group(2).lower()
        scale = scale_or_currency if scale_or_currency in _SCALE_MULTIPLIERS else None
        val = _parse_numeric_decimal(match.group(1), scale)
        if val is not None:
            extracted.append(val)
            consumed_spans.append(match.span())

    if _WORD_AMOUNT_WITH_UNIT_RE.search(sanitized):
        return ParsedTurnAmounts(
            amounts=tuple(extracted),
            has_uncertain_signal=True,
            uncertain_reason="Amount expressed in words requires semantic verification.",
        )

    for scale_match in _BARE_SCALE_WORD_RE.finditer(sanitized):
        s_start, s_end = scale_match.span()
        if not any(cs <= s_start and s_end <= ce for cs, ce in consumed_spans):
            return ParsedTurnAmounts(
                amounts=tuple(extracted),
                has_uncertain_signal=True,
                uncertain_reason="Non-digit lakh/crore expression requires semantic verification.",
            )

    has_debt_context = _DEBT_CONTEXT_RE.search(sanitized) is not None
    has_unclear_qualifier = _UNCLEAR_QUALIFIER_RE.search(sanitized) is not None

    for k_match in _SHORTHAND_K_RE.finditer(sanitized):
        if not _overlaps(k_match.span(), consumed_spans):
            return ParsedTurnAmounts(
                amounts=tuple(extracted),
                has_uncertain_signal=True,
                uncertain_reason="Shorthand amount expression requires semantic verification.",
            )

    for bare_match in _BARE_NUMBER_RE.finditer(sanitized):
        if _overlaps(bare_match.span(), consumed_spans):
            continue
        trailing = sanitized[bare_match.end() :]
        if _TIME_OR_COUNT_UNIT_FOLLOW_RE.search(trailing):
            continue
        if has_debt_context or call_has_debt_context or extracted:
            return ParsedTurnAmounts(
                amounts=tuple(extracted),
                has_uncertain_signal=True,
                uncertain_reason="Unmarked numeric figure in debt context requires review.",
            )

    if extracted and has_unclear_qualifier:
        return ParsedTurnAmounts(
            amounts=tuple(extracted),
            has_uncertain_signal=True,
            uncertain_reason="Qualified or partial payment amount requires semantic verification.",
        )

    if len(extracted) > 1:
        return ParsedTurnAmounts(
            amounts=tuple(extracted),
            has_uncertain_signal=True,
            uncertain_reason="Multiple amount mentions in one turn require semantic verification.",
        )

    return ParsedTurnAmounts(
        amounts=tuple(extracted),
        has_uncertain_signal=False,
        uncertain_reason="",
    )


def evaluate_amount_accuracy(
    call: ConversationRecord,
    rule: RuleSpec,
    context: EvalContext,
) -> RuleResult:
    """Deterministic stage for verifying agent-stated amounts against account.outstanding_amount."""
    _ = context
    if not isinstance(rule.parameters, AmountAccuracyParams):
        raise TypeError(
            f"{rule.id} requires AmountAccuracyParams, got {type(rule.parameters).__name__}."
        )
    params = rule.parameters

    expected_amount = call.account.outstanding_amount
    tolerance = params.tolerance

    mismatch_turns: list[int] = []
    mismatch_values: list[str] = []
    uncertain_turns: list[int] = []
    uncertain_reasons: list[str] = []
    matched_count = 0

    agent_turns = [turn for turn in call.turns if turn.speaker == "agent"]
    call_has_debt_context = any(
        _DEBT_CONTEXT_RE.search(_sanitize_for_amount_scan(turn.text)) is not None
        or _PREFIX_AMOUNT_RE.search(_sanitize_for_amount_scan(turn.text)) is not None
        or _SUFFIX_AMOUNT_RE.search(_sanitize_for_amount_scan(turn.text)) is not None
        or _COMPOUND_SCALE_RE.search(_sanitize_for_amount_scan(turn.text)) is not None
        for turn in agent_turns
    )

    for turn in agent_turns:
        parsed = extract_turn_amounts(
            turn.text,
            call_has_debt_context=call_has_debt_context,
        )
        low_asr = (
            turn.asr_confidence is not None
            and turn.asr_confidence < params.min_asr_confidence
            and (parsed.amounts or parsed.has_uncertain_signal)
        )
        if low_asr:
            uncertain_turns.append(turn.index)
            uncertain_reasons.append(
                f"Low ASR confidence ({turn.asr_confidence:.2f} < {params.min_asr_confidence:.2f}) "
                "on financial figure turn requires review."
            )
            continue

        if parsed.has_uncertain_signal:
            uncertain_turns.append(turn.index)
            uncertain_reasons.append(parsed.uncertain_reason)
            continue

        for stated in parsed.amounts:
            if abs(stated - expected_amount) > tolerance:
                mismatch_turns.append(turn.index)
                mismatch_values.append(str(stated))
            else:
                matched_count += 1

    if mismatch_turns:
        excerpt = (
            f"Agent stated amount(s) {', '.join(mismatch_values)} differing from "
            f"account.outstanding_amount={expected_amount} (tolerance={tolerance})."
        )
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.VIOLATION,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=tuple(dict.fromkeys(mismatch_turns)),
                    metadata_fields=("account.outstanding_amount",),
                    excerpt=excerpt,
                ),
            ),
            source="deterministic",
            reason=excerpt,
        )

    if uncertain_turns:
        reason = uncertain_reasons[0]
        return RuleResult(
            rule_id=rule.id,
            verdict=Verdict.NEEDS_REVIEW,
            severity=rule.severity,
            evidence=(
                Evidence(
                    rule_id=rule.id,
                    turn_indexes=tuple(dict.fromkeys(uncertain_turns)),
                    metadata_fields=("account.outstanding_amount",),
                    excerpt=reason,
                ),
            ),
            source="deterministic",
            confidence=0.5,
            reason=reason,
        )

    return RuleResult(
        rule_id=rule.id,
        verdict=Verdict.PASS,
        severity=rule.severity,
        evidence=(),
        source="deterministic",
        reason=(
            f"Verified {matched_count} stated amount(s) matched account.outstanding_amount."
            if matched_count > 0
            else "No owed amount claimed by agent."
        ),
    )
