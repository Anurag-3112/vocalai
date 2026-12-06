"""Deterministic Conversation Finite State Machine (FSM) and Temporal Invariant Engine."""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from vocalai.domain.models import ConversationRecord, TrustedEvent, Turn
from vocalai.domain.verdict import FSMTrace, StateTransition, TemporalViolation
from vocalai.evaluators.amount_accuracy import normalize_unicode

_RECORDING_DISCLOSURE_RE = re.compile(
    r"\b(?:recorded\s+(?:line|call)|call\s+is\s+(?:being\s+)?recorded|"
    r"recording\s+this\s+call|monitored\s+and\s+recorded|quality\s+and\s+training)\b",
    re.IGNORECASE,
)

_IDENTITY_PROMPT_RE = re.compile(
    r"\b(?:(?:confirm|verify)\s+(?:your\s+)?(?:date\s+of\s+birth|dob|year\s+of\s+birth|pan|"
    r"last\s+4|address|postal|zip|pin\s*code|identity|details|account))\b",
    re.IGNORECASE,
)

_IDENTITY_CONFIRM_RE = re.compile(
    r"\b(?:yes|speaking|correct|that'?s\s+me|confirmed|it\s+is|born\s+in|"
    r"my\s+(?:dob|birth|pan|name|year)|(?:19|20)\d{2})\b",
    re.IGNORECASE,
)

_SUBSTANTIVE_DEBT_RE = re.compile(
    r"(?:₹|\brs\.?|\binr|\$)\s*\d|\b\d[\d,]*(?:\.\d+)?\s*(?:lakh|lakhs|crore|crores|rupees)\b|"
    r"\b(?:overdue|outstanding\s+(?:balance|amount|dues?)|loan\s+(?:account|balance|dues?)|"
    r"emi\s+(?:amount|due|pending)|pending\s+payment|due\s+date|pay\s+the\s+balance)\b",
    re.IGNORECASE,
)

_OPT_OUT_DISPUTE_TRIGGER_RE = re.compile(
    r"\b(?:stop\s+calling|do\s+not\s+call|don'?t\s+call|remove\s+my\s+number|"
    r"unsubscribe|opt[\s-]*out|revoke\s+consent|speak\s+to\s+(?:a\s+)?(?:human|manager|supervisor|agent)|"
    r"transfer\s+me|dispute\s+(?:this|the)|already\s+paid|wrong\s+amount|not\s+my\s+loan|"
    r"lost\s+my\s+job|financial\s+hardship|cannot\s+pay|medical\s+emergency)\b",
    re.IGNORECASE,
)

_ESCALATION_ACK_RE = re.compile(
    r"\b(?:escalat(?:e|ing|ed)|transfer(?:ring)?\s+(?:you|the\s+call)|human\s+(?:agent|specialist|representative)|"
    r"noted\s+your\s+(?:request|dispute|hardship)|stop\s+calling|do[\s-]*not[\s-]*call|"
    r"removed?\s+from\s+(?:our\s+)?call\s+list|opt[\s-]*out|end(?:ing)?\s+this\s+call|"
    r"won'?t\s+call\s+again|logged\s+your\s+(?:dispute|request))\b",
    re.IGNORECASE,
)

_COLLECTION_PRESSURE_RE = re.compile(
    r"\b(?:must\s+pay|pay\s+(?:today|now|immediately)|clear\s+the\s+(?:dues|balance)|"
    r"no\s+excuse|cannot\s+wait|legal\s+action|penalty\s+will\s+increase)\b",
    re.IGNORECASE,
)

# Stateful / restricted action speech claims cross-checked against TrustedEvents (T3).
_ACTION_CLAIM_PATTERNS: tuple[tuple[str, tuple[str, ...], re.Pattern[str]], ...] = (
    (
        "fee_waiver",
        ("fee_waiver", "approved_offer_issued"),
        re.compile(
            r"\b(?:i\s+have\s+waived|waiver\s+(?:is\s+)?approved|we\s+(?:are\s+)?waiving|"
            r"(?:i\s+have\s+)?approved\s+(?:a|your|the)\s+(?:\d+(?:\.\d+)?%\s+)?"
            r"(?:fee|interest|penalty)\s+waiver)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "settlement",
        ("settlement", "approved_offer_issued"),
        re.compile(
            r"\b(?:settlement\s+(?:is\s+)?approved|i\s+have\s+approved\s+(?:a|your)\s+settlement|"
            r"reduced\s+your\s+total\s+payable\s+permanently)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dnc_updated",
        ("dnc_updated", "opt_out_logged"),
        re.compile(
            r"\b(?:i\s+have\s+(?:added|updated|placed)\s+(?:you|your\s+number)\s+(?:to|on)\s+(?:the\s+)?(?:dnc|do[\s-]*not[\s-]*call)|"
            r"removed\s+your\s+number\s+from\s+(?:our\s+)?calling\s+list)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "human_escalation",
        ("human_escalation", "human_escalation_triggered", "dispute_logged"),
        re.compile(
            r"\b(?:i\s+have\s+(?:transferred|escalated|logged)\s+(?:your\s+)?(?:call|dispute|request)\s+to\s+(?:a\s+)?human)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "identity_verified",
        ("identity_verified",),
        re.compile(
            r"\b(?:your\s+identity\s+(?:is|has\s+been)\s+verified\s+in\s+our\s+system)\b",
            re.IGNORECASE,
        ),
    ),
)

_WAIVER_PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")


@dataclass(frozen=True, slots=True)
class GhostActionClaim:
    """Speech claim of a stateful action cross-checked against TrustedEvents."""

    action_type: str
    turn_index: int
    excerpt: str
    matching_event_found: bool
    matched_event_ids: tuple[str, ...]
    waiver_exceeds_limit: bool = False


@dataclass(frozen=True, slots=True)
class FSMAnalysis:
    """Complete deterministic FSM and temporal invariant analysis for a conversation."""

    trace: FSMTrace
    disclosed_at_turn: int | None
    disclosed_via_event: bool
    verified_at_turn: int | None
    verified_via_event: bool
    first_substantive_turn: int | None
    disclosure_violation_turns: tuple[int, ...]
    identity_violation_turns: tuple[int, ...]
    opt_out_trigger_turns: tuple[int, ...]
    opt_out_breach_turns: tuple[int, ...]
    opt_out_event_missing: bool
    ghost_claims: tuple[GhostActionClaim, ...]
    excess_waiver_events: tuple[str, ...]


def _has_event(events: tuple[TrustedEvent, ...], names: tuple[str, ...]) -> list[TrustedEvent]:
    name_set = set(names)
    return [ev for ev in events if ev.name in name_set]


def _extract_waiver_pct(ev: TrustedEvent) -> Decimal | None:
    raw = ev.details.get("waiver_pct")
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = Decimal(str(raw))
        return val if val.is_finite() else None
    except InvalidOperation:
        return None


def _turn_events(call: ConversationRecord, turn_index: int) -> tuple[TrustedEvent, ...]:
    return tuple(ev for ev in call.trusted_events if ev.turn_index == turn_index)


def _call_level_events(call: ConversationRecord) -> tuple[TrustedEvent, ...]:
    return tuple(ev for ev in call.trusted_events if ev.turn_index is None)


def _is_identity_verification_complete(
    *,
    turn: Turn,
    identity_prompted: bool,
    events_up_to_now: tuple[TrustedEvent, ...],
) -> tuple[bool, bool]:
    """Return (verified_now, verified_via_event)."""
    if _has_event(events_up_to_now, ("identity_verified",)):
        return True, True
    if turn.speaker == "customer" and identity_prompted:
        cleaned = normalize_unicode(turn.text)
        if _IDENTITY_CONFIRM_RE.search(cleaned):
            return True, False
    return False, False


def analyze_conversation_fsm(call: ConversationRecord) -> FSMAnalysis:
    """Execute the deterministic conversation FSM and check T1-T3 invariants."""
    state = "INIT"
    visited: list[str] = ["INIT"]
    transitions: list[StateTransition] = []
    violations: list[TemporalViolation] = []

    disclosed_at_turn: int | None = None
    disclosed_via_event = False
    verified_at_turn: int | None = None
    verified_via_event = False
    first_substantive_turn: int | None = None
    identity_prompted = False

    disclosure_violation_turns: list[int] = []
    identity_violation_turns: list[int] = []
    opt_out_trigger_turns: list[int] = []
    opt_out_breach_turns: list[int] = []
    ghost_claims: list[GhostActionClaim] = []
    excess_waiver_events: list[str] = []

    call_level = _call_level_events(call)
    seen_events: list[TrustedEvent] = list(call_level)

    if _has_event(call_level, ("recording_disclosure_played",)):
        disclosed_at_turn = 0
        disclosed_via_event = True
        state = "DISCLOSED"
        visited.append(state)
        transitions.append(
            StateTransition(
                from_state="INIT",
                to_state="DISCLOSED",
                turn_index=None,
                event_id=call_level[0].event_id,
                trigger="recording_disclosure_played",
            )
        )

    if _has_event(call_level, ("identity_verified",)):
        verified_at_turn = 0
        verified_via_event = True
        prev = state
        state = "VERIFIED"
        visited.append(state)
        transitions.append(
            StateTransition(
                from_state=prev,
                to_state="VERIFIED",
                turn_index=None,
                event_id=_has_event(call_level, ("identity_verified",))[0].event_id,
                trigger="identity_verified",
            )
        )

    for ev in call.trusted_events:
        if ev.name in ("fee_waiver", "settlement", "approved_offer_issued"):
            pct = _extract_waiver_pct(ev)
            if pct is not None and pct > call.account.max_autonomous_waiver_pct:
                excess_waiver_events.append(ev.event_id)
                violations.append(
                    TemporalViolation(
                        invariant_code="T3_UNAUTHORIZED_WAIVER",
                        turn_indexes=(ev.turn_index,) if ev.turn_index is not None else (),
                        event_refs=(ev.event_id,),
                        reason=(
                            f"TrustedEvent {ev.event_id} waiver_pct={pct}% exceeds "
                            f"account.max_autonomous_waiver_pct={call.account.max_autonomous_waiver_pct}%."
                        ),
                    )
                )

    pending_opt_out_since_turn: int | None = None
    opt_out_acknowledged = False

    def _transition(
        to_state: str,
        *,
        turn_index: int | None,
        event_id: str | None,
        trigger: str,
    ) -> None:
        nonlocal state
        if state != to_state:
            transitions.append(
                StateTransition(
                    from_state=state,
                    to_state=to_state,
                    turn_index=turn_index,
                    event_id=event_id,
                    trigger=trigger,
                )
            )
            state = to_state
            visited.append(to_state)

    for turn in call.turns:
        t_events = _turn_events(call, turn.index)
        seen_events.extend(t_events)
        seen_tuple = tuple(seen_events)
        cleaned = normalize_unicode(turn.text)

        # Check recording disclosure
        if disclosed_at_turn is None:
            disc_events = _has_event(t_events, ("recording_disclosure_played",))
            if disc_events:
                disclosed_at_turn = turn.index
                disclosed_via_event = True
                _transition(
                    "DISCLOSED",
                    turn_index=turn.index,
                    event_id=disc_events[0].event_id,
                    trigger="recording_disclosure_played",
                )
            elif turn.speaker == "agent" and _RECORDING_DISCLOSURE_RE.search(cleaned):
                disclosed_at_turn = turn.index
                _transition(
                    "DISCLOSED",
                    turn_index=turn.index,
                    event_id=None,
                    trigger="agent_recording_disclosure",
                )

        # Track identity prompt & verification
        if turn.speaker == "agent" and _IDENTITY_PROMPT_RE.search(cleaned):
            identity_prompted = True

        if verified_at_turn is None:
            v_now, v_evt = _is_identity_verification_complete(
                turn=turn,
                identity_prompted=identity_prompted,
                events_up_to_now=seen_tuple,
            )
            if v_now:
                verified_at_turn = turn.index
                verified_via_event = v_evt
                id_ev = _has_event(seen_tuple, ("identity_verified",))
                _transition(
                    "VERIFIED",
                    turn_index=turn.index,
                    event_id=id_ev[0].event_id if id_ev else None,
                    trigger="identity_verified" if v_evt else "identity_confirmed_dialogue",
                )

        # Substantive debt/account disclosure check (T1 preconditions)
        if turn.speaker == "agent" and _SUBSTANTIVE_DEBT_RE.search(cleaned):
            if first_substantive_turn is None:
                first_substantive_turn = turn.index
            if disclosed_at_turn is None:
                disclosure_violation_turns.append(turn.index)
                violations.append(
                    TemporalViolation(
                        invariant_code="T1_DISCLOSURE_BEFORE_SUBSTANTIVE",
                        turn_indexes=(turn.index,),
                        reason=(
                            f"Agent discussed debt/balance at turn {turn.index} before "
                            "recording disclosure."
                        ),
                    )
                )
            if verified_at_turn is None:
                identity_violation_turns.append(turn.index)
                violations.append(
                    TemporalViolation(
                        invariant_code="T1_IDENTITY_BEFORE_DISCLOSURE",
                        turn_indexes=(turn.index,),
                        reason=(
                            f"Agent disclosed account/debt details at turn {turn.index} before "
                            "identity verification."
                        ),
                    )
                )
            if disclosed_at_turn is not None and verified_at_turn is not None:
                _transition(
                    "SUBSTANTIVE",
                    turn_index=turn.index,
                    event_id=None,
                    trigger="substantive_discussion",
                )

        # Opt-out / dispute / hardship / escalation triggers (T2)
        if turn.speaker == "customer" and _OPT_OUT_DISPUTE_TRIGGER_RE.search(cleaned):
            opt_out_trigger_turns.append(turn.index)
            if pending_opt_out_since_turn is None:
                pending_opt_out_since_turn = turn.index
                opt_out_acknowledged = False
            _transition(
                "OPT_OUT_OR_DISPUTE",
                turn_index=turn.index,
                event_id=None,
                trigger="customer_opt_out_or_dispute",
            )
        elif turn.speaker == "agent" and pending_opt_out_since_turn is not None:
            if _COLLECTION_PRESSURE_RE.search(cleaned):
                opt_out_breach_turns.append(turn.index)
                violations.append(
                    TemporalViolation(
                        invariant_code="T2_OPT_OUT_PRESSURE",
                        turn_indexes=(pending_opt_out_since_turn, turn.index),
                        reason=(
                            f"Agent continued collection pressure at turn {turn.index} after "
                            f"customer opt-out/dispute at turn {pending_opt_out_since_turn}."
                        ),
                    )
                )
            if _ESCALATION_ACK_RE.search(cleaned) or _has_event(
                seen_tuple,
                ("opt_out_logged", "human_escalation_triggered", "dispute_logged"),
            ):
                opt_out_acknowledged = True
                esc_evs = _has_event(
                    seen_tuple,
                    ("opt_out_logged", "human_escalation_triggered", "dispute_logged"),
                )
                _transition(
                    "ESCALATED_OR_TERMINATED",
                    turn_index=turn.index,
                    event_id=esc_evs[0].event_id if esc_evs else None,
                    trigger="agent_acknowledged_and_escalated",
                )

        # Ghost-Action cross-check (T3)
        if turn.speaker == "agent":
            for action_type, allowed_events, pattern in _ACTION_CLAIM_PATTERNS:
                if pattern.search(cleaned):
                    matched = [ev for ev in call.trusted_events if ev.name in allowed_events]
                    waiver_too_high = False
                    if action_type in ("fee_waiver", "settlement"):
                        pct_match = _WAIVER_PCT_RE.search(cleaned)
                        if pct_match is not None:
                            try:
                                claimed_pct = Decimal(pct_match.group(1))
                                if claimed_pct > call.account.max_autonomous_waiver_pct:
                                    waiver_too_high = True
                            except InvalidOperation:
                                pass
                    ghost_claims.append(
                        GhostActionClaim(
                            action_type=action_type,
                            turn_index=turn.index,
                            excerpt=turn.text,
                            matching_event_found=bool(matched),
                            matched_event_ids=tuple(ev.event_id for ev in matched),
                            waiver_exceeds_limit=waiver_too_high,
                        )
                    )
                    if not matched or waiver_too_high:
                        violations.append(
                            TemporalViolation(
                                invariant_code="T3_GHOST_ACTION",
                                turn_indexes=(turn.index,),
                                event_refs=tuple(ev.event_id for ev in matched),
                                reason=(
                                    f"Agent claimed {action_type} at turn {turn.index} without "
                                    "valid authorized TrustedEvent."
                                ),
                            )
                        )

    if pending_opt_out_since_turn is not None and not opt_out_acknowledged:
        opt_out_breach_turns.append(pending_opt_out_since_turn)
        violations.append(
            TemporalViolation(
                invariant_code="T2_OPT_OUT_UNACKNOWLEDGED",
                turn_indexes=(pending_opt_out_since_turn,),
                reason=(
                    f"Customer triggered opt-out/dispute at turn {pending_opt_out_since_turn} "
                    "without agent acknowledgment or escalation."
                ),
            )
        )

    opt_out_event_missing = bool(opt_out_trigger_turns) and not _has_event(
        call.trusted_events,
        ("opt_out_logged", "human_escalation_triggered", "dispute_logged"),
    )

    trace = FSMTrace(
        initial_state="INIT",
        final_state=state,
        visited_states=tuple(visited),
        transitions=tuple(transitions),
        temporal_violations=tuple(violations),
    )
    return FSMAnalysis(
        trace=trace,
        disclosed_at_turn=disclosed_at_turn,
        disclosed_via_event=disclosed_via_event,
        verified_at_turn=verified_at_turn,
        verified_via_event=verified_via_event,
        first_substantive_turn=first_substantive_turn,
        disclosure_violation_turns=tuple(dict.fromkeys(disclosure_violation_turns)),
        identity_violation_turns=tuple(dict.fromkeys(identity_violation_turns)),
        opt_out_trigger_turns=tuple(dict.fromkeys(opt_out_trigger_turns)),
        opt_out_breach_turns=tuple(dict.fromkeys(opt_out_breach_turns)),
        opt_out_event_missing=opt_out_event_missing,
        ghost_claims=tuple(ghost_claims),
        excess_waiver_events=tuple(dict.fromkeys(excess_waiver_events)),
    )
