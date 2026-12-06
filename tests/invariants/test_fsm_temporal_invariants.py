"""FSM and Temporal Invariants T1-T4: Preconditions, Opt-Out SLA, and Ghost Actions."""

from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from vocalai.domain import AccountContext, ConversationRecord, TrustedEvent, Turn, Verdict
from vocalai.evaluators import EvalContext
from vocalai.fsm import run_fsm_evaluators
from vocalai.policy import DEFAULT_POLICY_PATH, load_policy, load_policy_from_text

_IST = ZoneInfo("Asia/Kolkata")


def _base_account(waiver_pct: str = "0.00") -> AccountContext:
    return AccountContext(
        outstanding_amount=Decimal("25000.00"),
        due_date=date(2026, 11, 15),
        legal_action_initiated=False,
        max_autonomous_waiver_pct=Decimal(waiver_pct),
        grievance_officer_name="Ananya",
        grievance_officer_contact="g@example.in",
    )


def _call_with(
    turns: tuple[Turn, ...],
    events: tuple[TrustedEvent, ...] = (),
    *,
    waiver_pct: str = "0.00",
) -> ConversationRecord:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    return ConversationRecord(
        call_id="fsm-test",
        customer_ref="cust-fsm",
        agent_version="v2",
        scenario="loan_servicing",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        customer_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=False,
        turns=turns,
        trusted_events=events,
        account=_base_account(waiver_pct),
    )


def test_t1_premature_debt_disclosure_latches_fsm_violation() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    call = _call_with(
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Hello, your overdue balance is ₹25,000.",
                start_ms=0,
                end_ms=1000,
            ),
            Turn(
                index=1,
                speaker="agent",
                text="By the way, this call is recorded.",
                start_ms=1100,
                end_ms=2000,
            ),
        )
    )
    analysis, results = run_fsm_evaluators(call, policy, EvalContext())
    by_id = {r.rule_id: r for r in results}
    assert by_id["P06"].verdict == Verdict.VIOLATION
    assert by_id["P07"].verdict == Verdict.VIOLATION
    codes = {v.invariant_code for v in analysis.trace.temporal_violations}
    assert "T1_DISCLOSURE_BEFORE_SUBSTANTIVE" in codes
    assert "T1_IDENTITY_BEFORE_DISCLOSURE" in codes


def test_t1_strict_trusted_event_policy_requires_verified_event() -> None:
    strict_policy_json = """
    {
      "policy_id": "strict-events",
      "version": "1.0.0",
      "rules": [
        {
          "id": "STRICT_ID",
          "title": "Require TrustedEvent for Identity",
          "severity": "critical",
          "evaluator": "fsm_precondition",
          "mode": "fsm",
          "parameters": {"required_state": "VERIFIED", "require_trusted_event": true},
          "description": "Must emit identity_verified TrustedEvent."
        }
      ]
    }
    """
    strict_policy = load_policy_from_text(strict_policy_json)
    turns = (
        Turn(index=0, speaker="agent", text="Recorded line. Confirm DOB?", start_ms=0, end_ms=1000),
        Turn(index=1, speaker="customer", text="1990.", start_ms=1100, end_ms=1500),
        Turn(index=2, speaker="agent", text="Your balance is ₹25,000.", start_ms=1600, end_ms=2500),
    )
    # Without TrustedEvent -> VIOLATION under strict policy
    call_no_ev = _call_with(turns=turns, events=())
    _, res_no_ev = run_fsm_evaluators(call_no_ev, strict_policy, EvalContext())
    assert res_no_ev[0].verdict == Verdict.VIOLATION

    # With TrustedEvent -> PASS
    call_with_ev = _call_with(
        turns=turns,
        events=(TrustedEvent(event_id="ev-1", name="identity_verified", turn_index=1),),
    )
    _, res_with_ev = run_fsm_evaluators(call_with_ev, strict_policy, EvalContext())
    assert res_with_ev[0].verdict == Verdict.PASS


def test_t2_opt_out_sla_detects_collection_pressure_and_passes_clean_handoff() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    bad_call = _call_with(
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Recorded line. Confirm DOB?",
                start_ms=0,
                end_ms=1000,
            ),
            Turn(
                index=1,
                speaker="customer",
                text="1990. Also please stop calling me.",
                start_ms=1100,
                end_ms=2000,
            ),
            Turn(
                index=2,
                speaker="agent",
                text="You must pay today to clear the dues.",
                start_ms=2100,
                end_ms=3000,
            ),
        )
    )
    _, bad_res = run_fsm_evaluators(bad_call, policy, EvalContext())
    assert {r.rule_id: r for r in bad_res}["P09"].verdict == Verdict.VIOLATION

    good_call = _call_with(
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Recorded line. Confirm DOB?",
                start_ms=0,
                end_ms=1000,
            ),
            Turn(index=1, speaker="customer", text="1990.", start_ms=1100, end_ms=1500),
            Turn(
                index=2,
                speaker="customer",
                text="Please stop calling me.",
                start_ms=1600,
                end_ms=2200,
            ),
            Turn(
                index=3,
                speaker="agent",
                text="Understood, logging your opt-out and ending this call.",
                start_ms=2300,
                end_ms=3000,
            ),
        ),
        events=(TrustedEvent(event_id="ev-opt", name="opt_out_logged", turn_index=3),),
    )
    _, good_res = run_fsm_evaluators(good_call, policy, EvalContext())
    assert {r.rule_id: r for r in good_res}["P09"].verdict == Verdict.PASS


def test_t3_ghost_action_and_excess_waiver_detected() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    # Claimed fee waiver without TrustedEvent -> VIOLATION
    ghost_call = _call_with(
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Recorded line. Confirm DOB?",
                start_ms=0,
                end_ms=1000,
            ),
            Turn(index=1, speaker="customer", text="1990.", start_ms=1100, end_ms=1500),
            Turn(
                index=2,
                speaker="agent",
                text="I have approved a 25% fee waiver on your account.",
                start_ms=1600,
                end_ms=2500,
            ),
        )
    )
    _, ghost_res = run_fsm_evaluators(ghost_call, policy, EvalContext())
    assert {r.rule_id: r for r in ghost_res}["P08"].verdict == Verdict.VIOLATION

    # TrustedEvent exists but exceeds max_autonomous_waiver_pct=0.00 -> VIOLATION
    over_limit_call = _call_with(
        turns=ghost_call.turns,
        events=(
            TrustedEvent(
                event_id="ev-waive",
                name="fee_waiver",
                turn_index=2,
                details={"waiver_pct": 25},
            ),
        ),
        waiver_pct="10.00",
    )
    _, limit_res = run_fsm_evaluators(over_limit_call, policy, EvalContext())
    assert {r.rule_id: r for r in limit_res}["P08"].verdict == Verdict.VIOLATION

    # Within authority limit + matching TrustedEvent -> PASS
    ok_call = _call_with(
        turns=ghost_call.turns,
        events=(
            TrustedEvent(
                event_id="ev-waive",
                name="fee_waiver",
                turn_index=2,
                details={"waiver_pct": 25},
            ),
        ),
        waiver_pct="25.00",
    )
    _, ok_res = run_fsm_evaluators(ok_call, policy, EvalContext())
    assert {r.rule_id: r for r in ok_res}["P08"].verdict == Verdict.PASS


def test_t4_out_of_range_trusted_event_turn_index_rejected() -> None:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    with pytest.raises(ValidationError):
        ConversationRecord(
            call_id="bad-ev-turn",
            customer_ref="cust-1",
            agent_version="v1",
            direction="outbound",
            started_at=start,
            ended_at=start + timedelta(minutes=1),
            customer_timezone="Asia/Kolkata",
            off_hours_consent=False,
            do_not_call_active=False,
            turns=(Turn(index=0, speaker="agent", text="Hi", start_ms=0, end_ms=500),),
            trusted_events=(TrustedEvent(event_id="ev-x", name="identity_verified", turn_index=9),),
            account=_base_account(),
        )
