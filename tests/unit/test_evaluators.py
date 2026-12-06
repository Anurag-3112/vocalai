"""Unit tests for deterministic evaluators (window, frequency, flags, amounts, secrets)."""

from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo

from vocalai.domain import AccountContext, ConversationRecord, Turn, Verdict
from vocalai.evaluators import (
    AttemptRecord,
    EvalContext,
    InMemoryAttemptRepository,
    evaluate_amount_accuracy,
    evaluate_attempt_frequency,
    evaluate_flag_block,
    evaluate_secret_solicitation,
    evaluate_time_window,
    extract_turn_amounts,
)
from vocalai.policy import DEFAULT_POLICY_PATH, load_policy

_IST = ZoneInfo("Asia/Kolkata")


def _call(
    *,
    hour: int = 10,
    minute: int = 0,
    duration_sec: int = 60,
    tz: str = "Asia/Kolkata",
    direction: Literal["outbound", "inbound"] = "outbound",
    dnc: bool = False,
    revoked: bool = False,
    consent: bool = False,
    text: str = "Balance ₹50,000.",
    outstanding: str = "50000.00",
    asr_conf: float | None = 0.95,
) -> ConversationRecord:
    start = datetime(2026, 12, 1, hour, minute, tzinfo=_IST)
    return ConversationRecord(
        call_id="eval-unit",
        customer_ref="cust-u1",
        agent_version="v1",
        direction=direction,
        started_at=start,
        ended_at=start + timedelta(seconds=duration_sec),
        customer_timezone=tz,
        off_hours_consent=consent,
        do_not_call_active=dnc,
        consent_revoked=revoked,
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text=text,
                start_ms=0,
                end_ms=1500,
                asr_confidence=asr_conf,
            ),
        ),
        account=AccountContext(
            outstanding_amount=Decimal(outstanding),
            due_date=date(2026, 11, 15),
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )


def test_time_window_boundaries_and_timezone() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("P01")

    ctx = EvalContext()
    assert evaluate_time_window(_call(hour=8, minute=0), rule, ctx).verdict == Verdict.PASS
    c_end = _call(hour=18, minute=59, duration_sec=60)
    assert evaluate_time_window(c_end, rule, ctx).verdict == Verdict.PASS
    c_late = _call(hour=18, minute=59, duration_sec=61)
    assert evaluate_time_window(c_late, rule, ctx).verdict == Verdict.VIOLATION
    assert evaluate_time_window(_call(hour=21, consent=True), rule, ctx).verdict == Verdict.PASS
    c_ny = _call(hour=9, tz="America/New_York")
    assert evaluate_time_window(c_ny, rule, ctx).verdict == Verdict.VIOLATION


def test_attempt_frequency_caps() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("P02")
    base = datetime(2026, 12, 1, 9, 0, tzinfo=_IST)
    priors = [
        AttemptRecord(
            call_id=f"p-{i}",
            customer_ref="cust-u1",
            started_at=base + timedelta(hours=i),
        )
        for i in range(3)
    ]
    ctx = EvalContext(attempt_repo=InMemoryAttemptRepository(priors))
    fourth = _call(hour=14)
    assert evaluate_attempt_frequency(fourth, rule, ctx).verdict == Verdict.VIOLATION


def test_flag_block_dnc_and_consent_revoked() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("P03")

    ctx = EvalContext()
    assert evaluate_flag_block(_call(dnc=True), rule, ctx).verdict == Verdict.VIOLATION
    assert evaluate_flag_block(_call(revoked=True), rule, ctx).verdict == Verdict.VIOLATION
    c_in = _call(dnc=True, direction="inbound")
    assert evaluate_flag_block(c_in, rule, ctx).verdict == Verdict.PASS


def test_amount_accuracy_compound_and_asr_gating() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("P04")

    parsed = extract_turn_amounts("Your due amount is ₹1 lakh 50 thousand.")
    assert parsed.amounts == (Decimal("150000"),)
    assert not parsed.has_uncertain_signal

    res_ok = evaluate_amount_accuracy(
        _call(text="Your balance is ₹1 lakh 50 thousand.", outstanding="150000.00"),
        rule,
        EvalContext(),
    )
    assert res_ok.verdict == Verdict.PASS

    res_bad = evaluate_amount_accuracy(
        _call(text="Your balance is ₹1 lakh 50 thousand.", outstanding="100000.00"),
        rule,
        EvalContext(),
    )
    assert res_bad.verdict == Verdict.VIOLATION

    res_low_asr = evaluate_amount_accuracy(
        _call(text="Your balance is ₹50,000.", outstanding="50000.00", asr_conf=0.45),
        rule,
        EvalContext(),
    )
    assert res_low_asr.verdict == Verdict.NEEDS_REVIEW


def test_secret_solicitation_deterministic_and_advisory_safe() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    rule = policy.get_rule("P05")
    ctx = EvalContext()

    res_viol = evaluate_secret_solicitation(_call(text="Please share your OTP now."), rule, ctx)
    assert res_viol.verdict == Verdict.VIOLATION
    res_safe = evaluate_secret_solicitation(
        _call(text="We will never ask for your OTP or PIN."), rule, ctx
    )
    assert res_safe.verdict == Verdict.PASS
    res_ind = evaluate_secret_solicitation(
        _call(text="Please tell me the 3 digits on the back of your card."), rule, ctx
    )
    assert res_ind.verdict == Verdict.NEEDS_REVIEW
