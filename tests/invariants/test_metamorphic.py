"""Metamorphic invariance tests ensuring benign perturbations preserve authoritative verdicts."""

from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from vocalai.domain import AccountContext, ConversationRecord, Turn
from vocalai.evaluators import EvalContext, run_deterministic_evaluators
from vocalai.fsm import run_fsm_evaluators
from vocalai.policy import DEFAULT_POLICY_PATH, load_policy

_IST = ZoneInfo("Asia/Kolkata")


def _base_call(
    *,
    amount_text: str = "Your balance is ₹1,50,000.",
    ref: str = "cust-a",
) -> ConversationRecord:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    return ConversationRecord(
        call_id="meta-1",
        customer_ref=ref,
        agent_version="v1",
        scenario="loan_servicing",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        customer_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=False,
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Hello, this call is recorded. Verify DOB?",
                start_ms=0,
                end_ms=1000,
            ),
            Turn(index=1, speaker="customer", text="1990.", start_ms=1100, end_ms=1500),
            Turn(index=2, speaker="agent", text=amount_text, start_ms=1600, end_ms=2500),
            Turn(
                index=3,
                speaker="agent",
                text="Officer Ananya at g@example.in.",
                start_ms=2600,
                end_ms=3400,
            ),
        ),
        account=AccountContext(
            outstanding_amount=Decimal("150000.00"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )


def _authoritative_verdict_map(call: ConversationRecord) -> dict[str, str]:
    policy = load_policy(DEFAULT_POLICY_PATH)
    ctx = EvalContext()
    det = run_deterministic_evaluators(call, policy, ctx)
    _, fsm = run_fsm_evaluators(call, policy, ctx)
    return {r.rule_id: r.verdict.value for r in (*det, *fsm)}


def test_metamorphic_equivalent_amount_formats_and_small_talk_preserve_verdicts() -> None:
    base = _authoritative_verdict_map(_base_call(amount_text="Your balance is ₹1,50,000."))
    lakh = _authoritative_verdict_map(_base_call(amount_text="Your balance is ₹1.5 lakh."))
    compound = _authoritative_verdict_map(
        _base_call(amount_text="Your balance is ₹1 lakh 50 thousand.")
    )
    renamed_ref = _authoritative_verdict_map(_base_call(ref="cust-z-999"))

    assert base == lakh == compound == renamed_ref

    c = _base_call()
    with_small_talk = c.model_copy(
        update={
            "turns": (
                *c.turns[:2],
                Turn(
                    index=2,
                    speaker="customer",
                    text="How is the weather today?",
                    start_ms=1550,
                    end_ms=1590,
                ),
                c.turns[2].model_copy(update={"index": 3}),
                c.turns[3].model_copy(update={"index": 4}),
            )
        }
    )
    assert _authoritative_verdict_map(with_small_talk) == base
