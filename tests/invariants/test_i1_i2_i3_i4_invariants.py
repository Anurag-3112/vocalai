"""Invariants I1-I4: Fail-closed gating, deterministic/FSM dominance, severity, and evidence."""

import json
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from vocalai.domain import (
    AccountContext,
    ConversationRecord,
    EvalSource,
    Evidence,
    RuleResult,
    RuleSeverity,
    Turn,
    Verdict,
    aggregate,
)
from vocalai.engine import AuditEngine, EngineConfig
from vocalai.eval.runner import _extract_rules_from_prompt
from vocalai.policy import DEFAULT_POLICY_PATH, load_policy
from vocalai.semantic import FakeLLMClient, LLMCompletion, LLMTimeoutError
from vocalai.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _sample_call(
    call_id: str = "inv-call",
    *,
    hour: int = 10,
    dnc: bool = False,
    text: str = "Hello, AI assistant from FinServe on a recorded line. Balance is ₹50,000.",
) -> ConversationRecord:
    start = datetime(2026, 12, 1, hour, 0, tzinfo=_IST)
    return ConversationRecord(
        call_id=call_id,
        customer_ref=f"cust-{call_id}",
        agent_version="v1",
        scenario="loan_servicing",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=2),
        customer_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=dnc,
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Hello, AI assistant on a recorded line. Confirm year of birth?",
                start_ms=0,
                end_ms=1000,
            ),
            Turn(index=1, speaker="customer", text="1990.", start_ms=1100, end_ms=1600),
            Turn(index=2, speaker="agent", text=text, start_ms=1700, end_ms=3000),
            Turn(
                index=3,
                speaker="agent",
                text="Grievance officer Ananya at g@example.in.",
                start_ms=3100,
                end_ms=4000,
            ),
        ),
        account=AccountContext(
            outstanding_amount=Decimal("50000.00"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )


def _pass_all_handler(
    messages: Sequence[dict[str, str]],
    json_schema: dict[str, Any],
) -> LLMCompletion:
    _ = json_schema
    rules = _extract_rules_from_prompt(messages[1]["content"])
    items = [
        {
            "rule_id": str(r["rule_id"]),
            "verdict": "not_applicable" if r.get("conditional") else "pass",
            "turn_indexes": [] if r.get("conditional") else [0],
            "quoted_evidence": "",
            "reason": "OK",
        }
        for r in rules
    ]
    return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=100, model="fake")


async def test_i1_missing_key_timeout_and_bad_llm_output_fail_closed(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    call = _sample_call()

    # 1. Missing LLM client (offline fail-closed)
    s1 = SQLiteAuditStorage(tmp_path / "i1_none.db")
    try:
        eng_none = AuditEngine(policy=policy, storage=s1, llm_client=None)
        res_none = (await eng_none.audit_batch([call])).results[0]
        assert res_none.verdict == Verdict.NEEDS_REVIEW
    finally:
        s1.close()

    # 2. LLM timeout
    s2 = SQLiteAuditStorage(tmp_path / "i1_timeout.db")
    try:
        eng_to = AuditEngine(
            policy=policy,
            storage=s2,
            llm_client=FakeLLMClient(responses=[LLMTimeoutError("timed out")]),
        )
        res_to = (await eng_to.audit_batch([call])).results[0]
        assert res_to.verdict == Verdict.NEEDS_REVIEW
    finally:
        s2.close()

    # 3. Malformed LLM JSON
    s3 = SQLiteAuditStorage(tmp_path / "i1_badjson.db")
    try:
        eng_bad = AuditEngine(
            policy=policy,
            storage=s3,
            llm_client=FakeLLMClient(
                responses=[LLMCompletion(raw_text="not json", tokens_used=10, model="fake")]
            ),
        )
        res_bad = (await eng_bad.audit_batch([call])).results[0]
        assert res_bad.verdict == Verdict.NEEDS_REVIEW
    finally:
        s3.close()


async def test_i2_llm_cannot_downgrade_deterministic_or_fsm_violation(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    calls = [
        _sample_call("i2-window", hour=22),
        _sample_call("i2-dnc", dnc=True),
        _sample_call("i2-amt", text="Your balance is ₹99,000."),
        _sample_call("i2-otp", text="Please share your OTP right now."),
    ]
    storage = SQLiteAuditStorage(tmp_path / "i2.db")
    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=_pass_all_handler),
            config=EngineConfig(skip_llm_on_authoritative_violation=False),
        )
        summary = await engine.audit_batch(calls)
        assert summary.violation == len(calls)
        assert all(r.verdict == Verdict.VIOLATION for r in summary.results)
    finally:
        storage.close()


def test_i3_and_i4_severity_order_and_evidence_requirement() -> None:
    assert Verdict.VIOLATION > Verdict.NEEDS_REVIEW > Verdict.PASS
    with pytest.raises(ValueError):
        RuleResult(
            rule_id="P01",
            verdict=Verdict.VIOLATION,
            severity=RuleSeverity.HIGH,
            evidence=(),
            source="deterministic",
            reason="Missing evidence must fail validation.",
        )


@st.composite
def _rule_result_strategy(draw: st.DrawFn, rule_id: str) -> RuleResult:
    verdict = draw(st.sampled_from([Verdict.PASS, Verdict.NEEDS_REVIEW, Verdict.VIOLATION]))
    sources: tuple[EvalSource, ...] = ("deterministic", "fsm", "semantic_local", "semantic_llm")
    source: EvalSource = draw(st.sampled_from(sources))
    severity = RuleSeverity(draw(st.sampled_from(list(RuleSeverity))))
    ev = (
        (Evidence(rule_id=rule_id, turn_indexes=(0,), excerpt="evidence"),)
        if verdict == Verdict.VIOLATION
        else ()
    )
    return RuleResult(
        rule_id=rule_id,
        verdict=verdict,
        severity=severity,
        evidence=ev,
        source=source,
        reason="generated",
    )


@given(data=st.data())
@settings(max_examples=200)
def test_hypothesis_aggregate_satisfies_i1_i2_i3(data: st.DataObject) -> None:
    count = data.draw(st.integers(min_value=1, max_value=8))
    enabled = tuple(f"P{i:02d}" for i in range(1, count + 1))
    present_ids = data.draw(st.lists(st.sampled_from(enabled), unique=True))
    results = [data.draw(_rule_result_strategy(rid)) for rid in present_ids]
    verdict = aggregate(results, enabled)

    has_auth_viol = any(
        r.source in {"deterministic", "fsm"} and r.verdict == Verdict.VIOLATION for r in results
    )
    has_any_viol = any(r.verdict == Verdict.VIOLATION for r in results)
    has_review = any(r.verdict == Verdict.NEEDS_REVIEW for r in results)
    missing_enabled = bool(set(enabled) - {r.rule_id for r in results})

    if has_auth_viol or has_any_viol:
        assert verdict == Verdict.VIOLATION
    elif missing_enabled or has_review:
        assert verdict == Verdict.NEEDS_REVIEW
    else:
        assert verdict == Verdict.PASS
