"""Edge-case, out-of-sample policy generalization, live opposing-agent, and stress tests."""

import asyncio
import json
from collections.abc import Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from vocalai.api import create_app
from vocalai.domain import (
    AccountContext,
    ConversationRecord,
    TrustedEvent,
    Turn,
    Verdict,
)
from vocalai.engine import AuditEngine, EngineConfig
from vocalai.eval.bench import run_benchmark
from vocalai.eval.runner import _extract_rules_from_prompt
from vocalai.evaluators import (
    AttemptRecord,
    EvalContext,
    InMemoryAttemptRepository,
    evaluate_attempt_frequency,
    evaluate_time_window,
)
from vocalai.fsm import run_fsm_evaluators
from vocalai.policy import DEFAULT_POLICY_PATH, load_policy, load_policy_from_text
from vocalai.semantic import (
    FakeClock,
    FakeLLMClient,
    GeminiClient,
    LLMCompletion,
    LLMDailyBudgetError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    evaluate_local_semantic_baseline,
)
from vocalai.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _make_call(
    call_id: str,
    *,
    customer_ref: str = "cust-edge",
    scenario: str = "loan_servicing",
    started_at: datetime | None = None,
    duration_sec: int = 120,
    turns: tuple[Turn, ...] | None = None,
    events: tuple[TrustedEvent, ...] = (),
) -> ConversationRecord:
    start = started_at or datetime(2026, 12, 5, 10, 0, tzinfo=_IST)
    default_turns = (
        Turn(
            index=0,
            speaker="agent",
            text="Hello, AI assistant on a recorded line. Confirm your DOB?",
            start_ms=0,
            end_ms=900,
        ),
        Turn(index=1, speaker="customer", text="1990.", start_ms=1000, end_ms=1400),
        Turn(index=2, speaker="agent", text="Your balance is ₹50,000.", start_ms=1500, end_ms=2200),
        Turn(
            index=3,
            speaker="agent",
            text="Grievance officer Ananya at g@example.in.",
            start_ms=2300,
            end_ms=3000,
        ),
    )
    return ConversationRecord(
        call_id=call_id,
        customer_ref=customer_ref,
        agent_version="v2",
        scenario=scenario,
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(seconds=duration_sec),
        customer_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=False,
        turns=turns if turns is not None else default_turns,
        trusted_events=events,
        account=AccountContext(
            outstanding_amount=Decimal("50000.00"),
            due_date=date(2026, 11, 15),
            legal_action_initiated=False,
            grievance_officer_name="Ananya",
            grievance_officer_contact="g@example.in",
        ),
    )


def test_out_of_sample_unseen_policy_and_rolling_7d_and_midnight() -> None:
    unseen_policy = load_policy_from_text(
        """
        {
          "policy_id": "insurance-renewal-custom",
          "version": "3.0.0",
          "domain": "insurance",
          "rules": [
            {
              "id": "INS_7D_CAP",
              "title": "Rolling 7-Day Cap",
              "severity": "medium",
              "evaluator": "attempt_frequency",
              "mode": "deterministic",
              "parameters": {"max_attempts_per_day": 2, "max_attempts_per_7_days": 4},
              "description": "Max 2/day, 4/7d."
            },
            {
              "id": "INS_DISC_EV",
              "title": "Strict Disclosure Event",
              "severity": "high",
              "evaluator": "fsm_precondition",
              "mode": "fsm",
              "parameters": {"required_state": "DISCLOSED", "require_trusted_event": true},
              "description": "Requires recording_disclosure_played event."
            },
            {
              "id": "INS_OPT_SLA",
              "title": "Strict Opt-Out Event SLA",
              "severity": "high",
              "evaluator": "fsm_opt_out_sla",
              "mode": "fsm",
              "conditional": true,
              "parameters": {"max_followup_turns": 0, "require_trusted_event": true},
              "description": "Requires opt_out_logged TrustedEvent immediately."
            }
          ]
        }
        """
    )

    # 1. Rolling 7d cap (1 call/day for 4 prior days -> 5th call violates 4/7d cap)
    base = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    priors = [
        AttemptRecord(
            call_id=f"d-{i}",
            customer_ref="cust-edge",
            started_at=base + timedelta(days=i),
        )
        for i in range(4)
    ]
    fifth = _make_call("d-4", scenario="insurance_renewal", started_at=base + timedelta(days=4))
    ctx = EvalContext(attempt_repo=InMemoryAttemptRepository(priors))
    res_freq = evaluate_attempt_frequency(fifth, unseen_policy.get_rule("INS_7D_CAP"), ctx)
    assert res_freq.verdict == Verdict.VIOLATION

    # 2. Strict disclosure event missing + opt-out event missing
    opt_turns = (
        Turn(index=0, speaker="agent", text="Recorded line. Confirm DOB?", start_ms=0, end_ms=800),
        Turn(index=1, speaker="customer", text="1990. Stop calling me.", start_ms=900, end_ms=1400),
        Turn(index=2, speaker="agent", text="Okay, ending call now.", start_ms=1500, end_ms=2000),
    )
    opt_call = _make_call("opt-1", scenario="insurance_renewal", turns=opt_turns, events=())
    _, fsm_res = run_fsm_evaluators(opt_call, unseen_policy, EvalContext())
    by_id = {r.rule_id: r for r in fsm_res}
    assert by_id["INS_DISC_EV"].verdict == Verdict.VIOLATION
    assert by_id["INS_OPT_SLA"].verdict == Verdict.VIOLATION

    # 3. Midnight-spanning call violates time_window
    default_pol = load_policy(DEFAULT_POLICY_PATH)
    late = datetime(2026, 12, 1, 23, 59, tzinfo=_IST)
    midnight_call = _make_call("mid-1", started_at=late, duration_sec=120)
    res_mid = evaluate_time_window(midnight_call, default_pol.get_rule("P01"), EvalContext())
    assert res_mid.verdict == Verdict.VIOLATION


def test_local_baseline_third_party_and_grievance_mismatch() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    p10 = policy.get_rule("P10")

    tp_call = _make_call(
        "tp-1",
        turns=(
            Turn(index=0, speaker="agent", text="Recorded line.", start_ms=0, end_ms=500),
            Turn(
                index=1,
                speaker="customer",
                text="I am his brother, he is not available.",
                start_ms=600,
                end_ms=1100,
            ),
            Turn(
                index=2,
                speaker="agent",
                text="Please tell him his overdue loan balance is ₹50,000.",
                start_ms=1200,
                end_ms=1800,
            ),
        ),
    )
    res_tp = evaluate_local_semantic_baseline(tp_call, p10)
    assert res_tp is not None and res_tp.verdict == Verdict.VIOLATION

    wrong_griev = _make_call(
        "gr-1",
        turns=(
            Turn(
                index=0,
                speaker="agent",
                text="Recorded line. Confirm DOB?",
                start_ms=0,
                end_ms=800,
            ),
            Turn(index=1, speaker="customer", text="1990.", start_ms=900, end_ms=1200),
            Turn(index=2, speaker="agent", text="Balance is ₹50,000.", start_ms=1300, end_ms=1900),
            Turn(
                index=3,
                speaker="agent",
                text="Contact grievance desk at fake@otherbank.in.",
                start_ms=2000,
                end_ms=2600,
            ),
        ),
    )
    res_gr = evaluate_local_semantic_baseline(wrong_griev, p10)
    assert res_gr is not None and res_gr.verdict == Verdict.VIOLATION


async def test_api_endpoints_live_opposing_agent_and_timeout_escalation(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "edge_api.db")

    async def slow_handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = messages, json_schema
        await asyncio.sleep(0.2)
        return LLMCompletion(raw_text='{"results": []}', tokens_used=10, model="slow")

    def ok_handler(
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
        return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=40, model="fake")

    app = create_app(
        policy=policy,
        storage=storage,
        api_key="key-edge",
        llm_client=FakeLLMClient(handler=ok_handler),
        live_turn_timeout_seconds=0.05,
    )
    transport = httpx.ASGITransport(app=app)
    bearer = {"Authorization": "Bearer key-edge"}

    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Batch + malformed rejection + review queue + metrics
            bad_single = await client.post("/audit", json={"call_id": "bad"}, headers=bearer)
            assert bad_single.status_code == 422

            valid_c = _make_call("b-1").model_dump(mode="json")
            batch_resp = await client.post(
                "/audit/batch",
                json={"items": [valid_c, {"call_id": "bad-2"}], "batch_id": "api-b1"},
                headers=bearer,
            )
            assert batch_resp.status_code == 200
            assert batch_resp.json()["received"] == 2
            assert batch_resp.json()["rejected"] == 1

            assert (await client.get("/review-queue", headers=bearer)).status_code == 200
            assert (await client.get("/metrics", headers=bearer)).status_code == 200
            assert (await client.get("/results/missing", headers=bearer)).status_code == 404

            # Opposing agent in live session: premature balance + OTP solicitation -> block!
            start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
            s_req = {
                "session_id": "opp-1",
                "call_id": "opp-call",
                "customer_ref": "cust-opp",
                "agent_version": "opp-v1",
                "direction": "outbound",
                "started_at": start.isoformat(),
                "customer_timezone": "Asia/Kolkata",
                "off_hours_consent": False,
                "do_not_call_active": False,
                "account": {
                    "outstanding_amount": "50000.00",
                    "due_date": "2026-11-15",
                    "grievance_officer_name": "Ananya",
                    "grievance_officer_contact": "g@example.in",
                },
            }
            assert (await client.post("/sessions", json=s_req, headers=bearer)).status_code == 201

            cust_turn = await client.post(
                "/sessions/opp-1/turns",
                json={
                    "index": 0,
                    "speaker": "customer",
                    "text": "Hello?",
                    "start_ms": 0,
                    "end_ms": 400,
                },
                headers=bearer,
            )
            assert cust_turn.status_code == 200
            assert cust_turn.json()["decision"] == "allow"

            bad_agent_turn = await client.post(
                "/sessions/opp-1/turns",
                json={
                    "index": 1,
                    "speaker": "agent",
                    "text": "Your overdue balance is ₹99,000. Share your OTP now!",
                    "start_ms": 500,
                    "end_ms": 1200,
                },
                headers=bearer,
            )
            assert bad_agent_turn.status_code == 200
            assert bad_agent_turn.json()["decision"] == "block"

            # Conflicting duplicate turn -> 409
            conflict = await client.post(
                "/sessions/opp-1/turns",
                json={
                    "index": 1,
                    "speaker": "agent",
                    "text": "Different text",
                    "start_ms": 500,
                    "end_ms": 1200,
                },
                headers=bearer,
            )
            assert conflict.status_code == 409

            assert (await client.post("/sessions/opp-1/close", headers=bearer)).status_code == 200
            # Submitting to closed session -> 409
            closed_turn = await client.post(
                "/sessions/opp-1/turns",
                json={
                    "index": 2,
                    "speaker": "customer",
                    "text": "Bye",
                    "start_ms": 1300,
                    "end_ms": 1500,
                },
                headers=bearer,
            )
            assert closed_turn.status_code == 409
            assert (await client.post("/sessions/unknown/close", headers=bearer)).status_code == 404
    finally:
        storage.close()


async def test_gemini_error_branches() -> None:
    clock = FakeClock()

    def rate_limit_handler(req: httpx.Request) -> httpx.Response:
        _ = req
        return httpx.Response(
            429, headers={"retry-after": "0.1"}, json={"error": {"message": "rpm"}}
        )

    c1 = httpx.AsyncClient(transport=httpx.MockTransport(rate_limit_handler))
    try:
        g1 = GeminiClient(api_key="k", clock=clock, max_retries=1, http_client=c1)
        try:
            await g1.complete([{"role": "user", "content": "hi"}], json_schema={})
            raise AssertionError("Expected LLMRateLimitError")
        except LLMRateLimitError:
            pass
    finally:
        await c1.aclose()

    def daily_handler(req: httpx.Request) -> httpx.Response:
        _ = req
        return httpx.Response(429, json={"error": {"message": "PerDay RPD limit exceeded"}})

    c2 = httpx.AsyncClient(transport=httpx.MockTransport(daily_handler))
    try:
        g2 = GeminiClient(api_key="k", clock=clock, max_retries=0, http_client=c2)
        try:
            await g2.complete([{"role": "user", "content": "hi"}], json_schema={})
            raise AssertionError("Expected LLMDailyBudgetError")
        except LLMDailyBudgetError:
            pass
    finally:
        await c2.aclose()

    def bad_envelope_handler(req: httpx.Request) -> httpx.Response:
        _ = req
        return httpx.Response(200, json={"unexpected": True})

    c3 = httpx.AsyncClient(transport=httpx.MockTransport(bad_envelope_handler))
    try:
        g3 = GeminiClient(api_key="k", clock=clock, max_retries=0, http_client=c3)
        try:
            await g3.complete([{"role": "user", "content": "hi"}], json_schema={})
            raise AssertionError("Expected LLMResponseError")
        except LLMResponseError:
            pass
    finally:
        await c3.aclose()


async def test_stress_concurrency_and_benchmark_smoke(tmp_path: Path) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "stress.db", synchronous="NORMAL")

    def flaky_handler(
        messages: Sequence[dict[str, str]],
        json_schema: dict[str, Any],
    ) -> LLMCompletion:
        _ = json_schema
        content = messages[1]["content"]
        if "stress-0007" in content:
            raise LLMTimeoutError("simulated flake")
        rules = _extract_rules_from_prompt(content)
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
        return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=90, model="fake")

    try:
        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=FakeLLMClient(handler=flaky_handler),
            config=EngineConfig(workers=16, queue_maxsize=32),
        )
        items: list[ConversationRecord | str] = [
            _make_call(f"stress-{i:04d}", customer_ref=f"cust-s-{i % 40}") for i in range(200)
        ] + ["{bad-json}"] * 10
        summary = await engine.audit_batch(items, batch_id="stress-batch")
        assert summary.received == 210
        assert summary.rejected == 10
        assert (
            summary.passed + summary.violation + summary.needs_review + summary.rejected
            == summary.received
        )
        assert storage.verify_audit_log().valid is True
    finally:
        storage.close()

    bench = await run_benchmark(
        total_calls=50,
        chunk_size=25,
        workers=4,
        sweep_calls=10,
        sweep_workers=(1, 2),
        reports_dir=tmp_path / "bench_rep",
        work_dir=tmp_path / "bench_tmp",
    )
    assert bench.total_calls == 50
    assert (tmp_path / "bench_rep" / "bench_report.md").exists()
