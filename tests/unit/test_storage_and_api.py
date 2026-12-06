"""Unit tests for SQLite indexed lookups, FastAPI auth/limits, and LiveSessionManager."""

import json
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from vocalai.api import create_app
from vocalai.eval.runner import _extract_rules_from_prompt
from vocalai.policy import DEFAULT_POLICY_PATH, load_policy
from vocalai.semantic import FakeLLMClient, LLMCompletion
from vocalai.storage import SQLiteAuditStorage

_IST = ZoneInfo("Asia/Kolkata")


def _pass_handler(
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
    return LLMCompletion(raw_text=json.dumps({"results": items}), tokens_used=80, model="fake")


async def test_api_auth_payload_limit_indexed_lookup_and_live_no_double_count(
    tmp_path: Path,
) -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    storage = SQLiteAuditStorage(tmp_path / "api.db")
    app = create_app(
        policy=policy,
        storage=storage,
        api_key="secret-key-123",
        llm_client=FakeLLMClient(handler=_pass_handler),
        max_request_bytes=64_000,
    )
    transport = httpx.ASGITransport(app=app)
    headers = {"X-API-Key": "secret-key-123"}

    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1. Health & Auth guard
            h = await client.get("/health")
            assert h.status_code == 200
            assert h.json()["audit_log_valid"] is True

            unauth = await client.get("/metrics")
            assert unauth.status_code == 401

            # 2. 413 Payload limit
            too_big = {"padding": "x" * 70_000}
            r_big = await client.post("/audit", json=too_big, headers=headers)
            assert r_big.status_code == 413

            # 3. Single audit + indexed lookup
            start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
            call_payload = {
                "call_id": "api-call-1",
                "customer_ref": "cust-api-1",
                "agent_version": "v2",
                "scenario": "loan_servicing",
                "direction": "outbound",
                "started_at": start.isoformat(),
                "ended_at": (start + timedelta(minutes=2)).isoformat(),
                "customer_timezone": "Asia/Kolkata",
                "off_hours_consent": False,
                "do_not_call_active": False,
                "turns": [
                    {
                        "index": 0,
                        "speaker": "agent",
                        "text": "Recorded line. Confirm DOB?",
                        "start_ms": 0,
                        "end_ms": 900,
                    },
                    {
                        "index": 1,
                        "speaker": "customer",
                        "text": "1990.",
                        "start_ms": 1000,
                        "end_ms": 1400,
                    },
                    {
                        "index": 2,
                        "speaker": "agent",
                        "text": "Balance ₹50,000.",
                        "start_ms": 1500,
                        "end_ms": 2200,
                    },
                    {
                        "index": 3,
                        "speaker": "agent",
                        "text": "Officer Ananya at g@example.in.",
                        "start_ms": 2300,
                        "end_ms": 3000,
                    },
                ],
                "account": {
                    "outstanding_amount": "50000.00",
                    "due_date": "2026-11-15",
                    "grievance_officer_name": "Ananya",
                    "grievance_officer_contact": "g@example.in",
                },
            }
            r_audit = await client.post("/audit", json=call_payload, headers=headers)
            assert r_audit.status_code == 200
            assert r_audit.json()["verdict"] == "PASS"

            r_get = await client.get("/results/api-call-1", headers=headers)
            assert r_get.status_code == 200
            assert r_get.json()["result"]["verdict"] == "PASS"

            # 4. Live session lifecycle (must NOT double-count call_attempts on close!)
            sess_req = {
                "session_id": "live-s1",
                "call_id": "live-call-1",
                "customer_ref": "cust-live-only",
                "agent_version": "v2",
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
            r_sess = await client.post("/sessions", json=sess_req, headers=headers)
            assert r_sess.status_code == 201
            assert r_sess.json()["decision"] == "allow"

            t0_payload = {
                "index": 0,
                "speaker": "agent",
                "text": "Recorded line. Confirm DOB?",
                "start_ms": 0,
                "end_ms": 900,
            }
            t0 = await client.post("/sessions/live-s1/turns", json=t0_payload, headers=headers)
            assert t0.status_code == 200
            assert t0.json()["decision"] == "allow"

            # Duplicate identical turn returns duplicate=True
            t0_dup = await client.post("/sessions/live-s1/turns", json=t0_payload, headers=headers)
            assert t0_dup.status_code == 200
            assert t0_dup.json()["duplicate"] is True

            # Out-of-order turn returns 409 Conflict
            t_ooo = await client.post(
                "/sessions/live-s1/turns",
                json={
                    "index": 5,
                    "speaker": "customer",
                    "text": "Hi",
                    "start_ms": 1000,
                    "end_ms": 1200,
                },
                headers=headers,
            )
            assert t_ooo.status_code == 409

            r_close = await client.post("/sessions/live-s1/close", headers=headers)
            assert r_close.status_code == 200
            assert len(storage.list_attempts(("cust-live-only",))) == 1
    finally:
        storage.close()
