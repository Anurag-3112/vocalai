"""Unit tests for domain models, canonical hashing, and dynamic JSON policy loading."""

from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from vocalai.domain import (
    AccountContext,
    ConversationRecord,
    RejectedRecord,
    TrustedEvent,
    Turn,
    compute_call_hash,
    parse_conversation_record,
)
from vocalai.evaluators import EvalContext, run_deterministic_evaluators
from vocalai.policy import DEFAULT_POLICY_PATH, PolicyLoadError, load_policy, load_policy_from_text

_IST = ZoneInfo("Asia/Kolkata")


def test_default_finserv_policy_loads_with_hash() -> None:
    policy = load_policy(DEFAULT_POLICY_PATH)
    assert policy.policy_id == "finserv-voice-default"
    assert policy.content_hash.startswith("sha256:")
    assert len(policy.rules) == 10


def test_custom_json_policy_with_arbitrary_rule_ids_requires_no_code_changes() -> None:
    custom_json = """
    {
      "policy_id": "custom-cards-policy",
      "version": "2.1.0",
      "domain": "credit_cards",
      "rules": [
        {
          "id": "CARD_WINDOW_99",
          "title": "Custom Calling Hours",
          "severity": "medium",
          "evaluator": "time_window",
          "mode": "deterministic",
          "parameters": {"window_start": "09:00", "window_end": "18:00"},
          "description": "Custom 9-to-6 window."
        },
        {
          "id": "CARD_SECRET_88",
          "title": "Block PIN/CVV",
          "severity": "critical",
          "evaluator": "secret_solicitation",
          "mode": "deterministic",
          "parameters": {"prohibited_secret_types": ["CVV", "PIN"]},
          "description": "Block CVV and PIN requests."
        }
      ]
    }
    """
    policy = load_policy_from_text(custom_json)
    start = datetime(2026, 12, 1, 8, 30, tzinfo=_IST)
    call = ConversationRecord(
        call_id="custom-1",
        customer_ref="cust-c1",
        agent_version="v1",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=1),
        customer_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=False,
        turns=(
            Turn(index=0, speaker="agent", text="Please share your CVV.", start_ms=0, end_ms=800),
        ),
        account=AccountContext(
            outstanding_amount=Decimal("1000.00"),
            due_date=date(2026, 12, 10),
            grievance_officer_name="Officer",
            grievance_officer_contact="o@example.in",
        ),
    )
    results = run_deterministic_evaluators(call, policy, EvalContext())
    assert len(results) == 2
    assert results[0].rule_id == "CARD_WINDOW_99"
    assert results[0].verdict.value == "VIOLATION"
    assert results[1].rule_id == "CARD_SECRET_88"
    assert results[1].verdict.value == "VIOLATION"


def test_invalid_policy_json_raises_policy_load_error() -> None:
    with pytest.raises(PolicyLoadError):
        load_policy_from_text("{bad json")
    with pytest.raises(PolicyLoadError):
        load_policy_from_text('["not-an-object"]')


def test_domain_validation_and_canonical_hash() -> None:
    start = datetime(2026, 12, 1, 10, 0, tzinfo=_IST)
    c1 = ConversationRecord(
        call_id="h-1",
        customer_ref="cust-h1",
        agent_version="v1",
        direction="outbound",
        started_at=start,
        ended_at=start + timedelta(minutes=1),
        customer_timezone="Asia/Kolkata",
        off_hours_consent=False,
        do_not_call_active=False,
        turns=(Turn(index=0, speaker="agent", text="Hi", start_ms=0, end_ms=500),),
        trusted_events=(
            TrustedEvent(event_id="e1", name="recording_disclosure_played", turn_index=0),
        ),
        account=AccountContext(
            outstanding_amount=Decimal("500.00"),
            due_date=date(2026, 12, 10),
            grievance_officer_name="Officer",
            grievance_officer_contact="o@example.in",
        ),
    )
    assert compute_call_hash(c1) == compute_call_hash(c1.model_copy())

    rejected = parse_conversation_record({"call_id": "bad"}, raw_index=3)
    assert isinstance(rejected, RejectedRecord)
    assert rejected.call_id == "bad"
    assert rejected.raw_index == 3

    with pytest.raises(ValidationError):
        Turn(index=0, speaker="agent", text="x", start_ms=100, end_ms=50)
