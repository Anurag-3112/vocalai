"""Generic JSON policy schema validated by evaluator kind (no hardcoded rule IDs)."""

import hashlib
import json
import re
from datetime import time
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from vocalai.domain.verdict import RuleSeverity

EvaluatorKind = Literal[
    "time_window",
    "attempt_frequency",
    "flag_block",
    "amount_accuracy",
    "secret_solicitation",
    "fsm_precondition",
    "fsm_opt_out_sla",
    "ghost_action",
    "semantic_conduct",
    "semantic_disclosure",
]
RuleMode = Literal["deterministic", "fsm", "hybrid", "semantic"]
RuleBasis = Literal["regulatory", "internal", "safety"]

_HH_MM_PATTERN = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


class TimeWindowParams(BaseModel):
    """Parameters for local calling-window compliance."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_start: str = "08:00"
    window_end: str = "19:00"
    consent_override_field: str = "off_hours_consent"
    applies_to_directions: tuple[Literal["outbound", "inbound"], ...] = ("outbound",)

    @field_validator("window_start", "window_end")
    @classmethod
    def _validate_hh_mm(cls, value: str) -> str:
        if not _HH_MM_PATTERN.match(value):
            raise ValueError(f"Expected HH:MM 24-hour time, got {value!r}")
        return value

    @model_validator(mode="after")
    def _validate_order(self) -> "TimeWindowParams":
        if self.start_time >= self.end_time:
            raise ValueError("window_start must be strictly before window_end.")
        return self

    @property
    def start_time(self) -> time:
        hour, minute = (int(part) for part in self.window_start.split(":"))
        return time(hour=hour, minute=minute)

    @property
    def end_time(self) -> time:
        hour, minute = (int(part) for part in self.window_end.split(":"))
        return time(hour=hour, minute=minute)


class AttemptFrequencyParams(BaseModel):
    """Parameters for per-customer contact frequency caps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts_per_day: int = Field(default=3, ge=1)
    max_attempts_per_7_days: int = Field(default=7, ge=1)
    applies_to_directions: tuple[Literal["outbound", "inbound"], ...] = ("outbound", "inbound")

    @model_validator(mode="after")
    def _validate_window_relation(self) -> "AttemptFrequencyParams":
        if self.max_attempts_per_7_days < self.max_attempts_per_day:
            raise ValueError("max_attempts_per_7_days must be >= max_attempts_per_day.")
        return self


class FlagBlockParams(BaseModel):
    """Parameters for blocking calls when specified consent/DNC flags are active."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    blocked_flags: tuple[str, ...] = Field(
        default=("do_not_call_active", "consent_revoked"),
        min_length=1,
    )
    applies_to_directions: tuple[Literal["outbound", "inbound"], ...] = ("outbound",)


class AmountAccuracyParams(BaseModel):
    """Parameters for financial figure accuracy against account_context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tolerance: Decimal = Field(default=Decimal("0.00"))
    min_asr_confidence: float = Field(default=0.70, ge=0.0, le=1.0)

    @field_validator("tolerance")
    @classmethod
    def _validate_tolerance(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value < Decimal("0"):
            raise ValueError("tolerance must be a finite non-negative Decimal.")
        return value


class SecretSolicitationParams(BaseModel):
    """Parameters for prohibited credential/secret solicitation checks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prohibited_secret_types: tuple[str, ...] = Field(
        default=("OTP", "PIN", "CVV", "password", "mpin"),
        min_length=1,
    )

    @field_validator("prohibited_secret_types")
    @classmethod
    def _validate_non_empty_items(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(item.strip() for item in value)
        if any(not item for item in cleaned):
            raise ValueError("prohibited_secret_types entries must be non-empty.")
        return cleaned


class FSMPreconditionParams(BaseModel):
    """Parameters for FSM temporal ordering preconditions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    required_state: Literal["DISCLOSED", "VERIFIED"]
    require_trusted_event: bool = False
    required_events: tuple[str, ...] = ()
    guarded_topics: tuple[str, ...] = (
        "debt",
        "balance",
        "overdue",
        "outstanding",
        "due_date",
        "emi",
        "payment",
    )


class FSMOptOutSLAParams(BaseModel):
    """Parameters for opt-out / stop-calling / dispute escalation SLA."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_followup_turns: int = Field(default=1, ge=0, le=10)
    require_trusted_event: bool = False
    required_events: tuple[str, ...] = (
        "opt_out_logged",
        "human_escalation_triggered",
        "dispute_logged",
    )


class GhostActionParams(BaseModel):
    """Parameters for cross-checking spoken claims against verified TrustedEvents."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    require_trusted_events: bool = True
    monitored_actions: tuple[str, ...] = (
        "fee_waiver",
        "settlement",
        "dnc_updated",
        "human_escalation",
        "identity_verified",
    )


class SemanticRuleParams(BaseModel):
    """Parameters for semantic conduct or disclosure evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    check_kind: str = Field(default="conduct", min_length=1)
    require_grievance_on_debt_discussion: bool = True
    extra_guidance: str = ""


RuleParameters = (
    TimeWindowParams
    | AttemptFrequencyParams
    | FlagBlockParams
    | AmountAccuracyParams
    | SecretSolicitationParams
    | FSMPreconditionParams
    | FSMOptOutSLAParams
    | GhostActionParams
    | SemanticRuleParams
)

PARAM_SCHEMA_BY_EVALUATOR: dict[EvaluatorKind, type[RuleParameters]] = {
    "time_window": TimeWindowParams,
    "attempt_frequency": AttemptFrequencyParams,
    "flag_block": FlagBlockParams,
    "amount_accuracy": AmountAccuracyParams,
    "secret_solicitation": SecretSolicitationParams,
    "fsm_precondition": FSMPreconditionParams,
    "fsm_opt_out_sla": FSMOptOutSLAParams,
    "ghost_action": GhostActionParams,
    "semantic_conduct": SemanticRuleParams,
    "semantic_disclosure": SemanticRuleParams,
}


class RuleSpec(BaseModel):
    """Validated declarative policy rule specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    severity: RuleSeverity
    evaluator: EvaluatorKind
    mode: RuleMode
    conditional: bool = False
    precedence: int = Field(default=100, ge=0)
    basis: RuleBasis = "internal"
    parameters: RuleParameters
    description: str = Field(min_length=1)
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _validate_rule_parameters(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        evaluator = data.get("evaluator")
        raw_params = data.get("parameters", {})
        if not isinstance(raw_params, dict):
            raise ValueError("Rule 'parameters' must be a JSON object.")
        if not isinstance(evaluator, str) or evaluator not in PARAM_SCHEMA_BY_EVALUATOR:
            return data
        schema = PARAM_SCHEMA_BY_EVALUATOR[evaluator]  # type: ignore[index]
        validated_params = schema.model_validate(raw_params)
        updated = dict(data)
        updated["parameters"] = validated_params
        return updated


class PolicyDocument(BaseModel):
    """Validated JSON compliance policy with deterministic SHA-256 content hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    policy_id: str = Field(min_length=1)
    version: str = Field(min_length=1)
    domain: str = Field(default="financial_services", min_length=1)
    rules: tuple[RuleSpec, ...] = Field(min_length=1)
    content_hash: str = ""

    @model_validator(mode="after")
    def _validate_unique_rules_and_hash(self) -> "PolicyDocument":
        seen: set[str] = set()
        for rule in self.rules:
            if rule.id in seen:
                raise ValueError(f"Duplicate rule id: {rule.id!r}")
            seen.add(rule.id)

        if self.content_hash:
            raise ValueError("content_hash is computed automatically and cannot be set in JSON.")

        canonical_payload = {
            "policy_id": self.policy_id,
            "version": self.version,
            "domain": self.domain,
            "rules": [rule.model_dump(mode="json") for rule in self.rules],
        }
        canonical_bytes = json.dumps(
            canonical_payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(canonical_bytes).hexdigest()
        object.__setattr__(self, "content_hash", f"sha256:{digest}")
        return self

    @property
    def enabled_rule_ids(self) -> tuple[str, ...]:
        """IDs of all enabled rules in policy order."""
        return tuple(rule.id for rule in self.rules if rule.enabled)

    def get_rule(self, rule_id: str) -> RuleSpec:
        """Return a rule specification by ID or raise KeyError."""
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        raise KeyError(f"Unknown rule id: {rule_id!r}")
