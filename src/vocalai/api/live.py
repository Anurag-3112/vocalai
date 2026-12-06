"""Bounded live session manager for turn-by-turn guardrail evaluation."""

import asyncio
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from vocalai.api.schemas import (
    CloseSessionResponse,
    CreateSessionRequest,
    CreateSessionResponse,
    LiveDecision,
    TurnDecisionResponse,
    TurnSubmissionRequest,
)
from vocalai.domain.models import AccountContext, ConversationRecord, TrustedEvent, Turn
from vocalai.domain.verdict import AuditResult, RuleResult, Verdict, aggregate
from vocalai.engine import AuditEngine
from vocalai.evaluators import (
    EvalContext,
    InMemoryAttemptRepository,
    run_deterministic_evaluators,
)
from vocalai.fsm import run_fsm_evaluators
from vocalai.policy.models import PolicyDocument, RuleSpec
from vocalai.semantic import Clock, LLMCache, LLMClient, SystemClock, evaluate_semantic_rules

_METADATA_EVALUATORS = frozenset({"time_window", "attempt_frequency", "flag_block"})
_INCREMENTAL_FSM_EVALUATORS = frozenset({"fsm_precondition", "ghost_action"})


class SessionNotFoundError(KeyError):
    """Raised when a live session_id does not exist."""


class SessionConflictError(ValueError):
    """Raised on duplicate session ID, conflicting turn, out-of-order turn, or closed session."""


@dataclass(slots=True)
class _LiveSession:
    session_id: str
    call_id: str
    customer_ref: str
    agent_version: str
    scenario: str
    direction: Literal["outbound", "inbound"]
    started_at: datetime
    customer_timezone: str
    off_hours_consent: bool
    do_not_call_active: bool
    consent_revoked: bool
    account: AccountContext
    turns: list[Turn] = field(default_factory=list)
    trusted_events: list[TrustedEvent] = field(default_factory=list)
    events_by_turn: dict[int, tuple[TrustedEvent, ...]] = field(default_factory=dict)
    decisions: dict[int, TurnDecisionResponse] = field(default_factory=dict)
    closed: bool = False
    closed_result: AuditResult | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _verdict_to_decision(verdict: Verdict) -> LiveDecision:
    if verdict == Verdict.VIOLATION:
        return "block"
    if verdict == Verdict.NEEDS_REVIEW:
        return "escalate"
    return "allow"


class LiveSessionManager:
    """Manages active live sessions with bounded capacity and non-duplicating attempt tracking."""

    def __init__(
        self,
        *,
        policy: PolicyDocument,
        engine: AuditEngine,
        llm_client: LLMClient | None = None,
        cache: LLMCache | None = None,
        clock: Clock | None = None,
        turn_timeout_seconds: float = 2.0,
        max_sessions: int = 1_000,
    ) -> None:
        self._policy = policy
        self._storage = engine._storage
        self._engine = engine
        self._llm_client = llm_client
        self._cache = cache
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._turn_timeout_seconds = turn_timeout_seconds
        self._max_sessions = max(1, max_sessions)
        self._sessions: OrderedDict[str, _LiveSession] = OrderedDict()
        self._sessions_lock = asyncio.Lock()

    def _evict_if_full_locked(self) -> None:
        while len(self._sessions) >= self._max_sessions:
            # Prefer evicting oldest closed session first, else oldest session.
            closed_key = next(
                (sid for sid, sess in self._sessions.items() if sess.closed),
                None,
            )
            if closed_key is not None:
                del self._sessions[closed_key]
            else:
                self._sessions.popitem(last=False)

    async def create_session(self, req: CreateSessionRequest) -> CreateSessionResponse:
        """Create a live session and evaluate initial metadata rules without double-counting."""
        try:
            ZoneInfo(req.customer_timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Invalid IANA timezone: {req.customer_timezone!r}") from exc

        session_id = req.session_id or uuid.uuid4().hex
        initial_call = ConversationRecord(
            call_id=req.call_id,
            customer_ref=req.customer_ref,
            agent_version=req.agent_version,
            scenario=req.scenario,
            direction=req.direction,
            started_at=req.started_at,
            ended_at=req.started_at,
            customer_timezone=req.customer_timezone,
            off_hours_consent=req.off_hours_consent,
            do_not_call_active=req.do_not_call_active,
            consent_revoked=req.consent_revoked,
            turns=(),
            trusted_events=(),
            account=req.account,
        )

        async with self._sessions_lock:
            if session_id in self._sessions:
                raise SessionConflictError(f"Session {session_id!r} already exists.")
            self._evict_if_full_locked()
            session = _LiveSession(
                session_id=session_id,
                call_id=req.call_id,
                customer_ref=req.customer_ref,
                agent_version=req.agent_version,
                scenario=req.scenario,
                direction=req.direction,
                started_at=req.started_at,
                customer_timezone=req.customer_timezone,
                off_hours_consent=req.off_hours_consent,
                do_not_call_active=req.do_not_call_active,
                consent_revoked=req.consent_revoked,
                account=req.account,
            )
            self._sessions[session_id] = session

        # Evaluate against stored history + this call in-memory (persisted once on close).
        prior = self._storage.list_attempts((req.customer_ref,))
        attempt_repo = InMemoryAttemptRepository.from_calls(
            (initial_call,),
            prior_attempts=prior,
        )
        det_results = run_deterministic_evaluators(
            initial_call,
            self._policy,
            EvalContext(attempt_repo=attempt_repo),
        )
        metadata_rule_ids = [
            r.id for r in self._policy.rules if r.enabled and r.evaluator in _METADATA_EVALUATORS
        ]
        metadata_results = tuple(rr for rr in det_results if rr.rule_id in set(metadata_rule_ids))
        verdict = aggregate(metadata_results, metadata_rule_ids)
        decision = _verdict_to_decision(verdict)
        reasons = tuple(
            f"{rr.rule_id}: {rr.reason}" for rr in metadata_results if rr.verdict != Verdict.PASS
        )
        return CreateSessionResponse(
            session_id=session_id,
            call_id=req.call_id,
            status="active",
            decision=decision,
            reasons=reasons,
        )

    def _build_call_snapshot(
        self,
        session: _LiveSession,
        turns: tuple[Turn, ...],
        trusted_events: tuple[TrustedEvent, ...],
    ) -> ConversationRecord:
        last_ms = max((t.end_ms for t in turns), default=0)
        ended_at = session.started_at + timedelta(milliseconds=last_ms)
        return ConversationRecord(
            call_id=session.call_id,
            customer_ref=session.customer_ref,
            agent_version=session.agent_version,
            scenario=session.scenario,
            direction=session.direction,
            started_at=session.started_at,
            ended_at=ended_at,
            customer_timezone=session.customer_timezone,
            off_hours_consent=session.off_hours_consent,
            do_not_call_active=session.do_not_call_active,
            consent_revoked=session.consent_revoked,
            turns=turns,
            trusted_events=trusted_events,
            account=session.account,
        )

    async def submit_turn(
        self,
        session_id: str,
        req: TurnSubmissionRequest,
    ) -> TurnDecisionResponse:
        """Evaluate a proposed turn safely, handling duplicates, ordering, and timeouts."""
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Unknown session_id {session_id!r}.")

        async with session.lock:
            if session.closed:
                raise SessionConflictError(f"Session {session_id!r} is already closed.")

            new_turn = Turn(
                index=req.index,
                speaker=req.speaker,
                text=req.text,
                start_ms=req.start_ms,
                end_ms=req.end_ms,
                asr_confidence=req.asr_confidence,
            )

            expected_idx = len(session.turns)
            if req.index < expected_idx:
                existing_turn = session.turns[req.index]
                existing_events = session.events_by_turn.get(req.index, ())
                if existing_turn == new_turn and existing_events == req.trusted_events:
                    return session.decisions[req.index].model_copy(update={"duplicate": True})
                raise SessionConflictError(
                    f"Conflicting duplicate turn at index {req.index}."
                )

            if req.index > expected_idx:
                raise SessionConflictError(
                    f"Out-of-order turn: expected index {expected_idx}, got {req.index}."
                )

            candidate_turns = (*session.turns, new_turn)
            candidate_events = (*session.trusted_events, *req.trusted_events)
            candidate_call = self._build_call_snapshot(
                session,
                candidate_turns,
                candidate_events,
            )

            if new_turn.speaker == "customer":
                decision_resp = TurnDecisionResponse(
                    session_id=session_id,
                    turn_index=req.index,
                    decision="allow",
                    verdict=Verdict.PASS,
                    duplicate=False,
                    reasons=(),
                    rule_results=(),
                )
                session.turns.append(new_turn)
                session.trusted_events.extend(req.trusted_events)
                session.events_by_turn[req.index] = req.trusted_events
                session.decisions[req.index] = decision_resp
                return decision_resp

            prior = self._storage.list_attempts((session.customer_ref,))
            attempt_repo = InMemoryAttemptRepository.from_calls(
                (candidate_call,),
                prior_attempts=prior,
            )
            ctx = EvalContext(attempt_repo=attempt_repo)
            det_results = run_deterministic_evaluators(candidate_call, self._policy, ctx)
            _, fsm_results = run_fsm_evaluators(candidate_call, self._policy, ctx)

            # In incremental turn mode, avoid blocking on end-of-call-only FSM checks
            # unless a concrete VIOLATION occurred; evaluate immediate turn-level rules.
            auth_results = tuple(
                rr
                for rr in (det_results + fsm_results)
                if not (rr.verdict == Verdict.NEEDS_REVIEW and rr.source == "fsm")
            )

            auth_by_id = {rr.rule_id: rr for rr in auth_results}
            sem_rules: list[RuleSpec] = []
            for rule in self._policy.rules:
                if not rule.enabled:
                    continue
                if rule.evaluator in _INCREMENTAL_FSM_EVALUATORS:
                    continue
                if rule.mode == "semantic":
                    sem_rules.append(rule)
                elif rule.mode == "hybrid":
                    ar = auth_by_id.get(rule.id)
                    if ar is None or ar.verdict == Verdict.NEEDS_REVIEW:
                        sem_rules.append(rule)

            sem_results: tuple[RuleResult, ...] = ()
            sem_covered = {rule.id for rule in sem_rules}
            if sem_rules and self._llm_client is not None:
                from vocalai.domain.models import compute_call_hash

                try:
                    outcome = await asyncio.wait_for(
                        evaluate_semantic_rules(
                            candidate_call,
                            sem_rules,
                            policy_version=self._policy.version,
                            policy_hash=self._policy.content_hash,
                            input_hash=compute_call_hash(candidate_call),
                            client=self._llm_client,
                            cache=self._cache,
                        ),
                        timeout=self._turn_timeout_seconds,
                    )
                    sem_results = outcome.rule_results
                except TimeoutError:
                    sem_results = tuple(
                        RuleResult(
                            rule_id=rule.id,
                            verdict=Verdict.NEEDS_REVIEW,
                            severity=rule.severity,
                            evidence=(),
                            source="semantic_llm",
                            confidence=0.0,
                            reason=(
                                "Live semantic check exceeded "
                                f"{self._turn_timeout_seconds}s timeout."
                            ),
                        )
                        for rule in sem_rules
                    )
            elif sem_rules:
                # Offline live turn: run local baseline; escalate uncertain checks.
                from vocalai.semantic.local_baseline import evaluate_local_semantic_baseline

                local_list: list[RuleResult] = []
                for rule in sem_rules:
                    local_hit = evaluate_local_semantic_baseline(candidate_call, rule)
                    if local_hit is not None:
                        local_list.append(local_hit)
                    else:
                        local_list.append(
                            RuleResult(
                                rule_id=rule.id,
                                verdict=Verdict.NEEDS_REVIEW,
                                severity=rule.severity,
                                evidence=(),
                                source="semantic_local",
                                confidence=0.0,
                                reason="Live semantic LLM unconfigured; fail-closed escalate.",
                            )
                        )
                sem_results = tuple(local_list)

            merged = [
                rr
                for rr in auth_results
                if not (rr.rule_id in sem_covered and rr.verdict == Verdict.NEEDS_REVIEW)
            ]
            merged.extend(sem_results)
            merged_tuple = tuple(merged)

            evaluated_ids = {rr.rule_id for rr in merged_tuple}
            verdict = aggregate(merged_tuple, evaluated_ids)
            decision = _verdict_to_decision(verdict)
            reasons = tuple(
                f"{rr.rule_id}: {rr.reason}" for rr in merged_tuple if rr.verdict != Verdict.PASS
            )

            decision_resp = TurnDecisionResponse(
                session_id=session_id,
                turn_index=req.index,
                decision=decision,
                verdict=verdict,
                duplicate=False,
                reasons=reasons,
                rule_results=merged_tuple,
            )
            session.turns.append(new_turn)
            session.trusted_events.extend(req.trusted_events)
            session.events_by_turn[req.index] = req.trusted_events
            session.decisions[req.index] = decision_resp
            return decision_resp

    async def close_session(self, session_id: str) -> CloseSessionResponse:
        """Finalize a live session and persist one canonical AuditResult via AuditEngine."""
        session = self._sessions.get(session_id)
        if session is None:
            raise SessionNotFoundError(f"Unknown session_id {session_id!r}.")

        async with session.lock:
            if session.closed and session.closed_result is not None:
                return CloseSessionResponse(
                    session_id=session_id,
                    call_id=session.call_id,
                    status="closed",
                    audit_result=session.closed_result,
                )

            final_call = self._build_call_snapshot(
                session,
                tuple(session.turns),
                tuple(session.trusted_events),
            )
            summary = await self._engine.audit_batch(
                [final_call],
                batch_id=f"session:{session_id}",
            )
            audit_result = summary.results[0]
            session.closed = True
            session.closed_result = audit_result
            return CloseSessionResponse(
                session_id=session_id,
                call_id=session.call_id,
                status="closed",
                audit_result=audit_result,
            )
