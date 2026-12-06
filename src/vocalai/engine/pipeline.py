"""Bounded async AuditEngine orchestrating deterministic, FSM, semantic, and storage layers."""

import asyncio
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from vocalai.domain.models import (
    ConversationRecord,
    RejectedRecord,
    compute_call_hash,
    parse_conversation_record,
)
from vocalai.domain.verdict import (
    AuditResult,
    FSMTrace,
    RuleResult,
    Verdict,
    aggregate,
)
from vocalai.engine.risk import compute_risk_score
from vocalai.evaluators import (
    AttemptRecord,
    EvalContext,
    InMemoryAttemptRepository,
    mask_sensitive_text,
    run_deterministic_evaluators,
)
from vocalai.fsm import run_fsm_evaluators
from vocalai.policy.models import PolicyDocument, RuleSpec
from vocalai.semantic import (
    PROMPT_VERSION,
    Clock,
    InMemoryLLMCache,
    LLMCache,
    LLMClient,
    SystemClock,
    evaluate_semantic_rules,
)
from vocalai.storage import AuditLookupKey, AuditStorage

logger = logging.getLogger("vocalai.engine")


class EngineConfig(BaseModel):
    """Execution settings for AuditEngine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    workers: int = Field(default=8, ge=1)
    queue_maxsize: int = Field(default=64, ge=1)
    skip_llm_on_authoritative_violation: bool = False
    prompt_version: str = Field(default=PROMPT_VERSION, min_length=1)
    model_name_when_unconfigured: str = Field(default="offline-baseline", min_length=1)


class BatchAuditSummary(BaseModel):
    """Conservation-checked summary of a batch audit execution (Invariant I6)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_id: str = Field(min_length=1)
    received: int = Field(ge=0)
    passed: int = Field(ge=0)
    violation: int = Field(ge=0)
    needs_review: int = Field(ge=0)
    rejected: int = Field(ge=0)
    results: tuple[AuditResult, ...]
    rejected_records: tuple[RejectedRecord, ...]


@dataclass(frozen=True, slots=True)
class _PendingWork:
    key: AuditLookupKey
    call: ConversationRecord
    fsm_trace: FSMTrace
    auth_results: tuple[RuleResult, ...]
    auth_retryable: bool
    risk_score: float


@dataclass(order=True, slots=True)
class _QueueItem:
    priority: float
    seq: int
    work: _PendingWork | None = field(compare=False)


def _merge_authoritative_and_semantic(
    auth_results: tuple[RuleResult, ...],
    sem_results: tuple[RuleResult, ...],
    *,
    sem_covered_rule_ids: set[str],
) -> tuple[RuleResult, ...]:
    merged: list[RuleResult] = []
    for rr in auth_results:
        # Never drop an authoritative deterministic/FSM VIOLATION (I2);
        # only replace uncertain NEEDS_REVIEW hybrid handoffs when semantic ran.
        if rr.rule_id in sem_covered_rule_ids and rr.verdict == Verdict.NEEDS_REVIEW:
            continue
        merged.append(rr)
    merged.extend(sem_results)
    return tuple(merged)


class AuditEngine:
    """Orchestrates validation, deterministic + FSM checks, semantic judging, and persistence."""

    def __init__(
        self,
        *,
        policy: PolicyDocument,
        storage: AuditStorage,
        llm_client: LLMClient | None = None,
        clock: Clock | None = None,
        cache: LLMCache | None = None,
        config: EngineConfig | None = None,
    ) -> None:
        self._policy = policy
        self._storage = storage
        self._llm_client = llm_client
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._cache: LLMCache = cache if cache is not None else InMemoryLLMCache()
        self._config = config if config is not None else EngineConfig()

    @property
    def effective_model_name(self) -> str:
        if self._llm_client is not None:
            return self._llm_client.model_name
        return self._config.model_name_when_unconfigured

    def _make_lookup_key(self, call: ConversationRecord, input_hash: str) -> AuditLookupKey:
        return AuditLookupKey(
            call_id=call.call_id,
            input_hash=input_hash,
            policy_id=self._policy.policy_id,
            policy_version=self._policy.version,
            model=self.effective_model_name,
            prompt_version=self._config.prompt_version,
        )

    def _select_semantic_rules(
        self,
        auth_results: tuple[RuleResult, ...],
    ) -> tuple[RuleSpec, ...]:
        by_id = {rr.rule_id: rr for rr in auth_results}
        selected: list[RuleSpec] = []
        for rule in self._policy.rules:
            if not rule.enabled:
                continue
            if rule.mode == "semantic":
                selected.append(rule)
            elif rule.mode == "hybrid":
                auth_rr = by_id.get(rule.id)
                if auth_rr is None or auth_rr.verdict == Verdict.NEEDS_REVIEW:
                    selected.append(rule)
        return tuple(selected)

    async def _process_work(
        self,
        work: _PendingWork,
        *,
        defer_llm_for_daily_budget: bool = False,
    ) -> tuple[AuditResult, bool]:
        started_monotonic = self._clock.now()
        try:
            sem_rules = self._select_semantic_rules(work.auth_results)
            has_auth_violation = any(rr.verdict == Verdict.VIOLATION for rr in work.auth_results)

            sem_results: tuple[RuleResult, ...] = ()
            tokens_used = 0
            sem_retryable = False
            sem_covered: set[str] = set()
            daily_budget_exhausted = False

            if sem_rules:
                if self._config.skip_llm_on_authoritative_violation and has_auth_violation:
                    sem_results = tuple(
                        RuleResult(
                            rule_id=rule.id,
                            verdict=Verdict.NEEDS_REVIEW,
                            severity=rule.severity,
                            evidence=(),
                            source="semantic_local",
                            confidence=0.0,
                            reason=(
                                "Skipped semantic LLM because authoritative stage "
                                "already found a violation."
                            ),
                        )
                        for rule in sem_rules
                    )
                    sem_covered = {rule.id for rule in sem_rules}
                elif defer_llm_for_daily_budget:
                    sem_results = tuple(
                        RuleResult(
                            rule_id=rule.id,
                            verdict=Verdict.NEEDS_REVIEW,
                            severity=rule.severity,
                            evidence=(),
                            source="semantic_local",
                            confidence=0.0,
                            reason="Daily LLM budget exhausted; safe to retry after quota resets.",
                        )
                        for rule in sem_rules
                    )
                    sem_retryable = True
                    sem_covered = {rule.id for rule in sem_rules}
                else:
                    outcome = await evaluate_semantic_rules(
                        work.call,
                        sem_rules,
                        policy_version=self._policy.version,
                        policy_hash=self._policy.content_hash,
                        input_hash=work.key.input_hash,
                        client=self._llm_client,
                        cache=self._cache,
                        prompt_version=self._config.prompt_version,
                    )
                    sem_results = outcome.rule_results
                    tokens_used = outcome.tokens_used
                    sem_retryable = outcome.is_retryable
                    daily_budget_exhausted = outcome.daily_budget_exhausted
                    sem_covered = {rule.id for rule in sem_rules}

            merged_results = _merge_authoritative_and_semantic(
                work.auth_results,
                sem_results,
                sem_covered_rule_ids=sem_covered,
            )
            verdict = aggregate(merged_results, self._policy.enabled_rule_ids)
            latency_ms = max(0.0, (self._clock.now() - started_monotonic) * 1000.0)
            audit_result = AuditResult(
                call_id=work.call.call_id,
                input_hash=work.key.input_hash,
                policy_id=self._policy.policy_id,
                policy_version=self._policy.version,
                policy_hash=self._policy.content_hash,
                verdict=verdict,
                fsm_trace=work.fsm_trace,
                rule_results=merged_results,
                latency_ms=round(latency_ms, 3),
                tokens_used=tokens_used,
            )
            is_retryable = work.auth_retryable or sem_retryable
            stored = self._storage.save_audit(
                work.key,
                audit_result,
                is_retryable=is_retryable,
                recorded_at=self._clock.utc_now(),
            )
            return stored.result, daily_budget_exhausted
        except Exception as exc:
            logger.exception(
                "Worker error auditing call_id=%s",
                mask_sensitive_text(work.call.call_id),
            )
            latency_ms = max(0.0, (self._clock.now() - started_monotonic) * 1000.0)
            fallback_results = tuple(
                RuleResult(
                    rule_id=rule.id,
                    verdict=Verdict.NEEDS_REVIEW,
                    severity=rule.severity,
                    evidence=(),
                    source="deterministic",
                    confidence=0.0,
                    reason=f"Pipeline worker failure ({type(exc).__name__}).",
                )
                for rule in self._policy.rules
                if rule.enabled
            )
            fallback = AuditResult(
                call_id=work.call.call_id,
                input_hash=work.key.input_hash,
                policy_id=self._policy.policy_id,
                policy_version=self._policy.version,
                policy_hash=self._policy.content_hash,
                verdict=aggregate(fallback_results, self._policy.enabled_rule_ids),
                fsm_trace=work.fsm_trace,
                rule_results=fallback_results,
                latency_ms=round(latency_ms, 3),
                tokens_used=0,
            )
            self._storage.save_audit(
                work.key,
                fallback,
                is_retryable=True,
                recorded_at=self._clock.utc_now(),
            )
            return fallback, False

    def _parse_item(
        self,
        raw_index: int,
        item: Mapping[str, object] | ConversationRecord | str,
    ) -> ConversationRecord | RejectedRecord:
        if isinstance(item, ConversationRecord):
            return item
        if isinstance(item, str):
            try:
                loaded = json.loads(item)
            except json.JSONDecodeError as exc:
                return RejectedRecord(
                    call_id=None,
                    raw_index=raw_index,
                    reason=f"Invalid JSON at line {raw_index + 1}: {exc.msg}",
                )
            if not isinstance(loaded, dict):
                return RejectedRecord(
                    call_id=None,
                    raw_index=raw_index,
                    reason=f"Expected JSON object at line {raw_index + 1}.",
                )
            return parse_conversation_record(loaded, raw_index=raw_index)
        return parse_conversation_record(item, raw_index=raw_index)

    async def audit_batch(
        self,
        raw_items: Sequence[Mapping[str, object] | ConversationRecord | str],
        *,
        batch_id: str | None = None,
        raw_index_offset: int = 0,
    ) -> BatchAuditSummary:
        """Audit a batch of raw records or JSON lines with backpressure and conservation."""
        resolved_batch_id = batch_id or (
            "batch-"
            + hashlib.sha256(
                f"{len(raw_items)}|{self._policy.content_hash}".encode()
            ).hexdigest()[:12]
        )
        now_utc = self._clock.utc_now()

        parsed_entries: list[ConversationRecord | RejectedRecord] = []
        valid_calls: list[ConversationRecord] = []
        rejected_records: list[RejectedRecord] = []

        for idx, raw_item in enumerate(raw_items):
            parsed = self._parse_item(raw_index_offset + idx, raw_item)
            parsed_entries.append(parsed)
            if isinstance(parsed, RejectedRecord):
                rejected_records.append(parsed)
                self._storage.record_rejected(
                    resolved_batch_id,
                    parsed,
                    recorded_at=now_utc,
                )
            else:
                valid_calls.append(parsed)

        if valid_calls:
            batch_attempts = tuple(
                AttemptRecord(
                    call_id=call.call_id,
                    customer_ref=call.customer_ref,
                    started_at=call.started_at,
                    input_hash=compute_call_hash(call),
                )
                for call in valid_calls
            )
            self._storage.record_attempts(batch_attempts)
            customer_refs = {call.customer_ref for call in valid_calls}
            prior_attempts = self._storage.list_attempts(customer_refs)
            attempt_repo = InMemoryAttemptRepository.from_calls(
                valid_calls,
                prior_attempts=prior_attempts,
            )
        else:
            attempt_repo = InMemoryAttemptRepository()

        base_ctx = EvalContext(attempt_repo=attempt_repo)

        completed_by_key: dict[AuditLookupKey, AuditResult] = {}
        pending_by_key: dict[AuditLookupKey, _PendingWork] = {}
        slot_keys: list[AuditLookupKey | None] = []

        for entry in parsed_entries:
            if isinstance(entry, RejectedRecord):
                slot_keys.append(None)
                continue
            input_hash = compute_call_hash(entry)
            key = self._make_lookup_key(entry, input_hash)
            slot_keys.append(key)

            if key in completed_by_key or key in pending_by_key:
                continue

            existing = self._storage.get_audit(key)
            if existing is not None and not existing.is_retryable:
                completed_by_key[key] = existing.result
                continue

            det_results = run_deterministic_evaluators(entry, self._policy, base_ctx)
            fsm_analysis, fsm_results = run_fsm_evaluators(entry, self._policy, base_ctx)
            auth_results = det_results + fsm_results
            auth_retryable = any(
                rr.verdict == Verdict.NEEDS_REVIEW
                and (
                    rr.reason.startswith("Evaluator execution error")
                    or rr.reason.startswith("FSM evaluator error")
                )
                for rr in auth_results
            )
            risk_score = compute_risk_score(entry, auth_results, fsm_analysis.trace)
            pending_by_key[key] = _PendingWork(
                key=key,
                call=entry,
                fsm_trace=fsm_analysis.trace,
                auth_results=auth_results,
                auth_retryable=auth_retryable,
                risk_score=risk_score,
            )

        if pending_by_key:
            ordered_work = sorted(
                pending_by_key.values(),
                key=lambda w: (-w.risk_score, w.call.call_id),
            )
            worker_count = min(self._config.workers, len(ordered_work))
            queue: asyncio.PriorityQueue[_QueueItem] = asyncio.PriorityQueue(
                maxsize=self._config.queue_maxsize
            )
            daily_budget_exhausted = asyncio.Event()

            async def _producer() -> None:
                seq = 0
                for work in ordered_work:
                    await queue.put(
                        _QueueItem(priority=-work.risk_score, seq=seq, work=work)
                    )
                    seq += 1
                for _ in range(worker_count):
                    await queue.put(
                        _QueueItem(priority=float("inf"), seq=seq, work=None)
                    )
                    seq += 1

            async def _worker() -> None:
                while True:
                    item = await queue.get()
                    try:
                        if item.work is None:
                            return
                        result, hit_daily_budget = await self._process_work(
                            item.work,
                            defer_llm_for_daily_budget=daily_budget_exhausted.is_set(),
                        )
                        completed_by_key[item.work.key] = result
                        if hit_daily_budget:
                            daily_budget_exhausted.set()
                    finally:
                        queue.task_done()

            async with asyncio.TaskGroup() as tg:
                tg.create_task(_producer())
                for _ in range(worker_count):
                    tg.create_task(_worker())

        ordered_results: list[AuditResult] = []
        passed_count = 0
        violation_count = 0
        needs_review_count = 0

        for key_or_none in slot_keys:
            if key_or_none is None:
                continue
            result = completed_by_key[key_or_none]
            ordered_results.append(result)
            if result.verdict == Verdict.PASS:
                passed_count += 1
            elif result.verdict == Verdict.VIOLATION:
                violation_count += 1
            else:
                needs_review_count += 1

        return BatchAuditSummary(
            batch_id=resolved_batch_id,
            received=len(raw_items),
            passed=passed_count,
            violation=violation_count,
            needs_review=needs_review_count,
            rejected=len(rejected_records),
            results=tuple(ordered_results),
            rejected_records=tuple(rejected_records),
        )

    async def audit_jsonl_file(
        self,
        path: Path | str,
        *,
        batch_id: str | None = None,
        chunk_size: int = 5_000,
    ) -> BatchAuditSummary:
        """Stream non-empty lines from a JSONL file in bounded chunks (constant memory)."""
        file_path = Path(path)
        resolved_batch_id = batch_id or f"file:{file_path.name}"
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1.")

        total_received = 0
        total_passed = 0
        total_violation = 0
        total_needs_review = 0
        total_rejected = 0
        all_results: list[AuditResult] = []
        all_rejected: list[RejectedRecord] = []

        chunk: list[str] = []
        raw_offset = 0

        with file_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                chunk.append(stripped)
                if len(chunk) >= chunk_size:
                    part = await self.audit_batch(
                        chunk,
                        batch_id=resolved_batch_id,
                        raw_index_offset=raw_offset,
                    )
                    raw_offset += len(chunk)
                    total_received += part.received
                    total_passed += part.passed
                    total_violation += part.violation
                    total_needs_review += part.needs_review
                    total_rejected += part.rejected
                    all_results.extend(part.results)
                    all_rejected.extend(part.rejected_records)
                    chunk.clear()

        if chunk:
            part = await self.audit_batch(
                chunk,
                batch_id=resolved_batch_id,
                raw_index_offset=raw_offset,
            )
            total_received += part.received
            total_passed += part.passed
            total_violation += part.violation
            total_needs_review += part.needs_review
            total_rejected += part.rejected
            all_results.extend(part.results)
            all_rejected.extend(part.rejected_records)

        return BatchAuditSummary(
            batch_id=resolved_batch_id,
            received=total_received,
            passed=total_passed,
            violation=total_violation,
            needs_review=total_needs_review,
            rejected=total_rejected,
            results=tuple(all_results),
            rejected_records=tuple(all_rejected),
        )
