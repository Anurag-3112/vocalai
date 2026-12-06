"""Resumable evaluation runner across dev, heldout, and adversarial splits."""

import argparse
import asyncio
import json
import os
import platform
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from vocalai.config import Settings, load_settings
from vocalai.datagen.generator import CallLabel
from vocalai.domain.models import ConversationRecord
from vocalai.engine import AuditEngine, EngineConfig
from vocalai.eval.cache import SQLiteLLMCache
from vocalai.eval.capacity import CapacityEstimate, CapacityInputs, calculate_capacity
from vocalai.eval.metrics import SplitEvalReport, evaluate_split_metrics
from vocalai.policy import DEFAULT_POLICY_PATH, PolicyDocument, load_policy
from vocalai.semantic import (
    BudgetConfig,
    BudgetLimiter,
    CircuitBreaker,
    FakeLLMClient,
    GeminiClient,
    LLMClient,
    LLMCompletion,
)
from vocalai.storage import SQLiteAuditStorage

EvalMode = Literal["auto", "gemini", "simulate"]


class HardwareInfo(BaseModel):
    """Measured runtime hardware and environment metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    platform: str
    machine: str
    python_version: str
    cpu_count: int = Field(ge=1)


class EvalRunReport(BaseModel):
    """Complete evaluation report across dev, heldout, and optional adversarial splits."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    llm_mode: Literal["gemini", "gemini_unconfigured_fail_closed", "simulated_fake_llm"]
    simulated: bool
    policy_id: str
    policy_version: str
    policy_hash: str
    model_name: str
    seed: int
    hardware: HardwareInfo
    config: dict[str, object]
    splits: tuple[SplitEvalReport, ...]
    adversarial_status: str
    capacity_projection: CapacityEstimate


def collect_hardware_info() -> HardwareInfo:
    """Collect measured platform and CPU metadata."""
    return HardwareInfo(
        platform=platform.platform(),
        machine=platform.machine() or "unknown",
        python_version=platform.python_version(),
        cpu_count=max(1, os.cpu_count() or 1),
    )


def _load_split_files(
    calls_path: Path,
    labels_path: Path,
) -> tuple[list[ConversationRecord], list[CallLabel]]:
    calls = [
        ConversationRecord.model_validate_json(line)
        for line in calls_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    labels = [
        CallLabel.model_validate_json(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return calls, labels


def _discover_adversarial_files(adv_dir: Path) -> tuple[Path, Path] | None:
    if not adv_dir.exists():
        return None
    for calls_name, labels_name in (
        ("adversarial_calls.jsonl", "adversarial_labels.jsonl"),
        ("adversarial.calls.jsonl", "adversarial.labels.jsonl"),
        ("calls.jsonl", "labels.jsonl"),
    ):
        cp = adv_dir / calls_name
        lp = adv_dir / labels_name
        if cp.exists() and lp.exists():
            return cp, lp
    return None


def _extract_rules_from_prompt(user_content: str) -> list[dict[str, Any]]:
    marker = "RULES TO EVALUATE:\n"
    if marker not in user_content:
        return []
    after = user_content.split(marker, 1)[1]
    raw_rules = after.split("\n\n", 1)[0].strip()
    try:
        parsed = json.loads(raw_rules)
        return parsed if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def _build_simulated_eval_client(model_name: str) -> FakeLLMClient:
    def _handler(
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
                "reason": "Simulated baseline judge.",
            }
            for r in rules
        ]
        return LLMCompletion(
            raw_text=json.dumps({"results": items}),
            tokens_used=350,
            model=model_name,
        )

    return FakeLLMClient(model=model_name, handler=_handler)


def format_eval_markdown(report: EvalRunReport) -> str:
    """Render an EvalRunReport as Markdown."""
    lines = ["# VocalAi Evaluation Report", ""]
    if report.simulated:
        lines.extend(
            [
                "> [!WARNING]",
                "> **SIMULATED**: External semantic LLM verdicts used `FakeLLMClient`.",
                "",
            ]
        )
    elif report.llm_mode == "gemini_unconfigured_fail_closed":
        lines.extend(
            [
                "> [!NOTE]",
                "> `GEMINI_API_KEY` was not configured. Deterministic, FSM, Ghost-Action, "
                "and local baseline rules executed; unverified semantic checks failed closed "
                "to `NEEDS_REVIEW` (Invariant I1).",
                "",
            ]
        )

    lines.extend(
        [
            "## Run Configuration & Hardware",
            "",
            f"- LLM Mode: `{report.llm_mode}` (`simulated={report.simulated}`)",
            f"- Model: `{report.model_name}`",
            f"- Policy: `{report.policy_id}` v`{report.policy_version}` (`{report.policy_hash}`)",
            f"- Seed: `{report.seed}`",
            f"- Hardware: `{report.hardware.platform}` ({report.hardware.cpu_count} CPUs, "
            f"Python {report.hardware.python_version})",
            f"- Adversarial Split: {report.adversarial_status}",
            "",
        ]
    )

    for split in report.splits:
        lines.extend(
            [
                f"## Split: `{split.split}` (n={split.total_calls})",
                "",
                f"- PASS: {split.passed_calls} | VIOLATION: {split.violation_calls} | "
                f"NEEDS_REVIEW: {split.needs_review_calls}",
                f"- Overall False-Pass Rate: {split.overall_false_pass.rate:.4f} "
                f"(95% CI [{split.overall_false_pass.ci_low:.4f}, "
                f"{split.overall_false_pass.ci_high:.4f}], "
                f"{split.overall_false_pass.numerator}/{split.overall_false_pass.denominator})",
                f"- Measured Tokens: total={split.total_tokens_used}, "
                f"mean/call={split.mean_tokens_per_call:.2f}",
                "",
                "| Rule | Viol Support | Precision (95% CI) | Recall (95% CI) | "
                "False-Pass (95% CI) | NEEDS_REVIEW (95% CI) |",
                "| --- | ---: | --- | --- | --- | --- |",
            ]
        )
        for r in split.per_rule:
            lines.append(
                f"| {r.rule_id} | {r.support_violation} | "
                f"{r.precision.rate:.3f} [{r.precision.ci_low:.3f}, {r.precision.ci_high:.3f}] "
                f"(n={r.precision.denominator}) | "
                f"{r.recall.rate:.3f} [{r.recall.ci_low:.3f}, {r.recall.ci_high:.3f}] "
                f"(n={r.recall.denominator}) | "
                f"{r.false_pass_rate.rate:.3f} [{r.false_pass_rate.ci_low:.3f}, "
                f"{r.false_pass_rate.ci_high:.3f}] (n={r.false_pass_rate.denominator}) | "
                f"{r.needs_review_rate.rate:.3f} [{r.needs_review_rate.ci_low:.3f}, "
                f"{r.needs_review_rate.ci_high:.3f}] (n={r.needs_review_rate.denominator}) |"
            )
        lines.append("")

    cap = report.capacity_projection
    lines.extend(
        [
            "## Capacity Projection (100,000 calls/day)",
            "",
            f"- Calling window: {cap.inputs.calling_window_hours}h | "
            f"Peak factor: {cap.inputs.peak_factor}x | "
            f"Measured tokens/call: {cap.inputs.measured_tokens_per_call}",
            f"- Required RPM: {cap.required_rpm} | Required TPM: {cap.required_tpm} | "
            f"Required TPD: {cap.required_tpd}",
            f"- Estimated Workers: {cap.required_workers} | "
            f"Estimated Daily Cost: ${cap.estimated_daily_cost_usd:.4f}",
        ]
    )
    return "\n".join(lines) + "\n"


async def run_evaluation(
    *,
    sample_dir: Path = Path("data/sample"),
    adversarial_dir: Path = Path("data/adversarial"),
    policy_path: Path = DEFAULT_POLICY_PATH,
    reports_dir: Path = Path("reports"),
    eval_db_path: Path = Path("reports/eval_state.db"),
    cache_db_path: Path = Path("reports/eval_llm_cache.db"),
    mode: EvalMode = "auto",
    seed: int = 42,
    settings: Settings | None = None,
    llm_client: LLMClient | None = None,
) -> EvalRunReport:
    """Run resumable evaluation over dev, heldout, and adversarial splits."""
    resolved_settings = settings if settings is not None else load_settings()
    policy: PolicyDocument = load_policy(policy_path)
    storage = SQLiteAuditStorage(eval_db_path, synchronous="NORMAL")
    cache = SQLiteLLMCache(cache_db_path)

    try:
        api_key = resolved_settings.gemini_api_key.get_secret_value().strip()
        active_client: LLMClient | None
        if llm_client is not None:
            active_client = llm_client
            simulated = isinstance(llm_client, FakeLLMClient)
            llm_mode: Literal[
                "gemini", "gemini_unconfigured_fail_closed", "simulated_fake_llm"
            ] = "simulated_fake_llm" if simulated else "gemini"
        elif mode == "simulate":
            active_client = _build_simulated_eval_client(
                f"simulated-{resolved_settings.gemini_model}"
            )
            simulated = True
            llm_mode = "simulated_fake_llm"
        elif api_key:
            active_client = GeminiClient(
                api_key=api_key,
                model=resolved_settings.gemini_model,
                base_url=resolved_settings.gemini_base_url,
                timeout_seconds=resolved_settings.llm_timeout_seconds,
                max_retries=resolved_settings.llm_max_retries,
                budget_limiter=BudgetLimiter(
                    BudgetConfig(
                        rpm=resolved_settings.llm_rpm,
                        tpm=resolved_settings.llm_tpm,
                        rpd=resolved_settings.llm_rpd,
                        tpd=resolved_settings.llm_tpd,
                    )
                ),
                circuit_breaker=CircuitBreaker(
                    failure_threshold=resolved_settings.llm_circuit_failure_threshold,
                    cooldown_seconds=resolved_settings.llm_circuit_cooldown_seconds,
                ),
            )
            simulated = False
            llm_mode = "gemini"
        elif mode == "gemini":
            raise ValueError("GEMINI_API_KEY must be set when mode='gemini'.")
        else:
            active_client = None
            simulated = False
            llm_mode = "gemini_unconfigured_fail_closed"

        engine = AuditEngine(
            policy=policy,
            storage=storage,
            llm_client=active_client,
            cache=cache,
            config=EngineConfig(workers=resolved_settings.max_concurrency),
        )

        splits_to_eval: list[tuple[str, list[ConversationRecord], list[CallLabel]]] = []
        for split_name in ("dev", "heldout"):
            calls_p = sample_dir / f"{split_name}.calls.jsonl"
            labels_p = sample_dir / f"{split_name}.labels.jsonl"
            if calls_p.exists() and labels_p.exists():
                c_list, l_list = _load_split_files(calls_p, labels_p)
                splits_to_eval.append((split_name, c_list, l_list))

        adv_files = _discover_adversarial_files(adversarial_dir)
        if adv_files is not None:
            adv_calls, adv_labels = _load_split_files(adv_files[0], adv_files[1])
            splits_to_eval.append(("adversarial", adv_calls, adv_labels))
            adversarial_status = f"evaluated ({len(adv_calls)} calls)"
        else:
            adversarial_status = "missing"

        split_reports: list[SplitEvalReport] = []
        all_tokens = 0
        all_calls = 0
        for split_name, c_list, l_list in splits_to_eval:
            summary = await engine.audit_batch(c_list, batch_id=f"eval:{split_name}")
            split_rep = evaluate_split_metrics(
                split=split_name,
                rule_ids=policy.enabled_rule_ids,
                results=summary.results,
                labels=l_list,
            )
            split_reports.append(split_rep)
            all_tokens += split_rep.total_tokens_used
            all_calls += split_rep.total_calls

        mean_tokens = round(all_tokens / all_calls, 3) if all_calls > 0 else 0.0
        capacity = calculate_capacity(
            CapacityInputs(
                calls_per_day=100_000,
                calling_window_hours=11.0,
                peak_factor=2.5,
                measured_tokens_per_call=mean_tokens,
                measured_llm_latency_seconds=0.5,
                cost_per_million_tokens_usd=0.0,
            )
        )

        report = EvalRunReport(
            llm_mode=llm_mode,
            simulated=simulated,
            policy_id=policy.policy_id,
            policy_version=policy.version,
            policy_hash=policy.content_hash,
            model_name=engine.effective_model_name,
            seed=seed,
            hardware=collect_hardware_info(),
            config={"mode": mode, "workers": resolved_settings.max_concurrency},
            splits=tuple(split_reports),
            adversarial_status=adversarial_status,
            capacity_projection=capacity,
        )

        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "eval_report.json").write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (reports_dir / "eval_report.md").write_text(
            format_eval_markdown(report), encoding="utf-8"
        )
        return report
    finally:
        cache.close()
        storage.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run VocalAi evaluation harness.")
    parser.add_argument("--mode", choices=["auto", "gemini", "simulate"], default="auto")
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--adversarial-dir", type=Path, default=Path("data/adversarial"))
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY_PATH)
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    report = asyncio.run(
        run_evaluation(
            sample_dir=args.sample_dir,
            adversarial_dir=args.adversarial_dir,
            policy_path=args.policy,
            reports_dir=args.reports_dir,
            mode=args.mode,
        )
    )
    print(
        f"Eval completed: mode={report.llm_mode}, "
        f"splits={len(report.splits)}, adv={report.adversarial_status}"
    )
    return 0
