"""Bounded end-to-end demo executed by `make run` via real AuditEngine."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from vocalai.config import load_settings
from vocalai.engine import AuditEngine, EngineConfig
from vocalai.policy import DEFAULT_POLICY_PATH, load_policy
from vocalai.semantic import BudgetConfig, BudgetLimiter, CircuitBreaker, GeminiClient
from vocalai.storage import SQLiteAuditStorage, build_report, format_report_markdown


def _load_demo_lines(sample_dir: Path) -> list[str]:
    lines: list[str] = []
    for filename in ("dev.calls.jsonl", "heldout.calls.jsonl", "malformed.jsonl"):
        path = sample_dir / filename
        if path.exists():
            lines.extend(
                ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()
            )
    return lines


async def run_demo(
    *,
    sample_dir: Path = Path("data/sample"),
    policy_path: Path = DEFAULT_POLICY_PATH,
    reports_dir: Path = Path("reports"),
    llm_calls: int = 4,
    deadline_seconds: float = 90.0,
    run_invariants: bool = True,
) -> dict[str, object]:
    """Run AuditEngine end-to-end on sample calls + malformed records + invariant suite."""
    t_start = time.monotonic()
    deadline = t_start + deadline_seconds

    settings = load_settings()
    policy = load_policy(policy_path)
    raw_lines = _load_demo_lines(sample_dir)

    reports_dir.mkdir(parents=True, exist_ok=True)
    db_path = reports_dir / "demo_state.db"
    if db_path.exists():
        db_path.unlink()

    storage = SQLiteAuditStorage(db_path, synchronous="NORMAL")
    try:
        api_key = settings.gemini_api_key.get_secret_value().strip()
        target_llm_count = max(0, llm_calls)
        llm_client = (
            GeminiClient(
                api_key=api_key,
                model=settings.gemini_model,
                base_url=settings.gemini_base_url,
                timeout_seconds=min(settings.llm_timeout_seconds, 12.0),
                max_retries=1,
                budget_limiter=BudgetLimiter(
                    BudgetConfig(
                        rpm=settings.llm_rpm,
                        tpm=settings.llm_tpm,
                        rpd=settings.llm_rpd,
                        tpd=settings.llm_tpd,
                        max_wait_seconds=2.0,
                    )
                ),
                circuit_breaker=CircuitBreaker(failure_threshold=3, cooldown_seconds=30.0),
            )
            if api_key and target_llm_count > 0
            else None
        )

        # Always run full offline AuditEngine first on all sample lines, and optionally
        # exercise a bounded Gemini slice on the first `target_llm_count` records when keyed.
        t_engine_start = time.monotonic()
        if llm_client is not None and len(raw_lines) > target_llm_count:
            llm_engine = AuditEngine(
                policy=policy,
                storage=storage,
                llm_client=llm_client,
                config=EngineConfig(workers=min(4, settings.max_concurrency)),
            )
            offline_engine = AuditEngine(
                policy=policy,
                storage=storage,
                llm_client=None,
                config=EngineConfig(workers=settings.max_concurrency),
            )
            await llm_engine.audit_batch(raw_lines[:target_llm_count], batch_id="demo-llm-slice")
            await offline_engine.audit_batch(raw_lines[target_llm_count:], batch_id="demo-offline")
        else:
            engine = AuditEngine(
                policy=policy,
                storage=storage,
                llm_client=llm_client,
                config=EngineConfig(workers=settings.max_concurrency),
            )
            await engine.audit_batch(raw_lines, batch_id="demo-batch")
        engine_elapsed_ms = round((time.monotonic() - t_engine_start) * 1000.0, 2)

        report = build_report(storage)
        verification = storage.verify_audit_log()

        invariants_exit = 0
        invariants_summary = "skipped"
        if run_invariants:
            rem_test_sec = max(10.0, deadline - time.monotonic())
            proc = subprocess.run(
                [sys.executable, "-m", "pytest", "tests/invariants", "-q"],
                capture_output=True,
                text=True,
                timeout=rem_test_sec,
                check=False,
            )
            invariants_exit = proc.returncode
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            invariants_summary = lines[-1] if lines else f"exit={proc.returncode}"

        summary_payload: dict[str, object] = {
            "project": "VocalAi",
            "policy_id": policy.policy_id,
            "policy_version": policy.version,
            "input_records": len(raw_lines),
            "engine_elapsed_ms": engine_elapsed_ms,
            "gemini_configured": bool(api_key),
            "counts": {
                "received": report.received,
                "passed": report.passed,
                "violation": report.violation,
                "needs_review": report.needs_review,
                "rejected": report.rejected,
            },
            "violations_by_rule": report.violations_by_rule,
            "total_tokens_used": report.total_tokens_used,
            "audit_log_valid": verification.valid,
            "invariants_exit_code": invariants_exit,
            "invariants_summary": invariants_summary,
            "total_elapsed_seconds": round(time.monotonic() - t_start, 3),
        }

        (reports_dir / "demo_summary.json").write_text(
            json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
        )
        (reports_dir / "demo_report.json").write_text(
            report.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (reports_dir / "demo_report.md").write_text(
            format_report_markdown(report), encoding="utf-8"
        )
        return summary_payload
    finally:
        storage.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run bounded VocalAi end-to-end demo.")
    parser.add_argument(
        "--llm-calls",
        type=int,
        default=int(os.environ.get("DEMO_LLM_CALLS", "4")),
    )
    parser.add_argument(
        "--deadline-seconds",
        type=float,
        default=float(os.environ.get("DEMO_DEADLINE_SECONDS", "90")),
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--skip-invariants", action="store_true", default=False)
    args = parser.parse_args()

    summary = asyncio.run(
        run_demo(
            llm_calls=args.llm_calls,
            deadline_seconds=args.deadline_seconds,
            reports_dir=args.reports_dir,
            run_invariants=not args.skip_invariants,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["invariants_exit_code"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
