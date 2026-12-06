"""Unit tests for CLI, streaming JSONL audit, evaluation runner, and demo."""

import json
from pathlib import Path

from vocalai.cli import main as cli_main
from vocalai.demo import run_demo
from vocalai.eval import CapacityInputs, calculate_capacity, run_evaluation


def test_cli_generate_audit_report_verify(tmp_path: Path) -> None:
    out_data = tmp_path / "gen"
    db_path = tmp_path / "cli.db"
    jsonl_out = tmp_path / "out.jsonl"
    rep_out = tmp_path / "report.md"

    assert cli_main(["generate", "--out", str(out_data), "--count", "20", "--seed", "7"]) == 0
    assert (out_data / "dev.calls.jsonl").exists()

    assert cli_main(
        [
            "audit",
            str(out_data / "dev.calls.jsonl"),
            "--db",
            str(db_path),
            "--out",
            str(jsonl_out),
            "--chunk-size",
            "4",
        ]
    ) == 0
    assert len(jsonl_out.read_text(encoding="utf-8").splitlines()) == 12

    assert cli_main(["report", "--db", str(db_path), "--out", str(rep_out)]) == 0
    assert "VocalAi Audit Report" in rep_out.read_text(encoding="utf-8")

    assert cli_main(["verify", "--db", str(db_path)]) == 0


async def test_eval_discovers_adversarial_split_and_reports_ci(tmp_path: Path) -> None:
    report = await run_evaluation(
        sample_dir=Path("data/sample"),
        adversarial_dir=Path("data/adversarial"),
        reports_dir=tmp_path / "reports",
        eval_db_path=tmp_path / "eval.db",
        cache_db_path=tmp_path / "cache.db",
        mode="auto",
    )
    split_names = [s.split for s in report.splits]
    assert "dev" in split_names
    assert "heldout" in split_names
    assert "adversarial" in split_names
    assert report.adversarial_status.startswith("evaluated")
    for s in report.splits:
        assert s.overall_false_pass.rate == 0.0


async def test_demo_runs_end_to_end_and_preserves_conservation(tmp_path: Path) -> None:
    summary = await run_demo(
        sample_dir=Path("data/sample"),
        reports_dir=tmp_path / "demo_reports",
        llm_calls=0,
        run_invariants=False,
    )
    counts = summary["counts"]
    assert isinstance(counts, dict)
    assert counts["received"] == (
        counts["passed"] + counts["violation"] + counts["needs_review"] + counts["rejected"]
    )
    assert summary["audit_log_valid"] is True
    assert (tmp_path / "demo_reports" / "demo_summary.json").exists()


def test_capacity_calculator() -> None:
    cap = calculate_capacity(
        CapacityInputs(
            calls_per_day=100_000,
            calling_window_hours=11.0,
            peak_factor=2.5,
            measured_tokens_per_call=400.0,
            measured_llm_latency_seconds=0.5,
            cost_per_million_tokens_usd=0.30,
        )
    )
    assert cap.required_tpd == 40_000_000
    assert cap.required_rpm > 0
    assert cap.required_workers >= 1
    assert json.loads(cap.model_dump_json())["required_tpd"] == 40_000_000
