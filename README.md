# VocalAi

**VocalAi — AI Voice Agent Safety & Invariant Verification Engine**  
*Every conversation. Verified.*

Continuous auditing and invariant verification framework for autonomous financial-services AI voice agents operating at **100,000+ daily calls**.

## Problem & Approach

Auditing autonomous voice agents solely via LLM-as-a-judge fails silently on rate limits, API outages, transcript prompt injections, arithmetic/Unicode obfuscation, and multi-turn temporal ordering bugs. Conversely, hardcoded keyword tables fail out-of-sample generalization.

**VocalAi** pairs **declarative JSON policy rules** ([policies/finserv_default.json](policies/finserv_default.json)), **deterministic evaluators** (calling windows, contact caps, DNC/consent flags, Unicode-normalized compound amount parsing, credential solicitation), and a **Conversation Finite State Machine (FSM)** (preconditions, opt-out SLAs, and TrustedEvent Ghost-Action cross-checks) with an **optional fail-closed Gemini semantic judge** under eight engine invariants (`I1`–`I8`) and four temporal invariants (`T1`–`T4`).

## Architecture

```mermaid
flowchart TD
    In["Conversation JSONL / FastAPI"] --> Val["Schema Validator (ConversationRecord / RejectedRecord)"]
    Val -->|Invalid| Rej["Persisted RejectedRecord (I6)"]
    Val -->|Valid| Hist["Preload Customer Attempt History (I7)"]
    Hist --> Det["Deterministic Evaluators + FSM + Ghost-Action Check"]
    Det --> Queue["Risk-Ordered Bounded Async PriorityQueue"]
    Queue --> Pool["N Async Workers (Backpressure)"]
    Pool -->|Optional Gemini / Local Baseline| Sem["I8 Delimited Sandbox + Quote Verification"]
    Det --> Agg["Invariant Aggregator (I1, I2, I3, I4)"]
    Sem --> Agg
    Agg --> Store["SQLite WAL Repository (Idempotent + History, I5)"]
    Store --> Log["Append-Only SHA-256 Hash-Chained audit_log"]
    Rej --> Log
```

## One-Command Execution Routine

Run the end-to-end containerized pipeline on the sample dataset (`200` valid calls + `20` malformed records in `data/sample/`) within `< 3 minutes`:

```bash
make run
```

Without `make`:

```bash
mkdir -p reports && docker build -t vocalai:latest . && docker run --rm \
  -e GEMINI_API_KEY -e GEMINI_MODEL -e DEMO_LLM_CALLS -e DEMO_DEADLINE_SECONDS \
  -v "$(pwd)/reports:/app/reports" vocalai:latest python -m vocalai.demo
```

In a local frozen `uv` environment (without Docker):

```bash
uv run python -m vocalai.demo
```

**What the routine executes:**
1. Runs `AuditEngine.audit_batch()` across all `220` sample records (`dev.calls.jsonl`, `heldout.calls.jsonl`, `malformed.jsonl`), executing deterministic evaluators, FSM temporal checks, Ghost-Action verification, and fail-closed semantic handling (`GEMINI_API_KEY` optional).
2. Verifies the SHA-256 hash-chained `audit_log`.
3. Executes the invariant test suite (`pytest tests/invariants -q`).
4. Writes [reports/demo_summary.json](reports/demo_summary.json), [reports/demo_report.json](reports/demo_report.json), and [reports/demo_report.md](reports/demo_report.md) (observed locally in `0.68 s` with `GEMINI_API_KEY` unset; `16 passed in 0.32s`).

### Additional CLI, Evaluation & Benchmark Commands

```bash
# Install exact locked dependencies (Python 3.11)
make setup

# Lint, strict typecheck, and full test suite
make lint
make typecheck
uv run pytest --cov=vocalai --cov-report=term-missing

# Resumable evaluation across dev, heldout, and data/adversarial/
make eval

# 100,000-call simulated pipeline benchmark + worker sweep + capacity model
make bench

# CLI utilities
uv run vocalai generate --out data/generated --count 200 --seed 42 --with-adversarial
uv run vocalai audit data/sample/dev.calls.jsonl --db vocalai.db
uv run vocalai report --db vocalai.db --format markdown
uv run vocalai verify --db vocalai.db
uv run vocalai serve --host 127.0.0.1 --port 8000
```

## Strict Dependency Pinning & Build Reproducibility

- **Python & Package Pins ([pyproject.toml](pyproject.toml)):** `requires-python = "==3.11.*"` with exact `==` runtime dependencies (`fastapi==0.115.8`, `httpx==0.28.1`, `pydantic==2.10.6`, `pydantic-settings==2.7.1`, `tzdata==2025.1`, `uvicorn==0.34.0`) and verification dependencies (`hypothesis==6.125.3`, `mypy==1.15.0`, `pytest==8.3.4`, `pytest-asyncio==0.25.3`, `pytest-cov==6.0.0`, `ruff==0.9.6`).
- **Frozen Lockfile ([uv.lock](uv.lock)):** Installed via `uv sync --frozen`.
- **Digest-Pinned Container ([Dockerfile](Dockerfile)):** Multi-stage build using SHA-256 pinned `ghcr.io/astral-sh/uv:0.13.9` and `python:3.11-slim` base images, non-root `vocalai` user, and `HEALTHCHECK`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | `""` | Optional Gemini API key (missing key fails closed to `NEEDS_REVIEW`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini `generateContent` model |
| `VOCALAI_DB_PATH` | `vocalai.db` | SQLite WAL storage path |
| `VOCALAI_API_KEY` | `""` | Required `X-API-Key` / `Bearer` token for FastAPI endpoints |
| `VOCALAI_API_MAX_REQUEST_BYTES` | `2000000` | Request payload ceiling (`413` above limit) |
| `VOCALAI_LIVE_TURN_TIMEOUT_SECONDS` | `2.0` | Live turn LLM timeout before returning `escalate` |
| `VOCALAI_LLM_RPM` / `TPM` / `RPD` / `TPD` | `30` / `60000` / `1500` / `1000000` | Sliding-window request and token budgets |
| `VOCALAI_MAX_CONCURRENCY` | `16` | Default async worker pool size |

## Empirical Verification Summary

- **Quality & Tests:** `ruff check src tests benchmarks` clean; `mypy --strict src tests benchmarks` clean (`65` files); `pytest --cov=vocalai` -> `41 passed in 1.85s` (`88%` statement coverage over `3,516` statements).
- **Offline Evaluation (`make eval`, `GEMINI_API_KEY` unset):** `P01`–`P10` achieved `1.000` precision and recall on violated rules across `dev` (`n=120`), `heldout` (`n=80`), and `adversarial` (`n=20`), with **`0.0000` overall false-pass rate** (`0/50` dev, `0/42` heldout, `0/12` adversarial).
- **Simulated 100k Benchmark (`make bench`, `SimulatedBenchLLMClient`):** `100,000` multi-turn calls completed in **`49.378 s`** (**`2,025.18 calls/s`**, `p50/p95/p99 = 0.057 / 0.068 / 0.090 ms`, **`458.75 MiB`** peak RSS).

## Limitations

- **Transcript + Event Modality:** Audits normalized transcripts, `TrustedEvent` records, and `AccountContext` rather than raw audio waveforms.
- **Simulated Benchmark:** `make bench` measures pipeline throughput with `SimulatedBenchLLMClient`; live Gemini throughput depends on upstream tier quotas and network latency.
- **Offline Semantic Gray Areas:** Without `GEMINI_API_KEY`, high-precision local baseline violations are caught deterministically, while subtle semantic cases fail closed to `NEEDS_REVIEW`.
