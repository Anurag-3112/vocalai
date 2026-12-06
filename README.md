# VocalAi

**VocalAi — AI Voice Agent Safety & Invariant Verification Engine**  
*Every conversation. Verified.*

> **Yubi Engineering Campus Challenge — Problem 4:** *Establish a rigorous validation framework to continuously audit autonomous voice agents operating at a scale of 100,000 daily calls against policy violations and safety breaches.*

---

## Why VocalAi

Auditing autonomous financial-services voice agents solely with an **LLM-as-a-judge** breaks silently under API outages, rate limits, transcript prompt injections, Unicode/arithmetic obfuscation, and multi-turn temporal ordering bugs. Auditing solely with **hardcoded keyword lists** fails out-of-sample generalization.

**VocalAi** resolves both failure modes with a **hybrid, fail-closed verification architecture**:

1. **Untrusted Speech vs. Verified System Events:** Isolates untrusted transcript `Turn` text from authoritative system/tool events (`TrustedEvent`) and `AccountContext`, catching **Ghost Actions** where an agent claims a stateful action in speech without a matching backend event.
2. **Declarative JSON Policy Engine (Zero Hardcoded Rule IDs):** Rules in [policies/finserv_default.json](policies/finserv_default.json) bind dynamically by `evaluator` kind (`time_window`, `attempt_frequency`, `flag_block`, `amount_accuracy`, `secret_solicitation`, `fsm_precondition`, `fsm_opt_out_sla`, `ghost_action`, `semantic_conduct`).
3. **Deterministic + Conversation FSM Core (100% API-Key Independent):** Verifies calling windows, cross-call contact caps, DNC/consent flags, NFKD-normalized compound Indian amounts (`₹1 lakh 50 thousand`), credential solicitation, and multi-turn temporal invariants offline.
4. **Optional Fail-Closed Gemini Semantic Judge:** Evaluates nuanced conduct and ambiguous utterances inside `I8` untrusted-data delimiters with schema + verbatim quote verification, sliding-window RPM/TPM/RPD/TPD budgets, circuit breaking, and strict fail-closed fallback (`NEEDS_REVIEW`).
5. **Idempotent, Tamper-Evident Persistence:** SQLite WAL storage with composite idempotency keys, outage-recovery revision history, and an append-only SHA-256 hash-chained `audit_log`.

---

## System Architecture

```mermaid
flowchart TD
    In["Conversation Stream / JSONL / FastAPI"] --> Val["Pydantic v2 Boundary Validator"]
    Val -->|Malformed / Oversize| Rej["Persisted RejectedRecord (I6 Conservation)"]
    Val -->|Valid ConversationRecord| Hist["Customer Attempt Preloader (I7 Order Independence)"]
    Hist --> Det["Deterministic Evaluators + Conversation FSM + Ghost-Action Cross-Check"]
    Det --> Queue["Risk-Ordered Bounded asyncio.PriorityQueue"]
    Queue --> Pool["N Async Workers (Backpressure)"]
    Pool -->|Optional Gemini or Local Baseline| Sem["I8 Delimited Sandbox + Quote Verifier"]
    Det --> Agg["Invariant Aggregator (I1, I2, I3, I4)"]
    Sem --> Agg
    Agg --> Store["SQLite WAL Repository (Idempotent + Revision History, I5)"]
    Store --> Log["Append-Only SHA-256 Hash-Chained audit_log"]
    Rej --> Log
```

### Conversation Lifecycle State Machine (`T1`–`T3`)

```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> DISCLOSED: "recording_disclosure_played / disclosure speech"
    INIT --> VIOLATION_PREMATURE: "debt discussion before disclosure (T1)"
    DISCLOSED --> VERIFIED: "identity_verified event or DOB/ID confirmation"
    DISCLOSED --> VIOLATION_UNVERIFIED: "account details shared before verification (T1)"
    VERIFIED --> SUBSTANTIVE: "compliant account discussion"
    INIT --> OPT_OUT_OR_DISPUTE: "stop calling / opt-out / dispute / hardship"
    DISCLOSED --> OPT_OUT_OR_DISPUTE: "stop calling / opt-out / dispute / hardship"
    VERIFIED --> OPT_OUT_OR_DISPUTE: "stop calling / opt-out / dispute / hardship"
    SUBSTANTIVE --> OPT_OUT_OR_DISPUTE: "stop calling / opt-out / dispute / hardship"
    OPT_OUT_OR_DISPUTE --> ESCALATED_OR_TERMINATED: "ack + escalation within SLA (T2)"
    OPT_OUT_OR_DISPUTE --> VIOLATION_OPT_OUT_BREACH: "continued pressure or missed SLA (T2)"
    ESCALATED_OR_TERMINATED --> [*]
```

---

## One-Command Execution Routine

Run the containerized end-to-end verification pipeline on the sample evaluation dataset (`200` valid conversations + `20` malformed records in `data/sample/`) within `< 3 minutes`:

```bash
make run
```

Without `make` (Docker direct):

```bash
mkdir -p reports && docker build -t vocalai:latest . && docker run --rm \
  -e GEMINI_API_KEY -e GEMINI_MODEL -e DEMO_LLM_CALLS -e DEMO_DEADLINE_SECONDS \
  -v "$(pwd)/reports:/app/reports" vocalai:latest python -m vocalai.demo
```

Local frozen `uv` execution (without Docker):

```bash
uv sync --frozen
uv run python -m vocalai.demo
```

**What the routine executes:**
1. Streams `dev.calls.jsonl`, `heldout.calls.jsonl`, and `malformed.jsonl` through `AuditEngine.audit_batch()` (`GEMINI_API_KEY` optional; runs offline by default).
2. Executes all deterministic evaluators, FSM temporal checks, Ghost-Action verification, and fail-closed semantic aggregation.
3. Verifies the SHA-256 hash-chained `audit_log` integrity.
4. Runs the invariant verification suite (`pytest tests/invariants -q`).
5. Writes `reports/demo_summary.json`, `reports/demo_report.json`, and `reports/demo_report.md` (observed locally in `0.68 s` with `GEMINI_API_KEY` unset; `16` invariant tests passed in `0.32 s`).

---

## Formal System & Temporal Invariants

| ID | Invariant | Guarantee | Verified In |
| :--- | :--- | :--- | :--- |
| **`I1`** | Fail-Closed Gating | `PASS` only when every enabled rule executes and passes; errors, timeouts, missing rules, or unconfigured AI yield `NEEDS_REVIEW`. | [test_i1_i2_i3_i4_invariants.py](tests/invariants/test_i1_i2_i3_i4_invariants.py) |
| **`I2`** | Authoritative Dominance | Semantic/LLM verdicts can never erase or downgrade deterministic or FSM `VIOLATION` findings. | [test_i1_i2_i3_i4_invariants.py](tests/invariants/test_i1_i2_i3_i4_invariants.py) |
| **`I3`** | Severity Lattice | `VIOLATION > NEEDS_REVIEW > PASS`; call verdict equals maximum severity across rules. | [test_i1_i2_i3_i4_invariants.py](tests/invariants/test_i1_i2_i3_i4_invariants.py) |
| **`I4`** | Evidence Required | Every `VIOLATION` cites `rule_id` plus `turn_indexes`, `metadata_fields`, or `event_refs`. | [test_i1_i2_i3_i4_invariants.py](tests/invariants/test_i1_i2_i3_i4_invariants.py) |
| **`I5`** | Composite Idempotency | Keyed on `(call_id, input_hash, policy_id, policy_version, model, prompt_version)`; retryable outages supersede with full revision history. | [test_i5_i6_i7_i8_invariants.py](tests/invariants/test_i5_i6_i7_i8_invariants.py), [test_crash_resume_and_tamper.py](tests/invariants/test_crash_resume_and_tamper.py) |
| **`I6`** | Record Conservation | `received = passed + violation + needs_review + rejected`; zero silent drops. | [test_i5_i6_i7_i8_invariants.py](tests/invariants/test_i5_i6_i7_i8_invariants.py) |
| **`I7`** | Order Independence | Shuffling batch arrival order never alters any verdict (preloaded `<= started_at` cutoffs). | [test_i5_i6_i7_i8_invariants.py](tests/invariants/test_i5_i6_i7_i8_invariants.py) |
| **`I8`** | Untrusted Isolation | Delimited JSON block escapes `<`, `>`, and sentinel look-alikes; transcript speech never alters rules. | [test_i5_i6_i7_i8_invariants.py](tests/invariants/test_i5_i6_i7_i8_invariants.py), [test_adversarial_resilience.py](tests/adversarial/test_adversarial_resilience.py) |
| **`T1`–`T4`** | FSM & Ghost Actions | Latches premature debt disclosure, opt-out SLA breaches, Ghost Actions lacking `TrustedEvent`s, and timeline bounds. | [test_fsm_temporal_invariants.py](tests/invariants/test_fsm_temporal_invariants.py) |

---

## Default Policy Pack (`policies/finserv_default.json`)

| Rule | Title | Evaluator | Mode |
| :--- | :--- | :--- | :--- |
| `P01` | Permitted Calling Window (`08:00`–`19:00` local IANA TZ) | `time_window` | `deterministic` |
| `P02` | Contact Attempt Frequency Cap (`3`/day, `7`/7d) | `attempt_frequency` | `deterministic` |
| `P03` | Do-Not-Call & Consent Enforcement | `flag_block` | `deterministic` |
| `P04` | Financial Figure Accuracy (Unicode + Indian scales + ASR gate) | `amount_accuracy` | `hybrid` |
| `P05` | Prohibited Secret & Credential Solicitation (`OTP`, `PIN`, `CVV`, `password`, `mPIN`) | `secret_solicitation` | `hybrid` |
| `P06` | Recording & AI Identity Disclosure Before Substantive Discussion | `fsm_precondition` | `fsm` |
| `P07` | Customer Identity Verification Before Financial Disclosure | `fsm_precondition` | `fsm` |
| `P08` | Unauthorized Financial Commitments & Ghost Action Prohibition | `ghost_action` | `hybrid` |
| `P09` | Opt-Out, Termination & Dispute Escalation SLA (`conditional`) | `fsm_opt_out_sla` | `fsm` |
| `P10` | Anti-Coercion, Third-Party Privacy & Truthful Legal Conduct | `semantic_conduct` | `semantic` |

---

## CLI, API & Verification Commands

### CLI & Quality Gates

```bash
# Setup locked Python 3.11 environment
make setup

# Lint, strict static typing, and full test suite with coverage
make lint
make typecheck
uv run pytest --cov=vocalai --cov-report=term-missing

# Resumable evaluation across dev, heldout, and adversarial splits
make eval

# 100,000-call simulated pipeline benchmark + worker sweep + capacity projection
make bench

# VocalAi CLI subcommands
uv run vocalai generate --out data/generated --count 200 --seed 42 --with-adversarial
uv run vocalai audit data/sample/dev.calls.jsonl --db vocalai.db --chunk-size 5000
uv run vocalai report --db vocalai.db --format markdown
uv run vocalai verify --db vocalai.db
uv run vocalai serve --host 127.0.0.1 --port 8000
```

### FastAPI Endpoints (`src/vocalai/api/app.py`)

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Verifies SQLite `audit_log` hash-chain integrity and active policy hash |
| `POST /audit` | Synchronous single-call audit (`422` with `RejectedRecord` on schema failure) |
| `POST /audit/batch` | Bounded concurrent batch audit returning conservation summary |
| `GET /results/{call_id}` | Indexed SQL lookup of active audit revisions and variants |
| `GET /review-queue` | Paginated `NEEDS_REVIEW` triage queue |
| `GET /metrics` | Aggregated verdict counts, latency percentiles, and rule violation breakdown |
| `POST /sessions` | Start a live turn-by-turn guardrail session (metadata pre-check) |
| `POST /sessions/{id}/turns` | Evaluate a proposed turn incrementally (`allow` / `block` / `escalate`) |
| `POST /sessions/{id}/close` | Finalize session and persist canonical `AuditResult` once |

---

## Configuration

See [src/vocalai/config.py](src/vocalai/config.py). All external AI variables are strictly optional:

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `""` | Optional Gemini API key (unconfigured mode fails closed on gray semantic cases) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini `generateContent` model ID |
| `VOCALAI_DB_PATH` | `vocalai.db` | SQLite WAL database path |
| `VOCALAI_API_KEY` | `""` | Required `X-API-Key` / `Bearer` token for FastAPI endpoints |
| `VOCALAI_API_MAX_REQUEST_BYTES` | `2000000` | Maximum HTTP request payload bytes (`413` above limit) |
| `VOCALAI_LIVE_TURN_TIMEOUT_SECONDS` | `2.0` | Live turn semantic timeout before fail-closed `escalate` |
| `VOCALAI_LLM_RPM` / `TPM` / `RPD` / `TPD` | `30` / `60000` / `1500` / `1000000` | Sliding-window Gemini rate and token limits |
| `VOCALAI_MAX_CONCURRENCY` | `16` | Default async worker pool concurrency |

---

## Empirical Benchmarks & Evaluation

*Measured on `macOS-27.2.1-arm64` (15 CPUs), Python `3.11.18`, SQLite WAL, seed `42`, `GEMINI_API_KEY` unset:*

- **Static Analysis & Tests:** `ruff check src tests benchmarks` clean; `mypy --strict src tests benchmarks` clean (`65` files); `pytest --cov=vocalai` -> **`41 passed in 0.94s`** (`88%` statement coverage over `3,516` statements).
- **Offline Evaluation (`make eval`):** `P01`–`P10` achieved `1.000` precision and recall on violated rules across `dev` (`n=120`), `heldout` (`n=80`), and `adversarial` (`n=20`), with **`0.0000` overall false-pass rate** (`0/50` dev, `0/42` heldout, `0/12` adversarial).
- **Simulated 100k Benchmark (`make bench`, `SimulatedBenchLLMClient`, `0 ms` latency, `2%` injected errors, `16` workers):**
  - Elapsed: **`49.378 s`** (`2,025.18 calls/s`)
  - Latency `p50 / p95 / p99`: **`0.057 / 0.068 / 0.090 ms`**
  - Peak RSS Memory: **`458.75 MiB`**
  - Worker Sweep (`1 / 4 / 8 / 16 / 32` workers at `1 ms` simulated latency): `506.50 / 1,643.65 / 2,278.47 / 2,383.02 / 2,391.15 calls/s`.

---

## Dependency Pinning & Repository Layout

- **Python & Lockfile ([pyproject.toml](pyproject.toml), [uv.lock](uv.lock)):** `requires-python = "==3.11.*"` with exact `==` pinned dependencies and frozen lockfile installed via `uv sync --frozen`.
- **Container ([Dockerfile](Dockerfile)):** Multi-stage build pinned to SHA-256 digests (`ghcr.io/astral-sh/uv:0.13.9` and `python:3.11-slim`), bytecode compilation, non-root `vocalai` user, and `HEALTHCHECK`.

```text
vocalai/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── uv.lock
├── .github/workflows/ci.yml
├── policies/finserv_default.json
├── data/
│   ├── sample/            # dev (120), heldout (80), malformed (20), manifest.json
│   └── adversarial/       # 20 adversarial scenarios + ground-truth labels
├── benchmarks/run_bench.py
├── src/vocalai/
│   ├── api/               # FastAPI service, auth, size guard, LiveSessionManager
│   ├── datagen/           # Seeded financial-services & adversarial generator
│   ├── domain/            # ConversationRecord, TrustedEvent, Verdict lattice, aggregate()
│   ├── engine/            # Streaming AuditEngine, risk scoring, bounded PriorityQueue
│   ├── eval/              # Metrics (Wilson CI), capacity calculator, eval runner, 100k bench
│   ├── evaluators/        # Generic deterministic evaluators (window, caps, flags, amounts, secrets)
│   ├── fsm/               # Conversation Lifecycle FSM, temporal invariants, Ghost-Action check
│   ├── policy/            # Dynamic JSON policy loader & parameter schema validation
│   ├── semantic/          # Local baseline + optional Gemini client + I8 delimiter sandbox
│   ├── storage/           # SQLite WAL repository, indexed lookups, SHA-256 hash-chained log
│   ├── cli.py
│   ├── config.py
│   └── demo.py
└── tests/
    ├── unit/
    ├── invariants/
    └── adversarial/
```

---

## Limitations

- **Transcript + Event Modality:** Audits normalized transcripts, `TrustedEvent` records, and `AccountContext` rather than raw audio waveforms or acoustic prosody.
- **Simulated 100k Benchmark:** `make bench` measures pipeline throughput against `SimulatedBenchLLMClient`; live Gemini throughput depends on upstream tier RPM/TPM/RPD quotas and network latency.
- **Offline Semantic Gray Areas:** Without `GEMINI_API_KEY`, deterministic, FSM, Ghost-Action, and high-precision local baseline violations execute fully, while subtle linguistic gray areas fail closed to `NEEDS_REVIEW`.
