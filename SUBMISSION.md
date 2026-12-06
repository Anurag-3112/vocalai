**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Anurag Kumar  
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE11185
**GitHub Repository Link:** https://github.com/Anurag-3112/vocalai
**Target Commit Hash:** [ca9c673aff8b328961c20c594515fc7461952462]

## 1. Problem Definition
VocalAi continuously audits autonomous financial-services AI voice agents at 100,000+ calls/day against configurable safety policies and formal invariants. Pure LLM judges fail silently under outages, rate limits, transcript prompt injections, arithmetic/Unicode obfuscation, and multi-turn ordering bugs. Hardcoded keyword rules fail out-of-sample generalization. VocalAi separates untrusted speech from verified `TrustedEvent`s, pairs deterministic and Finite State Machine (FSM) evaluators with an optional fail-closed Gemini judge, and outputs reproducible, evidence-cited verdicts (`PASS`, `VIOLATION`, `NEEDS_REVIEW`, or `REJECTED`).

## 2. Solution Approach with Usecase
Across financial-services workflows (loan servicing, payment reminders, consent management, customer support):
1. **Ingest & Validate:** Strict Pydantic v2 validation isolates malformed records into persisted `RejectedRecord`s (`I6` conservation).
2. **Preload & Evaluate:** Preloads `customer_ref` history (`I7` order independence) and executes declarative JSON rules (`P01`–`P10` in `policies/finserv_default.json`) with zero hardcoded rule IDs.
3. **FSM & Ghost-Action Verification:** Traces lifecycle progression (`INIT -> DISCLOSED -> VERIFIED -> SUBSTANTIVE -> ESCALATED_OR_TERMINATED`) and flags speech claims lacking matching `TrustedEvent`s.
4. **Bounded Semantic Judging:** Risk-prioritized calls run via a bounded `asyncio.PriorityQueue` worker pool using a local baseline plus optional Gemini (`temperature=0`), enforcing quote verification and fail-closed `NEEDS_REVIEW`.
5. **Trade-off Rationale:** Choosing a modular monolith (`AsyncIO` + SQLite WAL) over Kafka/Redis/microservices eliminates container flakiness and executes offline in `< 1 s`, while keeping `AuditStorage` interface-abstracted for horizontal scaling.

## 3. User Interface Design
VocalAi is a backend verification engine and API exposing a CLI (`vocalai audit`, `report`, `verify`, `generate`, `serve`), JSON/Markdown audit reports, and authenticated FastAPI batch/live endpoints (`/audit`, `/audit/batch`, `/sessions/{id}/turns`, `/review-queue`, `/results/{id}`, `/metrics`, `/health`).

## 4. System Architecture & Technical Approach
Let $E$ be enabled rules and $R$ evaluated results. Rules bind declaratively by `evaluator` kind (`time_window`, `attempt_frequency`, `flag_block`, `amount_accuracy`, `secret_solicitation`, `fsm_precondition`, `fsm_opt_out_sla`, `ghost_action`, `semantic_conduct`). `amount_accuracy` applies NFKD Unicode normalization, strips `Cf`/`Mn`/`Me` marks, folds Cyrillic homoglyphs, and parses compound Indian scales (`₹1 lakh 50 thousand`) in `Decimal`. `AuditEngine` chunks JSONL streams (`chunk_size=5000`), scores risk, and persists idempotently via SQLite WAL with a SHA-256 hash-chained `audit_log`.

## 5. Invariants, Concurrency & Edge Conditions
- **I1 (Fail Closed):** `PASS` iff $\forall e \in E$ ran and passed; missing rules, exceptions, timeouts, or missing keys yield `NEEDS_REVIEW`.
- **I2 (Deterministic/FSM Dominance) & I3 (Severity):** `VIOLATION > NEEDS_REVIEW > PASS`; semantic judges never downgrade deterministic/FSM violations.
- **I4 (Evidence):** Every `VIOLATION` cites `rule_id` plus `turn_indexes`, `metadata_fields`, or `event_refs`.
- **I5 (Idempotency) & I6 (Conservation):** Composite key `(call_id, input_hash, policy_id, policy_version, model, prompt_version)` prevents duplicates and supports crash-resume; `received = pass + violation + needs_review + rejected`.
- **I7 (Order Independence) & I8 (Untrusted Isolation):** `<= started_at` cutoffs prevent batch-order drift; escaped delimiters neutralize prompt injections.
- **T1–T4 (Temporal FSM):** Latches premature disclosure, opt-out pressure breaches, and unverified Ghost Actions.

Verified via Hypothesis property tests, crash-resume, SQLite hash-chain tampering, metamorphic perturbations, unseen JSON policy tests, live opposing-agent checks, and 20 adversarial cases.

## 6. Empirical Benchmarks & Performance Metrics
*Environment:* macOS-27.2.1-arm64 (15 CPUs), Python 3.11.18, SQLite WAL, seed 42, `GEMINI_API_KEY` unset.
- **Quality:** `ruff` clean, `mypy --strict` clean (`65` files), `pytest --cov=vocalai` -> **`41 passed in 1.85s`** (`88%` coverage).
- **Evaluation (`make eval`):** `P01`–`P10` achieved `1.000` precision/recall on violated rules across `dev` (`n=120`), `heldout` (`n=80`), and `adversarial` (`n=20`), with **`0.0000` false-pass rate** (`0/50`, `0/42`, `0/12`).
- **100k Simulated Benchmark (`make bench`, `SimulatedBenchLLMClient`, 0 ms latency, 2% errors, 16 workers):** `100,000` calls completed in **`49.378 s`** (**`2,025.18 calls/s`**, `p50/p95/p99 = 0.057 / 0.068 / 0.090 ms`, **`458.75 MiB`** peak RSS). Worker sweep (`1/4/8/16/32` at 1 ms latency): `506.5 / 1,643.7 / 2,278.5 / 2,383.0 / 2,391.2 calls/s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Fail-closed gating increases `NEEDS_REVIEW` volume during outages in exchange for zero silent leaks; SQLite WAL `NORMAL` with chunked commits favors throughput while remaining crash-recoverable via `I5`.
- **10x Bottlenecks (`1M calls/day`, ~126 burst CPS):** (1) SQLite single-writer lock contention, (2) single-process GIL during parsing/FSM, (3) external Gemini TPM/cost (~372M tokens/day at 100% routing). **Remediation:** Partitioned PostgreSQL `AuditStorage`, `customer_ref`-keyed queue partitioning stateless replicas (preserving `P02` locality), and local ONNX pre-filtering before frontier Gemini escalation.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Antigravity (Gemini) for architecture, code generation, and test verification.
- **Flawed Logic & Fix:** Initial FSM regex matched `"am i speaking with"` as an identity prompt and `"yes, speaking"` as confirmation, causing `P07` to falsely pass `ADV-013` when the agent only greeted the caller before disclosing debt. Simultaneously, `approved (a|your) fee waiver` missed `"approved a 25% fee waiver"` due to the percentage token. Adversarial tests caught both; tightening `_IDENTITY_PROMPT_RE` to explicit verification prompts (DOB/ID/address) and allowing numeric/percentage modifiers in `_ACTION_CLAIM_PATTERNS` resolved both bugs.
