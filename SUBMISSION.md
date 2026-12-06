**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification  
**Candidate Name:** Anurag Kumar  
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE11185  
**GitHub Repository Link:** https://github.com/Anurag-3112/vocalai  
**Target Commit Hash:** ec21af9e631b49581877d916c1a7233d8de14237

## 1. Problem Definition
VocalAi continuously audits autonomous financial-services AI voice agents at 100,000+ daily calls against configurable safety policies and formal invariants. Pure LLM-as-a-judge auditors fail silently under outages, rate limits, transcript prompt injections, arithmetic/Unicode obfuscation, and multi-turn ordering bugs. Hardcoded keyword rules fail out-of-sample generalization. VocalAi isolates untrusted speech (`Turn`) from verified system events (`TrustedEvent`) and `AccountContext`, pairing deterministic and Finite State Machine (FSM) evaluators with an optional fail-closed Gemini judge to output reproducible, evidence-cited verdicts (`PASS`, `VIOLATION`, `NEEDS_REVIEW`, or `REJECTED`).

## 2. Solution Approach with Usecase
For financial-services workflows (loan servicing, payment reminders, consent management, customer support):
1. **Ingest & Validate:** Pydantic v2 validation isolates malformed payloads into persisted `RejectedRecord`s (`I6`).
2. **Preload & Evaluate:** Preloads `customer_ref` history (`I7`) and executes declarative JSON rules (`P01`–`P10` in `policies/finserv_default.json`) by `evaluator` kind—zero hardcoded rule IDs.
3. **FSM & Ghost-Action Check:** Traces conversation state (`INIT -> DISCLOSED -> VERIFIED -> SUBSTANTIVE -> ESCALATED_OR_TERMINATED`) and flags speech claims lacking matching `TrustedEvent`s.
4. **Bounded Semantic Judging:** Risk-prioritized calls run via a bounded `asyncio.PriorityQueue` worker pool using a local baseline plus optional Gemini (`temperature=0`), verifying verbatim quotes and failing closed to `NEEDS_REVIEW`.
5. **Trade-off Rationale:** Choosing a modular monolith (`AsyncIO` + SQLite WAL) over Kafka/Redis/microservices eliminates container flakiness and runs offline in `< 1 s`, while keeping `AuditStorage` interface-abstracted for multi-node scaling.

## 3. User Interface Design
VocalAi is a backend engine and API exposing a CLI (`vocalai generate`, `audit`, `report`, `verify`, `serve`), JSON/Markdown reports, and authenticated FastAPI batch and live-turn endpoints (`/audit`, `/audit/batch`, `/sessions`, `/sessions/{id}/turns`, `/sessions/{id}/close`, `/review-queue`, `/results/{id}`, `/metrics`, `/health`).

## 4. System Architecture & Technical Approach
Let $E$ be enabled rules and $R$ evaluated results over lattice $(\{\text{PASS}, \text{NEEDS\_REVIEW}, \text{VIOLATION}\}, \rho)$ where $\rho(\text{PASS})=0 < \rho(\text{NEEDS\_REVIEW})=1 < \rho(\text{VIOLATION})=2$. Call verdict is $\arg\max_{r \in R} \rho(r.\text{verdict})$ gated by $E \subseteq \{r.\text{rule\_id}\}$. Runtime primitives fit the I/O + parsing profile:
- **Pydantic v2 (`frozen=True, extra="forbid"`):** Rust-validated immutable contracts and canonical SHA-256 hashing.
- **Unicode & `Decimal` Parser:** NFKD normalization, `Cf`/`Mn`/`Me` stripping, homoglyph folding, and exact `Decimal` parsing of compound Indian scales (`₹1 lakh 50 thousand`).
- **Deterministic FSM:** Chronological trace catching temporal ordering and Ghost-Action breaches without LLM latency.
- **`asyncio.PriorityQueue` + `TaskGroup` + SQLite WAL:** Bounded backpressure, chunked JSONL streaming (`chunk_size=5000`), `BudgetLimiter`, `CircuitBreaker`, and SHA-256 hash-chained `audit_log`.

## 5. Invariants, Concurrency & Edge Conditions
- **I1 (Fail Closed):** `PASS` iff all enabled rules pass; errors, timeouts, missing rules, or missing keys yield `NEEDS_REVIEW`.
- **I2 (Authoritative Dominance) & I3 (Severity):** Semantic judges never downgrade deterministic or FSM `VIOLATION`s.
- **I4 (Evidence):** Every `VIOLATION` cites `rule_id` plus `turn_indexes`, `metadata_fields`, or `event_refs`.
- **I5 (Idempotency) & I6 (Conservation):** Composite key `(call_id, input_hash, policy_id, policy_version, model, prompt_version)` prevents duplicates on crash-resume; `received = passed + violation + needs_review + rejected`.
- **I7 (Order Independence) & I8 (Untrusted Isolation):** `<= started_at` cutoffs prevent batch-order drift; escaped delimiters neutralize prompt injections.
- **T1–T4 (Temporal FSM):** Enforces disclosure/verification preconditions, opt-out escalation SLAs, Ghost-Action checks, and monotonic timelines.

Tested edge cases: prompt injections, zero-width/homoglyph obfuscations, midnight windows, low ASR confidence, crash-resume, SQLite tampering, unseen JSON policies, opposing-agent live turns, and duplicate/out-of-order turns.

## 6. Empirical Benchmarks & Performance Metrics
*Environment & Baseline:* `macOS-27.2.1-arm64` (15 CPUs), Python `3.11.18`, SQLite WAL, seed `42`, `GEMINI_API_KEY` unset (offline).
- **Quality:** `ruff` clean, `mypy --strict` clean (`65` files), `pytest --cov=vocalai` -> **`41 passed in 0.94s`** (`88%` coverage).
- **Evaluation (`make eval`):** `P01`–`P10` achieved `1.000` precision/recall on violated rules across `dev` (`n=120`), `heldout` (`n=80`), and `adversarial` (`n=20`), with **`0.0000` false-pass rate** (`0/50`, `0/42`, `0/12`, 95% Wilson CI).
- **100k Simulated Benchmark (`make bench`, `SimulatedBenchLLMClient`, 0 ms latency, 2% errors, 16 workers):** `100,000` calls completed in **`49.378 s`** (**`2,025.18 calls/s`**, `p50/p95/p99 = 0.057 / 0.068 / 0.090 ms`, **`458.75 MiB`** peak RSS). Worker sweep (`1/4/8/16/32` at 1 ms latency): `506.5 / 1,643.7 / 2,278.5 / 2,383.0 / 2,391.2 calls/s`.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Fail-closed gating trades higher `NEEDS_REVIEW` volume during outages for zero silent leaks; SQLite WAL `NORMAL` with chunked streaming favors throughput while preserving crash recovery via `I5`.
- **10x Bottlenecks (`1M calls/day`, ~126 burst CPS):** (1) SQLite single-writer lock contention, (2) single-process Python GIL during parsing/FSM, and (3) Gemini TPM/cost (~372M tokens/day at 100% routing). **Remediation:** Partitioned PostgreSQL `AuditStorage`, `customer_ref`-keyed queue partitioning stateless workers (`P02` locality), and a local ONNX classifier pre-filter before Gemini.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Google Antigravity (Gemini) for architecture design, code generation, and test authoring.
- **Flawed Logic & Fix:** Initial FSM regex matched `"am i speaking with"` as an identity prompt and `"yes, speaking"` as confirmation, causing `P07` to falsely pass `ADV-013` when the agent only greeted the caller before disclosing debt. Separately, `approved (a|your) fee waiver` missed `"approved a 25% fee waiver"`, and `eval/runner.py` searched for `adversarial.calls.jsonl` (dot) while files used `_`, skipping adversarial eval. Adversarial tests caught these; tightening `_IDENTITY_PROMPT_RE` to explicit verification prompts (DOB/ID/address), handling percentage modifiers in `_ACTION_CLAIM_PATTERNS`, and supporting both filename patterns resolved all three bugs.
