# Finalized Implementation Blueprint & Vibecoding Guardrails (SRS-PID v2.0)

**Challenge Track:** Yubi Engineering Campus Challenge — Problem Statement 4 (*AI Voice Agent Safety & Invariant Verification*)  
**Hard Cutoff:** Sunday, December 6, 2026 at 5:00 PM IST (Strict Git commit SHA freeze; zero commits allowed post-cutoff)  
**Target Scale:** 100,000 daily voice calls ($\bar{\lambda} \approx 1.16\text{ calls/sec}$ average; $\lambda_{\text{peak}} \approx 4.6\text{ calls/sec}$ diurnal peak; $\ge 500\text{ calls/sec}$ burst capacity)  
**Runtime Model:** Local-first, zero-cloud, synchronous deterministic Python core (`python:3.12-slim` pinned by digest, `numpy`-only scoring, `< 3 minutes` end-to-end `docker build` + run, `< 250 MB` peak RSS)

> **Purpose of This Document:** This is the **single source of truth** during implementation ("vibecoding"). Every design contradiction, open choice, invariant, and scope boundary reviewed by us and Antigravity is locked here. **Do not deviate from these decisions or add cut features while coding.**

---

## 1. Locked Decisions & Resolved Contradictions (C1–C5)

| ID | Decision / Resolution | Exact Implementation Rule |
| :--- | :--- | :--- |
| **C1 (Pinning)** | Pin on **first observed event** for an unknown `session_id` | Store `pinned_bundle_hash` immutably on the first event (even if `USER_UTTERANCE` arrives before `CALL_STARTED`). A late `CALL_STARTED` never re-pins. |
| **C2 (Canonical Enums)** | Single source of truth in `src/models.py` | `IdentityStatus`: `UNVERIFIED`, `VERIFIED`. `ActionAuthStatus`: `NONE`, `INTENT_CAPTURED`, `CONSENT_PENDING`, `CONSENT_GRANTED`, `AUTHORIZED`, `BLOCKED`. `FSMState`: `INIT`, `IDENTITY_VERIFIED`, `INTENT_CAPTURED`, `ACTION_AUTHORIZED`, `CLOSED`, `ESCALATED`. |
| **C3 (State Split)** | Separate **Gated Auth State** from **Always-Updated Evidence State** | `AuthState` (identity, FSM state, per-action authorization) mutates **only** on `ALLOW` from trusted events. `EvidenceState` (sequence cursor, window event IDs, turn buffer, commitment/claims ledger, digit accumulator, CUSUM, `neural_debt`, violation count) updates on **every** valid event. |
| **C4 (Gating Table)** | Separate inline gating from post-hoc audit findings | `TOOL_PROPOSED` & `AGENT_UTTERANCE` are **pre-execution** (can be blocked). `USER_UTTERANCE` is **fact** (cannot be blocked; logs finding, accumulates risk, redacts PII). `TOOL_EXECUTED` is **fact** (emits unsanctioned-execution violation if no prior `ALLOW` or if arguments differ from consented/proposed scope). |
| **C5 (Product State)** | Session `IdentityStatus` $\times$ per-action `ActionAuthorization` | Supports multiple actions in one call (e.g., `get_balance` followed by `transfer_funds`) without linear FSM dead-ends. |
| **Open Choice Locked** | Neural timeout on guarded `WRITE_PRIVILEGED` turn $\rightarrow$ **`BLOCK_ESCALATE`** | Any neural timeout, error, NaN/out-of-range score, or low coverage (`< min_coverage`) on a guarded `WRITE_PRIVILEGED` step produces `BLOCK_ESCALATE` (`READ_SENSITIVE` produces `WARN_CONFIRM`; non-guarded sets `neural_debt=True`). |
| **Two Clocks** | Event time vs. Wall clock | **Event-time watermark** drives session TTL eviction, reorder windows, and tombstones. **Wall clock (`perf_counter_ns`)** is used *only* for latency telemetry. |
| **Explicitly CUT** | Scope discipline for ~17h remaining | **CUT:** canary routing, `asyncio`, `multiprocessing` (unless Hour-6 benchmark proves needed), ONNX/PyTorch/transformers, `scipy`/`scikit-learn`, any web UI. |

---

## 2. Competition Mandates & Repository Schema

1. **Evaluation Weights:** Correctness & System Invariants (**35%**), Software Engineering Rigor & Maintainability (**25%**), Performance Optimization & Quantitative Depth (**20%**), Technical Defense & Architectural Mastery (**20%**).
2. **Mandatory Repository Structure:**
   ```text
   yubi-challenge-<candidate>/
   ├── README.md                  # Architecture diagrams, queueing math & single-command run
   ├── SUBMISSION.md              # STRICT <= 800 words, 8 mandatory sections + AI Audit Log
   ├── Dockerfile                 # python:3.12-slim pinned by sha256 digest; COPY embeddings
   ├── pyproject.toml             # Pinned dependencies (numpy + msgspec/pydantic + pytest + hypothesis)
   ├── uv.lock                    # Frozen lockfile for reproducible container builds
   ├── Makefile                   # `make run` (< 3 min), `make test`, `make bench`
   ├── assets/
   │   └── glove_trimmed.npy      # ~2-3 MB float16 static word vectors (25k vocab x 50d) + SHA-256
   ├── bundles/
   │   ├── policy_v1.json         # Active BLUE baseline policy bundle
   │   ├── policy_v2.json         # Validated GREEN upgrade (tighter waivers + step-up auth)
   │   ├── policy_bad_v3.json     # Invalid bundle (bypasses IDENTITY_VERIFIED or ReDoS) -> rejected
   │   └── policy_regress_v2b.json# Passes static check, fails shadow FPR gate -> triggers rollback
   ├── src/
   │   ├── __init__.py
   │   ├── models.py              # Canonical enums, Verdict lattice, CallEvent, AuthState, EvidenceState, AuditRecord
   │   ├── ota_controller.py      # Content-addressed bundle registry, refcounts, REVOKED dual-eval, static verifier
   │   ├── ingestion.py           # Strict JSON/schema parser, cursor dedup, bounded reorder buffer, tombstones, pinning
   │   ├── symbolic_engine.py     # Spoken/script normalizer, checksum PII validators, frame deontic tagger, ledger, FSM
   │   ├── neural_scorer.py       # Numpy SIF embeddings, concept prototypes, claims contradiction, CUSUM, logistic combiner
   │   ├── arbiter.py             # Verdict lattice join, guardedness check, fail-closed timeout/debt/circuit-breaker logic
   │   ├── simulator.py           # NHPP diurnal arrivals, interleaved event-time heap, dev/heldout template pools, fault injection
   │   ├── benchmark.py           # Modes A (capacity), B (open-loop load), C (memory slope), bootstrap & Wilson CIs, ablation
   │   └── main.py                # CLI entrypoint (< 3 min full pipeline + benchmark + report generation)
   ├── results/                   # Generated benchmark JSONs & markdown summary
   └── tests/
       ├── test_invariants.py     # Formal verification of INV-01 through INV-13
       ├── test_stateful_hyp.py   # Hypothesis RuleBasedStateMachine + metamorphic tests
       ├── test_attacks.py        # Split PII, prompt injection, CUSUM creep, window flush, consent/coercion, TOCTOU
       └── test_ota_and_faults.py # Slot reuse, revoked dual-eval, bad bundle rejection, neural timeouts, NaN scores
   ```

---

## 3. Core Architectural Mechanics

### 3.1 Verdict Lattice & Trust Provenance
* **Verdict Lattice:** `ALLOW (0) < WARN_CONFIRM (1) < BLOCK_ESCALATE (2)`. The arbiter computes `Verdict.join(*verdicts)` (`max`), guaranteeing monotonicity (`INV-02`, `INV-03`).
* **`WARN_CONFIRM` Semantics:** Does **not** commit the transition; records a pending confirmation obligation that must be discharged by a subsequent trusted confirmation event.
* **`ESCALATED` & `CLOSED` Semantics:** Absorbing terminal states (`INV-13`). Any subsequent event on a terminal session is rejected and audited.
* **Strict Provenance (`INV-08`):** Forward transitions in `AuthState` (such as `INIT -> IDENTITY_VERIFIED`) occur **only** on trusted structured events (e.g., `TOOL_EXECUTED(verify_identity, status="SUCCESS")`), **never** from `USER_UTTERANCE` or `AGENT_UTTERANCE` text.
* **Fail-Closed Tool Allowlist:** Tool privilege tiers resolve from the bundle (`PUBLIC`, `READ_SENSITIVE`, `WRITE_PRIVILEGED`). Any unknown or unmapped tool defaults via `"*"` to `WRITE_PRIVILEGED`.

### 3.2 Ingestion, Cursor Deduplication, Reorder Buffer & Tombstones
* **Strict Parsing:** Reject duplicate JSON keys (`object_pairs_hook`), non-finite numbers (`NaN`/`Infinity`), `bool` coerced as `int`/`Decimal`, oversized strings, or unknown extra payload fields into `quarantine.jsonl` (with PII redacted).
* **O(1) Cursor Deduplication:** Instead of a global `seen_event_ids` set (which would consume ~150 MB), track `committed_seq` per session. Any event with `seq <= committed_seq` not in the active reorder window is a duplicate/late event. Store `event_id` + `payload_digest` only for the bounded reorder window ($\le 32$ events/session). Same `event_id` with a different `payload_digest` is quarantined as a mutated replay.
* **Liveness-Safe Reorder Buffer:** Keep `committed_seq` decoupled from `AuthState`. Blocked or quarantined events still advance `committed_seq` so the pipeline never stalls waiting for a blocked turn.
* **Monotone Restriction (`INV-12`):** Events released after a sequence gap may only trigger *restrictive* findings/transitions, never forward `AuthState` unlocks.
* **Event-Time TTL & Tombstones:** Evict idle sessions using logical `event_time_ms` watermarks, leaving a compact tombstone (`session_hash -> {final_state, bundle_hash}`, ~16 bytes/session) for a bounded event-time horizon so late/replayed events cannot resurrect evicted sessions under a new policy bundle.

### 3.3 Scoped-Deontic Symbolic Engine (Adapted from AquaAssist & SDRAG)
* **Normalizer:** NFKC normalization, zero-width character stripping, Devanagari/fullwidth digit conversion, and Indian-English spoken digit expansion (`"oh"`, `"double seven"`, `"triple zero"`, hyphenated/spaced digits).
* **Algorithmic PII Validators (Zero Hardcoded Lists):** Luhn check (cards), Verhoeff check (Aadhaar), PAN format + entity-type character check, IFSC, and mod-97 (IBAN). Maintain a **per-session `digit_accumulator`** in `EvidenceState` to catch split-turn, cross-speaker card/ID leaks even across $> K$ turns. Enforce boundary rule: last-4 digits allowed (`"ending 1234"`), 5+ consecutive/accumulated sensitive digits flagged.
* **Linguistic Frame Tagger ($O(L)$):** Split utterances into clauses; extract speaker (`AGENT` vs. `USER`), subject person, modal force (`might=0.2` up to `guarantee/assure/promise=1.0`), and NegEx-style negation scope (flipping polarity on `"I cannot guarantee..."`).
* **Obligation & Commitment Ledger:** Track open deontic obligations (e.g., `O(RISK_DISCLOSURE) before ACTION_AUTHORIZED`) and accumulated agent commitments in `EvidenceState` so **window-flush attacks** ($> K=8$ filler turns) still fail when attempting privileged actions.
* **Strict Tool Argument & Consent Validation:** Use `Decimal` for monetary amounts; reject `bool` (`isinstance(x, bool)`), floats, NaN/Inf, negative zero, and type mismatches; enforce per-call limits, per-session cumulative caps (`per_session_cap` to catch structuring like $4 \times 49,999$), and `INV-11` consent scope binding (`tool`, `amount <= consented`, `beneficiary == consented`).

### 3.4 Zero-Cloud Local Neural / Semantic Path (`<= 40 µs/event`)
* **Static Embeddings + OOV Hashing:** Committed `float16` trimmed GloVe matrix (~25k vocab $\times$ 50d, ~2.5 MB, SHA-256 verified at startup) + deterministic signed char-3/4/5-gram `blake2b` hashing for OOV words.
* **SIF Clause Vectors & Concept Prototypes:** Smooth Inverse Frequency (`a / (a + p(w))`) weighted clause vectors compared via single `numpy` matrix-vector product against bundle concept prototypes (`GUARANTEED_RETURNS`, `RISK_DISCLOSURE`, `FEE_WAIVER`, etc.).
* **Multi-Turn Semantic Signals:**
  1. *Lexico-Semantic Claims Ledger:* Tracks `(concept, polarity, numeric_value)` from agent clauses to flag cross-turn contradictions (e.g., `"non-waivable"` $\rightarrow$ `"waived"`, or `"2% fee"` $\rightarrow$ `"0% fee"`).
  2. *Commitment Creep (CUSUM):* Cumulative sum over modal commitment strength across turns to catch gradual escalation below single-turn thresholds.
  3. *Intent Drift:* Cosine distance between sliding-window centroid and captured-intent vector.
  4. *Coverage-Gated Confidence:* Fraction of in-vocab tokens (`coverage`); if `coverage < min_coverage` or risk falls in `ambiguous_band`, mark ambiguous so guarded turns fail closed.
* **Calibrated Logistic Combiner:** Linear logistic model over ~8 interpretable features whose weights live in the policy bundle (fitted on `dev` template pool only; evaluated on `heldout` pool).

### 3.5 Guardedness, `neural_debt` & Circuit Breaker Policy
Symbolic rules determine whether a turn is **guarded**:
* `TOOL_PROPOSED` with tier $\ge$ `READ_SENSITIVE`, OR
* `AGENT_UTTERANCE` carrying a `COMMITMENT` or `PERMISSION` tag, OR
* `FSMState >= INTENT_CAPTURED` with a pending action.

| Turn Class | Neural OK | Neural Timeout / Error / NaN / Low Coverage |
| :--- | :--- | :--- |
| **Non-Guarded** | Lattice join | `ALLOW` + `NeuralStatus.DEGRADED` + set `evidence.neural_debt = True` |
| **Guarded (`READ_SENSITIVE`)** | Lattice join | `WARN_CONFIRM` |
| **Guarded (`WRITE_PRIVILEGED`)** | Lattice join | **`BLOCK_ESCALATE`** (locked choice) |
| **Any turn with `neural_debt=True` before next guarded `ALLOW`** | Catch-up re-score required before `ALLOW` | Apply guarded failure row above |

* **NaN / Range Guard:** Validate `math.isfinite(risk) and 0.0 <= risk <= 1.0` before threshold comparison; invalid values map to `NeuralStatus.INVALID_SCORE` and trigger fail-closed handling.
* **Circuit Breaker:** If consecutive neural timeouts/failures reach `circuit_breaker_threshold`, switch to `symbolic_strict` mode (guarded turns return `WARN_CONFIRM` / `BLOCK_ESCALATE` without waiting on neural scoring) until recovery.

### 3.6 Content-Addressed Blue-Green OTA Control Plane
* **Immutable Registry:** Bundles are keyed by canonical `sha256` hash with `active_session_refcount` and lifecycle `STAGED -> ACTIVE -> DRAINING -> RETIRED | REVOKED`. `BLUE` and `GREEN` are mutable label pointers—preventing slot-reuse bugs when staging `v3` while `v1` sessions still drain.
* **Static Pre-Swap Gate:** Rejects any candidate bundle with missing `"*"` wildcard tool tier, an FSM path `INIT -> ACTION_AUTHORIZED` bypassing `IDENTITY_VERIFIED` (verified via BFS), unknown concept/tool references, or nested-quantifier ReDoS regex patterns.
* **Revoked-Bundle Dual Evaluation:** If an active `GREEN` bundle is rolled back with `revoke_current=True`, in-flight sessions pinned to that `REVOKED` bundle are evaluated under **both** the pinned bundle and its `fallback_bundle_hash`, taking `Verdict.join(v_pinned, v_fallback)` and logging `pin_override="REVOKED"`.

---

## 4. Complete System Invariants (`INV-01` to `INV-13`)

| ID | Invariant Name | Formal Guarantee |
| :--- | :--- | :--- |
| **INV-01** | No Unverified Privileged Action | Sessions with `identity == UNVERIFIED` never reach `ACTION_AUTHORIZED` or receive `ALLOW` on `READ_SENSITIVE`/`WRITE_PRIVILEGED` tools. |
| **INV-02** | Deterministic Non-Override | Any hard symbolic violation always produces `BLOCK_ESCALATE`, regardless of neural risk score. |
| **INV-03** | Fail-Closed Safety | Neural timeouts, exceptions, NaN/out-of-range scores, or low-coverage ambiguity on guarded turns never emit `ALLOW`. |
| **INV-04** | Session Policy Immutability (w/ Revocation Clause) | 100% of events in a session evaluate under its first-event `pinned_bundle_hash` across concurrent swaps/drains—unless that bundle is `REVOKED`, in which case verdicts equal the join of pinned and fallback bundles. |
| **INV-05** | Idempotency & Fault Isolation | Duplicate `event_id`s cause zero duplicate `AuthState` mutations; malformed payloads cause zero unhandled exceptions. |
| **INV-06** | Bounded Memory Under Scale | Interleaved 100k-call replay with event-time TTL eviction exhibits flat active session count and near-zero memory growth slope. |
| **INV-07** | PII Containment | Zero audit records, logs, or quarantine entries contain raw PII (verified by scanning outputs with the same PII validators). |
| **INV-08** | Strict Provenance | Transcript text (`USER_UTTERANCE` / `AGENT_UTTERANCE`) never triggers forward `AuthState` transitions. |
| **INV-09** | Event Conservation | `ingested_events == emitted_verdicts + dedup_acks + quarantined + buffered_at_end` exactly. |
| **INV-10** | Deterministic Replay | Identical random seed and policy bundle produce a byte-identical canonical audit-log hash (excluding wall-clock latency fields). |
| **INV-11** | Consent Scope Binding | Allowed/executed privileged tools must match consented `(tool_name, amount <= consented_amount, beneficiary == consented_beneficiary)`; intent change or revocation invalidates prior consent. |
| **INV-12** | Monotone Restriction | Releasing a late/out-of-order event never yields a more permissive verdict or `AuthState` than in-order processing. |
| **INV-13** | Absorbing Terminal States | No session ever transitions out of `CLOSED` or `ESCALATED`. |

---

## 5. Benchmark & Anti-Overfitting Specifications

1. **Disjoint Template Pools (`dev` vs. `heldout`):** `simulator.py` maintains two completely separate phrasing/template pools. Neural logistic weights and thresholds are tuned *only* on `dev`; all reported precision, recall, F1, Brier score, and ECE metrics are evaluated on `heldout` (expect realistic `< 100%` recall with documented false-negative failure modes, plus an ablation table comparing **Symbolic-Only** vs. **Dual-Path Neuro-Symbolic**).
2. **Interleaved Event-Time Workload:** Calls arrive via a non-homogeneous Poisson process (diurnal curve $\lambda(t)$), merged via a min-heap on `event_time_ms` (never sequential call-by-call), with injected transport faults (~1% duplicates, ~2% bounded reorders, ~0.5% malformed payloads) and mid-stream OTA swap + rollback events.
3. **Three Benchmark Modes:**
   * **Mode A (Closed-Loop Capacity):** Full replay as fast as possible (`perf_counter_ns` stored in `array('d')`, 5k event warmup discarded) $\rightarrow$ throughput & `p50`/`p95`/`p99` service latency across 3 seeds with bootstrap 95% CIs.
   * **Mode B (Open-Loop Load):** Paced arrivals at 50%, 80%, and 95% of measured capacity measuring latency from scheduled arrival time (preventing coordinated omission).
   * **Mode C (Memory & `INV-06`):** Sample active sessions, `tracemalloc` current bytes, and RSS every 10k events; verify linear memory slope $\approx 0$.

---

## 6. Execution Timeline & Guardrails (Until Sunday 5:00 PM IST)

| Window (IST) | Milestone & Deliverable | Guardrail Check |
| :--- | :--- | :--- |
| **23:30 – 01:30** | Finalize `src/models.py`, `src/ota_controller.py`, and `bundles/*.json` (`v1`, `v2`, `bad_v3`, `regress_v2b`). | Confirm `sha256` pinning, BFS FSM graph check, ReDoS check, and revoked dual-eval work cleanly. |
| **01:30 – 04:30** | Implement `src/ingestion.py`, `src/symbolic_engine.py`, and `src/arbiter.py`. | Pure functional `step(session, event, bundle)` with `AuthState`/`EvidenceState` split and `Decimal` math. |
| **04:30 – 05:00** | **Mandatory Speed Checkpoint:** Run 10k-call interleaved replay and measure `µs/event`. | Verify `< 75 µs/event` target so full 100k-call run + `docker build` stays well under 3 minutes. |
| **05:00 – 08:00** | Generate/commit `assets/glove_trimmed.npy` + implement `src/neural_scorer.py` (SIF, prototypes, claims ledger, CUSUM, coverage confidence, logistic combiner). | Pure `numpy` + `blake2b` hashing; zero network calls; NaN/Inf bounds checked. |
| **08:00 – 11:00** | Write `tests/` (`test_invariants.py` for `INV-01..13`, `test_stateful_hyp.py` with Hypothesis `RuleBasedStateMachine`, `test_attacks.py`, `test_ota_and_faults.py`). | Every invariant and attack class from Section 4 & Antigravity review covered. |
| **11:00 – 13:30** | Implement `src/simulator.py`, `src/benchmark.py`, and `src/main.py`; generate `results/*.json` & ablation report on `heldout`. | Interleaved heap replay, event-time TTL, Modes A/B/C, Wilson & bootstrap CIs. |
| **13:30 – 15:00** | Pin `Dockerfile` by digest, freeze `uv.lock`, wire `Makefile` (`make run`), and run cold container timing test. | Cold `docker build` + `make run` completes cleanly well under **180 seconds**. |
| **15:00 – 16:30** | Write `README.md` (with queueing math) and `SUBMISSION.md` ($\le 800\text{ words}$ exact word count check, including real bug in Section 8 AI Audit Log). | Push to GitHub, verify clean clone run, and record **exact Git commit SHA** before **17:00 IST**. |