**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Khushi Rawat
**Institution & Roll Identifier:** Vellore Institute of Technology, Andhra Pradesh (VIT-AP) | 23BCE7131
**GitHub Repository Link:** https://github.com/Khushhiii08/yubi-challenge-khushi-rawat
**Target Commit Hash:** b4b71895afc0d707b6300757b735390145d97457

## 1. Problem Definition
Voice agents handling 100,000 daily calls (~1.16 calls/s mean, ~4.6 peak) risk policy breaches, unauthorized transfers, and PII leaks under single-turn regexes or LLM judges. We need a deterministic-first verifier enforcing hard invariants across interleaved streams, malformed payloads, and live policy updates without failing open.

## 2. Solution Approach with usecase
For a wealth transfer call:
1. **Ingestion (`src/ingestion.py`):** Rejects duplicate keys, `NaN`, `-0`, and `bool` numbers; deduplicates via `committed_seq`; reorders gaps (`<=32`); pins sessions on first event to active bundle SHA-256.
2. **State Split (`src/models.py`):** Isolates gated `AuthState` (`IdentityStatus` x `ActionAuthorization`) from always-updated `EvidenceState` (turns, obligations, digit accumulator, CUSUM).
3. **Dual-Path Verification (`src/symbolic_engine.py`, `src/neural_scorer.py`):** Enforces PII, `Decimal` consent, and obligations before semantic scoring (paraphrases, contradictions, CUSUM).
4. **Arbiter (`src/arbiter.py`):** Joins verdicts (`ALLOW < WARN_CONFIRM < BLOCK_ESCALATE`).
**Trade-Off:** Locked `BLOCK_ESCALATE` on guarded `WRITE_PRIVILEGED` neural timeouts, `NaN`s, or low coverage, preventing unverified transfers while a circuit breaker stops cascades.

## 3. User Interface Design wherever applicable
Headless inline middleware (`SafetyPipeline`) with no web UI, driven via `make run` / `python3 -m src.main` emitting `AuditRecord`s, `results/summary.json`, and `results/report.md`.

## 4. System Architecture & Technical Approach
Verdicts form a join-semilattice `max(ALLOW=0, WARN_CONFIRM=1, BLOCK_ESCALATE=2)` over product state `IdentityStatus x ActionAuthorization`, avoiding FSM dead-ends. Two clocks prevent skew: `event_time_ms` watermarks drive reorder timeouts, `session_ttl_ms`, and `SessionTombstone` eviction, while `perf_counter_ns` measures wall latency only.

The **Symbolic Engine** runs O(L) NFKC, zero-width, Devanagari, and spoken-digit normalization, algorithmic PII checks (Luhn, Verhoeff, PAN, IFSC, IBAN, cross-turn `digit_accumulator`), NegEx framing, and `Decimal` `INV-11` checks. The **Neural Scorer** verifies SHA-256 `float16` embeddings (`4108x50`) plus `blake2b` ngram OOV vectors, computing SIF GEMVs, a claims ledger, zero-decay CUSUM, intent drift, and logistic risk in `numpy`. The **OTA Controller** (`src/ota_controller.py`) stores SHA-256 bundles with refcounts, rejects auth-bypassing FSMs or ReDoS, and dual-evaluates `REVOKED` sessions via `Verdict.join(pinned, fallback)`.

## 5. Invariants, Concurrency & Edge Conditions
Thirteen invariants (`INV-01`–`INV-13`) guarantee: no unverified `ACTION_AUTHORIZED`; symbolic non-override; fail-closed guarded turns; session pinning with `REVOKED` dual-eval; idempotency and quarantine isolation; bounded memory; zero PII leaks; transcript non-provenance; event conservation; deterministic replay; consent/TOCTOU binding; monotone post-gap restriction; and absorbing terminal states. Sixty `pytest` tests—Hypothesis `RuleBasedStateMachine`, 4 metamorphic checks, split-turn PII, prompt/JSON injection, window flush, `4x49999` structuring, and fault injection—verify them.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Apple M4 (10 cores, 24 GB RAM), macOS 27.2.1, Python 3.14.7 (`python:3.12-slim` in `Dockerfile`), `numpy==2.5.3`, `seed=20261206`, disjoint `dev`/`heldout` pools.
- **Mode A (60,705 events, 3 seeds):** `10,182.6 ev/s` (`[10124.5, 10270.1]`), `p50=62.25 µs`, `mean=98.21 µs`, `p95=220.62 µs`, `p99=260.66 µs`.
- **Mode B (Open-Loop):** 50% `p50=146.81 µs` / `p99=2,831.89 µs`; 80% `p50=274.90 µs` / `p99=1,893.77 µs`; 95% `p50=860.53 µs` / `p99=4,757.35 µs`.
- **Mode C (54,185 events):** Peak RSS `101.03 MB`, peak active `1,552` (final `2`), `tracemalloc` slope `-152.079 B/ev`, `INV-09` `True`, `0` PII leaks, `560` revoked dual-evals.
- **Heldout Ablation (`n=2,500`):** Symbolic-Only: Precision `69.66%`, Recall `52.93%`, F1 `60.15%`, FPR `11.25%`, Brier `0.1987`, `49.81 µs/ev`. Dual-Path: Precision `90.01%`, Recall `93.41%`, F1 `91.68%`, FPR `5.06%`, Brier `0.0736`, ECE `0.2017`, `99.49 µs/ev` (54 FNs: pre-disconnect injections/idioms; 85 fail-closed FPs: OOV/5-digit edges).

## 7. Trade-Off Analysis & Scalability Limits
Static `float16` SIF embeddings + `blake2b` OOV hold RSS at `101 MB` offline, trading idiomatic recall (`0/39` `subtle_heldout_fn`), while fail-closed OOV gating trades `5.06%` FPR for zero unverified `WRITE_PRIVILEGED` actions. At 10x scale (`1M` calls/day), GIL serialization, `json.loads` hooks, and per-session dicts bottleneck; remediation shards by `session_id` across workers, `mmap`s weights, uses `msgspec`, and adds an async audit ring buffer.

## 8. AI Assistance Audit Log (Mandatory)
Built with **Antigravity** (Gemini and Claude). Four AI bugs diagnosed and fixed:
1. **OTA Label (`src/ota_controller.py`):** `rollback_to_bundle()` updated `target_rec.lifecycle` without updating `self.labels[self.active_label]`, leaving new calls on `REVOKED` bundles; fixed by repointing the label.
2. **Cache & Sticky PII (`src/symbolic_engine.py`, `src/neural_scorer.py`):** `id(bundle_payload)` keys risked stale rules, while `digit_accumulator` re-flagged digit-free turns and single-turn Luhn suffixes; fixed with SHA-256 keys, `turn_digits != ""`, and boundary checks.
3. **Disclaimer Negation (`src/symbolic_engine.py`):** `"does not guarantee"` negated `RISK_DISCLOSURE`, blocking `OBL-DISCLOSE-01`; fixed via `_discloses_without_undermining`.
4. **Quarantine Gap (`tests/test_stateful_hyp.py`):** Asserted `records == []` on quarantined `-0`, failing when `_record_quarantined_seq_gap` drained buffered `seq=1` under `INV-12`; updated test to verify `seq > q_seq`.
