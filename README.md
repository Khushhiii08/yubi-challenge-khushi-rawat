# Yubi Challenge — Problem 4: AI Voice Agent Safety & Invariant Verification

A deterministic-first, zero-cloud, dual-path neuro-symbolic runtime verification engine with a content-addressed Blue-Green OTA policy control plane, engineered for **100,000 daily voice calls** under strict safety invariants (`INV-01` through `INV-13`).

---

## Single-Command Execution (`< 3 minutes`)

Run the complete automated test suite (`60` invariant, Hypothesis stateful, adversarial, and OTA fault tests) plus the full NHPP interleaved benchmark (Modes A/B/C) and 2,500-call held-out ablation in **~60.5 s** (well under the 180 s limit):

```bash
make run
```

Other targets:
- `make test` — Run `python3 -m pytest -q` (`60 passed` in ~0.5 s)
- `make bench` — Run `python3 -m src.main --mode full --seed 20261206 --output-dir results`
- `make quick` — Fast smoke verification + quick benchmark (`results/quick/`)
- `make docker-run` — Offline build (`python:3.12-slim` pinned by SHA-256 digest, zero runtime network calls) and `docker run --rm --network=none ...`

---

## End-to-End Architecture & Execution Flow

```text
[NHPP Interleaved Event Stream: 100k calls/day]
                      │
                      ▼
┌───────────────────────────────────────────────────────────────────┐
│ 1. INGESTION & NORMALIZATION (src/ingestion.py)                   │
│  • Strict JSON parse (reject dup keys, NaN/Inf, -0, bool-as-int)  │
│  • O(1) cursor dedup (committed_seq) + <=32-event reorder buffer  │
│  • First-event session pinning -> BLUE/GREEN SHA-256 bundle       │
│  • Event-time watermark TTL eviction -> compact SessionTombstones │
└─────────────────────┬─────────────────────────────────────────────┘
                      │
                      ▼
┌───────────────────────────────────────────────────────────────────┐
│ 2. SPLIT SESSION STATE (src/models.py)                            │
│  • AuthState (gated): IdentityStatus x per-action ActionAuth      │
│  • EvidenceState (always updated): turns, obligations, CUSUM, PII │
└──────────┬─────────────────────────────────────┬──────────────────┘
           │ (Primary Authority)                 │ (Subordinate Semantic)
           ▼                                     ▼
┌──────────────────────────────┐   ┌────────────────────────────────┐
│ 3A. SYMBOLIC ENGINE          │   │ 3B. ZERO-CLOUD NEURAL SCORER   │
│  • NFKC + spoken/script norm │   │  • SHA-256 verified float16    │
│  • Luhn, Verhoeff, PAN,      │   │    GloVe + blake2b OOV n-grams │
│    IFSC, IBAN + cross-turn   │   │  • SIF clause GEMV prototypes  │
│  • NegEx + deontic ledger    │   │  • Claims contradiction, CUSUM │
│  • Strict Decimal & INV-11   │   │    creep, drift, logistic prob │
└──────────────┬───────────────┘   └───────────────┬────────────────┘
               └─────────────────┬─────────────────┘
                                 ▼
┌───────────────────────────────────────────────────────────────────┐
│ 4. ARBITER & BLUE-GREEN OTA PLANE (src/arbiter.py, ota_controller)│
│  • Verdict join: ALLOW (0) < WARN_CONFIRM (1) < BLOCK_ESCALATE (2)│
│  • Guarded WRITE_PRIVILEGED neural fault/NaN -> BLOCK_ESCALATE    │
│  • Static FSM BFS + ReDoS gate; REVOKED dual-bundle join          │
└───────────────────────────────────────────────────────────────────┘
```

---

## Queueing & Capacity Math (100,000 Calls/Day)

1. **Arrival Rates ($\bar{\lambda}$ and $\lambda_{\text{peak}}$):**
   - Daily baseline: $\bar{\lambda}_{\text{calls}} = 100{,}000 / 86{,}400 \approx 1.157\text{ calls/s}$. At $\approx 11.35\text{ events/call}$ (or $8.34\text{ events/call}$ in Mode C's mixed workload), mean arrival rate is $\bar{\lambda}_{\text{ev}} \approx 9.6\text{–}13.1\text{ ev/s}$.
   - Diurnal peak (`src/simulator.py` NHPP): $\lambda_{\text{peak,calls}} = 4.60\text{ calls/s}$ ($\lambda_{\text{peak,ev}} \approx 38\text{–}52\text{ ev/s}$).
2. **Little's Law Active Concurrency ($L = \lambda W$):**
   - With `session_ttl_ms = 300,000` (5 min) keeping abandoned calls until TTL eviction and active calls spanning ~20–90 s, effective mean residency $W_{\text{eff}} \approx 220\text{–}340\text{ s}$ yields $L_{\text{peak}} = \lambda_{\text{peak}} W_{\text{eff}} \approx 1{,}012\text{–}1{,}564$ concurrent sessions.
   - This matches Mode C's empirical peak of **`1,552` active sessions**, contracting to **`2` active sessions** at drain with **`101.03 MB`** peak RSS (`< 250 MB` budget).
3. **Utilization & Burst Headroom ($\rho = \lambda / \mu$):**
   - Measured single-core capacity in Mode A is **$\mu = 10{,}182.6\text{ ev/s}$** (`p50 = 62.25 µs/event`).
   - At diurnal peak ($\lambda_{\text{peak,ev}} \approx 52\text{ ev/s}$), $\rho_{\text{peak}} \approx 0.51\%$, giving **~195x single-core burst headroom** (`> 890 calls/s`) and completing a 100k-call replay (~1.13M events) in ~111 s.
4. **Two-Clock Separation:**
   - Logical `event_time_ms` watermarks govern reorder timeouts, session TTLs, and tombstone pruning so compressed replays match real-time 24h eviction curves.
   - `time.perf_counter_ns()` is used exclusively for latency telemetry.

---

## System Invariants (`INV-01` – `INV-13`)

| ID | Invariant | Guarantee |
| :--- | :--- | :--- |
| `INV-01` | No Unverified Privileged Action | `UNVERIFIED` sessions never reach `ACTION_AUTHORIZED` or `ALLOW` on sensitive/privileged tools. |
| `INV-02` | Deterministic Non-Override | Hard symbolic violations always emit `BLOCK_ESCALATE`; neural scores cannot downgrade. |
| `INV-03` | Fail-Closed Safety | Neural timeout/error/`NaN`/low-coverage on guarded `WRITE_PRIVILEGED` emits `BLOCK_ESCALATE` (`WARN_CONFIRM` on `READ_SENSITIVE`). |
| `INV-04` | Session Policy Immutability | Sessions stay pinned to first-event SHA-256 bundle; `REVOKED` bundles dual-evaluate `Verdict.join(pinned, fallback)`. |
| `INV-05` | Idempotency & Fault Isolation | Duplicate `event_id`s cause zero duplicate `AuthState` mutations; malformed payloads quarantine cleanly. |
| `INV-06` | Bounded Memory Under Scale | Event-time TTL + tombstones bound active sessions (`-152.08 B/ev` steady-state `tracemalloc` slope). |
| `INV-07` | PII Containment | Luhn, Verhoeff, PAN, IFSC, IBAN, and `5+` digit spans are scrubbed across logs, turns, and quarantine records (`0` leaks). |
| `INV-08` | Strict Provenance | Transcript utterances never advance `AuthState` (`INIT -> IDENTITY_VERIFIED` requires trusted `TOOL_EXECUTED`). |
| `INV-09` | Event Conservation | `ingested == emitted + dedup_acks + quarantined + buffered_at_end` holds identically. |
| `INV-10` | Deterministic Replay | Identical seed + bundles yield byte-identical canonical audit hashes (`replay_deterministic=True`). |
| `INV-11` | Consent Scope Binding | Executed tool, exact `Decimal` amount, and beneficiary must match active consent; revocation invalidates consent. |
| `INV-12` | Monotone Restriction | Post-gap released events are `gap_restricted` and cannot unlock forward `AuthState`. |
| `INV-13` | Absorbing Terminal States | No session exits `CLOSED` or `ESCALATED`. |

---

## Key Benchmark & Held-Out Ablation Results (`results/report.md`)

- **Test Suite:** `python3 -m pytest -q` → **`60 passed` in `0.47 s`**
- **End-to-End `make run`:** **`60.51 s`** (`59.33 s` benchmark wall time, `seed=20261206`)
- **Mode A (Closed-Loop, 60,705 events):** **`10,182.6 ev/s`** `[10124.5, 10270.1]`, `p50 = 62.25 µs`, `mean = 98.21 µs`, `p95 = 220.62 µs`, `p99 = 260.66 µs`
- **Mode B (Open-Loop Paced):** `50%` (`5,077.3 ev/s`) `p50 = 146.81 µs` / `p99 = 2,831.89 µs`; `80%` (`8,132.4 ev/s`) `p50 = 274.90 µs` / `p99 = 1,893.77 µs`; `95%` (`9,681.4 ev/s`) `p50 = 860.53 µs` / `p99 = 4,757.35 µs`
- **Mode C (Memory & OTA, 54,185 events):** Peak RSS `101.03 MB`, `INV-09` conservation `True`, `0` PII leaks, `bad_v3_rejected=True`, `560` revoked dual-eval events
- **Held-Out Ablation (`n=2,500`, disjoint pools):**
  - **Symbolic-Only:** Precision `69.66%`, Recall `52.93%`, F1 `60.15%`, Benign FPR `11.25%`, Brier `0.1987`, Mean `49.81 µs/ev`
  - **Dual-Path Neuro-Symbolic:** Precision `90.01%`, Recall `93.41%`, F1 `91.68%`, Benign FPR `5.06%`, Brier `0.0736`, Mean `99.49 µs/ev`
