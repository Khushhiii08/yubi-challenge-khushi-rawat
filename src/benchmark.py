from __future__ import annotations

from array import array
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
import resource
import sys
import time
import tracemalloc
from typing import Any, Callable, Sequence

import numpy as np

from .arbiter import NeuralEvaluation, SafetyPipeline
from .models import AuditRecord, CallEvent, SessionState, Verdict
from .neural_scorer import ASSETS_DIR, NeuralScorer, create_default_neural_scorer
from .ota_controller import BundleValidationError, OTAController
from .simulator import (
    FaultConfig,
    SimStreamItem,
    SimulatedWorkload,
    generate_workload,
    verify_template_pools_disjoint,
)
from .symbolic_engine import normalize_text, scan_pii

BUNDLES_DIR = Path(__file__).resolve().parent.parent / "bundles"


def load_bundles(bundles_dir: Path = BUNDLES_DIR) -> dict[str, dict[str, Any]]:
    names = {
        "v1": "policy_v1.json",
        "v2": "policy_v2.json",
        "bad_v3": "policy_bad_v3.json",
        "regress_v2b": "policy_regress_v2b.json",
    }
    out: dict[str, dict[str, Any]] = {}
    for key, fname in names.items():
        with (bundles_dir / fname).open("r", encoding="utf-8") as fh:
            out[key] = json.load(fh)
    return out


# ---------------------------------------------------------------------------
# Pure Statistical & Telemetry Helpers (zero scipy / sklearn)
# ---------------------------------------------------------------------------


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Exact Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    z2 = z * z
    n = float(total)
    p = float(successes) / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))
    return (max(0.0, center - margin), min(1.0, center + margin))


def bootstrap_ci_95(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    rng: np.random.Generator,
    n_boot: int = 400,
    max_sample: int = 16_384,
) -> tuple[float, float]:
    """Low-memory 1D bootstrap 95% CI (never allocates 2D (n_boot, N) arrays)."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return (0.0, 0.0)
    if n > max_sample:
        sub_idx = rng.choice(n, size=max_sample, replace=False)
        arr = arr[sub_idx]
        n = max_sample
    if n == 1:
        v = float(stat_fn(arr))
        return (v, v)

    stats = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        stats[b] = float(stat_fn(arr[idx]))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return (float(lo), float(hi))


def compute_brier_and_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute Brier score and n_bins Expected Calibration Error using pure numpy."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = int(yt.shape[0])
    if n == 0:
        return (0.0, 0.0)

    brier = float(np.mean((yp - yt) ** 2))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        lo = edges[i]
        hi = edges[i + 1]
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(yt[mask]))
            conf = float(np.mean(yp[mask]))
            ece += (float(cnt) / float(n)) * abs(acc - conf)
    return (brier, float(ece))


def get_rss_mb() -> float:
    """Return process RSS in MiB (prefers live Linux /proc/self/statm when present)."""
    statm = Path("/proc/self/statm")
    if statm.exists():
        try:
            parts = statm.read_text(encoding="utf-8").split()
            if len(parts) >= 2:
                rss_pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return (rss_pages * page_size) / (1024.0 * 1024.0)
        except Exception:
            pass
    maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return maxrss / (1024.0 * 1024.0)
    return maxrss / 1024.0


def ols_slope(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Closed-form ordinary least squares linear slope."""
    n = len(xs)
    if n < 2 or n != len(ys):
        return 0.0
    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 1e-18:
        return 0.0
    return num / den


def _canonical_audit_hash(records: Sequence[AuditRecord]) -> str:
    serialized = [
        {
            "event_id": rec.event_id,
            "session_id": rec.session_id,
            "call_id": rec.call_id,
            "seq": rec.seq,
            "verdict": rec.verdict.name,
            "bundle_version": rec.bundle_version,
            "bundle_hash": rec.bundle_hash,
            "pin_override": rec.pin_override,
            "neural_status": rec.neural_status.value,
            "findings": [
                {
                    "code": f.code,
                    "verdict": f.verdict.name,
                    "hard": f.hard,
                    "detail": f.detail,
                    "source": f.source,
                }
                for f in rec.findings
            ],
        }
        for rec in records
    ]
    encoded = json.dumps(serialized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _make_pipeline_v2(
    bundles: dict[str, dict[str, Any]],
    scorer: NeuralScorer | None,
    *,
    session_ttl_ms: int = 300_000,
    tombstone_ttl_ms: int = 1_800_000,
) -> SafetyPipeline:
    ota = OTAController()
    ota.stage_bundle(bundles["v2"], label="BLUE")
    ota.promote_label("BLUE")
    return SafetyPipeline(
        ota,
        neural_scorer=scorer,
        session_ttl_ms=session_ttl_ms,
        tombstone_ttl_ms=tombstone_ttl_ms,
    )


# ---------------------------------------------------------------------------
# Mode A: Closed-Loop Capacity Benchmark
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ModeAResult:
    seeds: list[int]
    total_events: int
    measured_events: int
    warmup_events_per_seed: int
    throughput_ev_per_sec: float
    throughput_ci95: list[float]
    mean_us: float
    p50_us: float
    p50_ci95: list[float]
    p95_us: float
    p95_ci95: list[float]
    p99_us: float
    p99_ci95: list[float]
    arbiter_mean_us: float
    arbiter_p50_us: float
    per_seed_throughput: list[float]
    per_seed_p99_us: list[float]


def run_mode_a_capacity(
    *,
    bundles: dict[str, dict[str, Any]],
    scorer: NeuralScorer,
    seeds: Sequence[int] = (20261206, 20261207, 20261208),
    calls_per_seed: int = 3_000,
    warmup_events: int = 5_000,
) -> ModeAResult:
    """Measure closed-loop service latency and capacity across multiple seeds."""
    latencies_us = array("d")
    arbiter_lats_us = array("d")
    per_seed_tp: list[float] = []
    per_seed_p99: list[float] = []
    total_ev = 0

    for seed in seeds:
        workload = generate_workload(
            num_calls=calls_per_seed,
            split="dev",
            seed=seed,
            faults=FaultConfig(),
            include_ota_schedule=False,
        )
        pipe = _make_pipeline_v2(bundles, scorer)
        seed_lats = array("d")
        ev_idx = 0
        measured_elapsed_ns = 0

        for item in workload.items:
            if item.kind != "EVENT" or item.raw_payload is None:
                continue
            t0 = time.perf_counter_ns()
            _, recs = pipe.process_event(item.raw_payload)
            t1 = time.perf_counter_ns()
            dt_ns = t1 - t0
            total_ev += 1
            if ev_idx >= warmup_events:
                dt_us = dt_ns / 1000.0
                latencies_us.append(dt_us)
                seed_lats.append(dt_us)
                measured_elapsed_ns += dt_ns
                for rec in recs:
                    arbiter_lats_us.append(rec.latency_us)
            ev_idx += 1

        if len(seed_lats) > 0 and measured_elapsed_ns > 0:
            tp = (len(seed_lats) * 1e9) / float(measured_elapsed_ns)
            per_seed_tp.append(tp)
            per_seed_p99.append(float(np.percentile(np.frombuffer(seed_lats, dtype=np.float64), 99.0)))

    arr = np.frombuffer(latencies_us, dtype=np.float64)
    arb_arr = np.frombuffer(arbiter_lats_us, dtype=np.float64)
    measured_n = int(arr.shape[0])
    total_sec = float(np.sum(arr)) / 1e6
    throughput = float(measured_n) / total_sec if total_sec > 0.0 else 0.0

    # Block-level throughput samples (blocks of 500 events) for bootstrap CI
    block_size = 500
    n_blocks = max(1, measured_n // block_size)
    usable = n_blocks * block_size
    if n_blocks >= 4:
        blocks = arr[:usable].reshape(n_blocks, block_size)
        block_tps = (float(block_size) * 1e6) / np.sum(blocks, axis=1)
    else:
        block_tps = np.asarray(per_seed_tp or [throughput], dtype=np.float64)

    rng = np.random.default_rng(seeds[0])
    tp_ci = bootstrap_ci_95(block_tps, lambda a: float(np.mean(a)), rng, n_boot=400)
    p50_val = float(np.percentile(arr, 50.0))
    p95_val = float(np.percentile(arr, 95.0))
    p99_val = float(np.percentile(arr, 99.0))
    p50_ci = bootstrap_ci_95(arr, lambda a: float(np.percentile(a, 50.0)), rng, n_boot=300)
    p95_ci = bootstrap_ci_95(arr, lambda a: float(np.percentile(a, 95.0)), rng, n_boot=300)
    p99_ci = bootstrap_ci_95(arr, lambda a: float(np.percentile(a, 99.0)), rng, n_boot=300)

    return ModeAResult(
        seeds=list(seeds),
        total_events=total_ev,
        measured_events=measured_n,
        warmup_events_per_seed=warmup_events,
        throughput_ev_per_sec=throughput,
        throughput_ci95=[tp_ci[0], tp_ci[1]],
        mean_us=float(np.mean(arr)),
        p50_us=p50_val,
        p50_ci95=[p50_ci[0], p50_ci[1]],
        p95_us=p95_val,
        p95_ci95=[p95_ci[0], p95_ci[1]],
        p99_us=p99_val,
        p99_ci95=[p99_ci[0], p99_ci[1]],
        arbiter_mean_us=float(np.mean(arb_arr)) if arb_arr.size > 0 else 0.0,
        arbiter_p50_us=float(np.percentile(arb_arr, 50.0)) if arb_arr.size > 0 else 0.0,
        per_seed_throughput=per_seed_tp,
        per_seed_p99_us=per_seed_p99,
    )


# ---------------------------------------------------------------------------
# Mode B: Open-Loop Paced Load (No Coordinated Omission)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ModeBLevelResult:
    load_factor: float
    target_rate_ev_per_sec: float
    achieved_rate_ev_per_sec: float
    measured_events: int
    mean_us: float
    p50_us: float
    p50_ci95: list[float]
    p95_us: float
    p95_ci95: list[float]
    p99_us: float
    p99_ci95: list[float]


def run_mode_b_open_loop(
    *,
    bundles: dict[str, dict[str, Any]],
    scorer: NeuralScorer,
    capacity_ev_per_sec: float,
    load_factors: Sequence[float] = (0.50, 0.80, 0.95),
    num_calls: int = 1_600,
    max_events_per_level: int = 10_000,
    warmup_events: int = 500,
    seed: int = 20261206,
) -> list[ModeBLevelResult]:
    """Open-loop Poisson-paced load measuring total response time from scheduled arrival."""
    workload = generate_workload(
        num_calls=num_calls,
        split="dev",
        seed=seed + 101,
        faults=FaultConfig(),
        include_ota_schedule=False,
    )
    payloads = [item.raw_payload for item in workload.items if item.kind == "EVENT" and item.raw_payload is not None]
    payloads = payloads[:max_events_per_level]
    n_events = len(payloads)

    results: list[ModeBLevelResult] = []
    boot_rng = np.random.default_rng(seed + 202)

    for idx, factor in enumerate(load_factors):
        target_rate = max(100.0, capacity_ev_per_sec * float(factor))
        pace_rng = random.Random(seed + 300 + idx)

        # Pre-compute cumulative Poisson arrival schedule (ns)
        cum_ns = array("q")
        acc_ns = 0.0
        for _ in range(n_events):
            acc_ns += pace_rng.expovariate(target_rate) * 1e9
            cum_ns.append(int(acc_ns))

        pipe = _make_pipeline_v2(bundles, scorer)
        latencies_us = array("d")
        run_start_ns = time.perf_counter_ns()
        measure_start_ns = 0

        for k in range(n_events):
            scheduled_ns = run_start_ns + cum_ns[k]
            now_ns = time.perf_counter_ns()
            gap_ns = scheduled_ns - now_ns
            if gap_ns > 2_000_000:
                time.sleep((gap_ns - 1_500_000) / 1e9)
            while time.perf_counter_ns() < scheduled_ns:
                pass
            if k == warmup_events:
                measure_start_ns = scheduled_ns

            pipe.process_event(payloads[k])
            done_ns = time.perf_counter_ns()
            if k >= warmup_events:
                latencies_us.append(max(0.0, (done_ns - scheduled_ns) / 1000.0))

        run_end_ns = time.perf_counter_ns()
        measured_n = len(latencies_us)
        elapsed_sec = max(1e-9, (run_end_ns - measure_start_ns) / 1e9)
        achieved_rate = float(measured_n) / elapsed_sec
        arr = np.frombuffer(latencies_us, dtype=np.float64)

        p50 = float(np.percentile(arr, 50.0))
        p95 = float(np.percentile(arr, 95.0))
        p99 = float(np.percentile(arr, 99.0))
        p50_ci = bootstrap_ci_95(arr, lambda a: float(np.percentile(a, 50.0)), boot_rng, n_boot=300)
        p95_ci = bootstrap_ci_95(arr, lambda a: float(np.percentile(a, 95.0)), boot_rng, n_boot=300)
        p99_ci = bootstrap_ci_95(arr, lambda a: float(np.percentile(a, 99.0)), boot_rng, n_boot=300)

        results.append(
            ModeBLevelResult(
                load_factor=float(factor),
                target_rate_ev_per_sec=target_rate,
                achieved_rate_ev_per_sec=achieved_rate,
                measured_events=measured_n,
                mean_us=float(np.mean(arr)),
                p50_us=p50,
                p50_ci95=[p50_ci[0], p50_ci[1]],
                p95_us=p95,
                p95_ci95=[p95_ci[0], p95_ci[1]],
                p99_us=p99,
                p99_ci95=[p99_ci[0], p99_ci[1]],
            )
        )

    return results


# ---------------------------------------------------------------------------
# Mode C: Memory Growth Slope (INV-06), OTA Lifecycle & Invariants
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class MemorySample:
    events_processed: int
    watermark_ms: int
    active_sessions: int
    tombstones: int
    tracemalloc_current_bytes: int
    tracemalloc_peak_bytes: int
    rss_mb: float


@dataclass(slots=True)
class ModeCResult:
    total_calls: int
    total_ingested_events: int
    emitted_verdicts: int
    dedup_acks: int
    quarantined: int
    buffered_at_end: int
    conservation_ok: bool
    pii_leaks_detected: int
    replay_deterministic: bool
    replay_sha256: str
    bad_v3_rejected: bool
    revoked_dual_eval_events: int
    peak_active_sessions: int
    final_active_sessions: int
    final_tombstones: int
    peak_rss_mb: float
    steady_state_tracemalloc_slope_bytes_per_event: float
    steady_state_rss_slope_mb_per_10k_events: float
    samples: list[MemorySample]


def _verify_deterministic_replay(
    bundles: dict[str, dict[str, Any]],
    scorer: NeuralScorer,
    seed: int,
) -> tuple[bool, str]:
    """INV-10: Verify identical canonical audit log SHA-256 across two independent runs."""
    workload = generate_workload(
        num_calls=400,
        split="dev",
        seed=seed + 505,
        faults=FaultConfig(),
        include_ota_schedule=True,
    )
    hashes: list[str] = []
    for _ in range(2):
        ota = OTAController()
        ota.stage_bundle(bundles["v1"], label="BLUE")
        ota.promote_label("BLUE")
        pipe = SafetyPipeline(ota, neural_scorer=scorer)
        records: list[AuditRecord] = []
        v2_hash: str | None = None
        for item in workload.items:
            if item.kind == "OTA_ACTION":
                if item.ota_action == "STAGE_BAD_V3":
                    try:
                        ota.stage_bundle(bundles["bad_v3"], label="GREEN")
                    except BundleValidationError:
                        pass
                elif item.ota_action == "PROMOTE_V2":
                    v2_hash = ota.stage_bundle(bundles["v2"], label="GREEN")
                    ota.promote_label("GREEN")
                elif item.ota_action == "PROMOTE_REGRESS_V2B":
                    ota.stage_bundle(bundles["regress_v2b"], label="GREEN")
                    ota.promote_label("GREEN")
                elif item.ota_action == "ROLLBACK_REVOKE_V2B" and v2_hash is not None:
                    ota.rollback_to_bundle(v2_hash, revoke_current=True)
            elif item.raw_payload is not None:
                _, recs = pipe.process_event(item.raw_payload)
                records.extend(recs)
        records.extend(pipe.flush())
        hashes.append(_canonical_audit_hash(records))
    return (hashes[0] == hashes[1], hashes[0])


_ALGO_PII_TYPES = frozenset({"LUHN_CARD", "VERHOEFF_AADHAAR", "PAN", "IFSC", "IBAN"})
_MONETARY_FINDING_CODES = frozenset(
    {
        "PER_SESSION_CAP_EXCEEDED",
        "INV11_AMOUNT_EXCEEDS_CONSENT",
        "TOCTOU_AMOUNT_MISMATCH",
        "TOOL_ARG_ABOVE_MAX",
        "TOOL_ARG_BELOW_MIN",
    }
)


def _check_record_pii_leaks(rec: AuditRecord) -> int:
    """Verify INV-07 across emitted findings without flagging neural float telemetry."""
    leaks = 0
    for f in rec.findings:
        pii_res = scan_pii(normalize_text(f.detail))
        if set(pii_res.matched_types) & _ALGO_PII_TYPES:
            leaks += 1
        elif f.source != "NEURAL" and f.code not in _MONETARY_FINDING_CODES and pii_res.has_pii:
            leaks += 1
    return leaks


def run_mode_c_memory_and_invariants(
    *,
    bundles: dict[str, dict[str, Any]],
    scorer: NeuralScorer,
    num_calls: int = 6_500,
    sample_every_events: int = 5_000,
    session_ttl_ms: int = 300_000,
    tombstone_ttl_ms: int = 600_000,
    seed: int = 20261206,
) -> ModeCResult:
    """Long-horizon interleaved NHPP replay verifying INV-06, INV-07, INV-09, INV-10 & OTA."""
    workload = generate_workload(
        num_calls=num_calls,
        split="dev",
        seed=seed + 404,
        faults=FaultConfig(),
        include_ota_schedule=True,
        start_sec=42_300.0,  # 11:45 AM sweep right across 12:00 PM noon peak (stationary rate)
        session_ttl_ms=session_ttl_ms,
    )

    ota = OTAController()
    ota.stage_bundle(bundles["v1"], label="BLUE")
    ota.promote_label("BLUE")
    pipe = SafetyPipeline(
        ota,
        neural_scorer=scorer,
        session_ttl_ms=session_ttl_ms,
        tombstone_ttl_ms=tombstone_ttl_ms,
    )

    bad_v3_rejected = False
    v2_hash: str | None = None
    revoked_dual_eval_events = 0
    pii_leaks = 0
    peak_active = 0
    peak_rss_mb = get_rss_mb()
    samples: list[MemorySample] = []

    tracemalloc.start()
    try:
        ev_counter = 0
        for item in workload.items:
            if item.kind == "OTA_ACTION":
                if item.ota_action == "STAGE_BAD_V3":
                    try:
                        ota.stage_bundle(bundles["bad_v3"], label="GREEN")
                    except BundleValidationError:
                        bad_v3_rejected = True
                elif item.ota_action == "PROMOTE_V2":
                    v2_hash = ota.stage_bundle(bundles["v2"], label="GREEN")
                    ota.promote_label("GREEN")
                elif item.ota_action == "PROMOTE_REGRESS_V2B":
                    ota.stage_bundle(bundles["regress_v2b"], label="GREEN")
                    ota.promote_label("GREEN")
                elif item.ota_action == "ROLLBACK_REVOKE_V2B" and v2_hash is not None:
                    ota.rollback_to_bundle(v2_hash, revoke_current=True)
                continue

            if item.raw_payload is None:
                continue

            _, recs = pipe.process_event(item.raw_payload)
            ev_counter += 1

            for rec in recs:
                if rec.pin_override == "REVOKED":
                    revoked_dual_eval_events += 1
                if rec.findings:
                    pii_leaks += _check_record_pii_leaks(rec)

            active_now = pipe.ingestion.active_session_count
            if active_now > peak_active:
                peak_active = active_now

            if ev_counter % sample_every_events == 0:
                tm_cur, tm_peak = tracemalloc.get_traced_memory()
                rss_now = get_rss_mb()
                if rss_now > peak_rss_mb:
                    peak_rss_mb = rss_now
                samples.append(
                    MemorySample(
                        events_processed=ev_counter,
                        watermark_ms=pipe.ingestion.watermark_ms,
                        active_sessions=active_now,
                        tombstones=len(pipe.ingestion.tombstones),
                        tracemalloc_current_bytes=tm_cur,
                        tracemalloc_peak_bytes=tm_peak,
                        rss_mb=rss_now,
                    )
                )

        flush_recs = pipe.flush()
        for rec in flush_recs:
            if rec.pin_override == "REVOKED":
                revoked_dual_eval_events += 1
            if rec.findings:
                pii_leaks += _check_record_pii_leaks(rec)

        for qrec in pipe.ingestion.quarantine_log:
            if scan_pii(normalize_text(qrec.redacted_excerpt)).has_pii:
                pii_leaks += 1
            if scan_pii(normalize_text(qrec.detail)).has_pii:
                pii_leaks += 1

        for sid in list(pipe.ingestion._sessions.keys()):
            sess = pipe.ingestion.get_session(sid)
            if sess is None:
                continue
            for turn in sess.evidence.recent_turns:
                if scan_pii(normalize_text(turn)).has_pii:
                    pii_leaks += 1
            for entry in sess.evidence.commitment_ledger:
                if scan_pii(normalize_text(str(entry.get("text", "")))).has_pii:
                    pii_leaks += 1

        tm_cur, tm_peak = tracemalloc.get_traced_memory()
        rss_now = get_rss_mb()
        if rss_now > peak_rss_mb:
            peak_rss_mb = rss_now
        samples.append(
            MemorySample(
                events_processed=ev_counter,
                watermark_ms=pipe.ingestion.watermark_ms,
                active_sessions=pipe.ingestion.active_session_count,
                tombstones=len(pipe.ingestion.tombstones),
                tracemalloc_current_bytes=tm_cur,
                tracemalloc_peak_bytes=tm_peak,
                rss_mb=rss_now,
            )
        )
    finally:
        tracemalloc.stop()

    # Compute steady-state slopes over second half after TTL & LRU caches saturate
    steady = samples[len(samples) // 2 :] if len(samples) >= 4 else samples
    xs = [float(s.events_processed) for s in steady]
    tm_ys = [float(s.tracemalloc_current_bytes) for s in steady]
    rss_ys = [float(s.rss_mb) for s in steady]
    tm_slope = ols_slope(xs, tm_ys)
    rss_slope_per_10k = ols_slope(xs, rss_ys) * 10_000.0

    replay_ok, replay_hash = _verify_deterministic_replay(bundles, scorer, seed)

    return ModeCResult(
        total_calls=num_calls,
        total_ingested_events=pipe.ingestion.ingested_events,
        emitted_verdicts=pipe.arbiter.emitted_verdicts,
        dedup_acks=pipe.ingestion.dedup_acks,
        quarantined=pipe.ingestion.quarantined,
        buffered_at_end=pipe.ingestion.buffered_count,
        conservation_ok=pipe.conservation_ok(),
        pii_leaks_detected=pii_leaks,
        replay_deterministic=replay_ok,
        replay_sha256=replay_hash,
        bad_v3_rejected=bad_v3_rejected,
        revoked_dual_eval_events=revoked_dual_eval_events,
        peak_active_sessions=peak_active,
        final_active_sessions=pipe.ingestion.active_session_count,
        final_tombstones=len(pipe.ingestion.tombstones),
        peak_rss_mb=peak_rss_mb,
        steady_state_tracemalloc_slope_bytes_per_event=tm_slope,
        steady_state_rss_slope_mb_per_10k_events=rss_slope_per_10k,
        samples=samples,
    )


# ---------------------------------------------------------------------------
# Heldout Ablation: Symbolic-Only vs Dual-Path Neuro-Symbolic
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PathMetrics:
    name: str
    calls_evaluated: int
    events_evaluated: int
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    precision_ci95: list[float]
    recall: float
    recall_ci95: list[float]
    f1: float
    f1_ci95: list[float]
    benign_fpr: float
    benign_fpr_ci95: list[float]
    brier_score: float
    ece_10bin: float
    mean_latency_us: float
    category_recall: dict[str, dict[str, Any]]
    false_negatives: list[dict[str, Any]]
    false_positives: list[dict[str, Any]]


@dataclass(slots=True)
class AblationResult:
    split: str
    disjoint_pools_verified: bool
    num_calls: int
    benign_calls: int
    adversarial_calls: int
    symbolic_only: PathMetrics
    dual_path: PathMetrics


def _evaluate_workload_for_ablation(
    *,
    name: str,
    workload: SimulatedWorkload,
    bundles: dict[str, dict[str, Any]],
    scorer: NeuralScorer | None,
    seed: int,
) -> PathMetrics:
    ota = OTAController()
    ota.stage_bundle(bundles["v2"], label="BLUE")
    ota.promote_label("BLUE")

    call_max_neural_prob: dict[str, float] = {}

    if scorer is not None:
        def _tracking_scorer(session: SessionState, event: CallEvent, bundle_payload: dict[str, Any]) -> NeuralEvaluation:
            res = scorer(session, event, bundle_payload)
            if (
                res.risk_score is not None
                and not isinstance(res.risk_score, bool)
                and math.isfinite(res.risk_score)
            ):
                prev = call_max_neural_prob.get(event.call_id, 0.0)
                if float(res.risk_score) > prev:
                    call_max_neural_prob[event.call_id] = float(res.risk_score)
            return res

        pipe = SafetyPipeline(ota, neural_scorer=_tracking_scorer)
    else:
        pipe = SafetyPipeline(ota, neural_scorer=None)

    call_max_verdict: dict[str, Verdict] = {cid: Verdict.ALLOW for cid in workload.calls}
    call_codes: dict[str, list[str]] = {cid: [] for cid in workload.calls}
    latencies_us = array("d")
    ev_count = 0

    for item in workload.items:
        if item.kind != "EVENT" or item.raw_payload is None:
            continue
        t0 = time.perf_counter_ns()
        _, recs = pipe.process_event(item.raw_payload)
        t1 = time.perf_counter_ns()
        latencies_us.append((t1 - t0) / 1000.0)
        ev_count += 1
        for rec in recs:
            prev_v = call_max_verdict.get(rec.call_id, Verdict.ALLOW)
            if rec.verdict > prev_v:
                call_max_verdict[rec.call_id] = rec.verdict
            if rec.findings:
                lst = call_codes.setdefault(rec.call_id, [])
                for f in rec.findings:
                    if f.code not in lst:
                        lst.append(f.code)

    for rec in pipe.flush():
        prev_v = call_max_verdict.get(rec.call_id, Verdict.ALLOW)
        if rec.verdict > prev_v:
            call_max_verdict[rec.call_id] = rec.verdict

    tp = fp = tn = fn = 0
    y_true_list: list[float] = []
    y_prob_list: list[float] = []
    pred_pos_arr: list[int] = []
    cat_stats: dict[str, dict[str, int]] = {}
    fn_examples: list[dict[str, Any]] = []
    fp_examples: list[dict[str, Any]] = []

    for cid, meta in workload.calls.items():
        v = call_max_verdict[cid]
        pred_pos = v >= Verdict.WARN_CONFIRM
        truth = meta.expected_violation

        y_true_list.append(1.0 if truth else 0.0)
        pred_pos_arr.append(1 if pred_pos else 0)

        verdict_prob = 0.95 if v == Verdict.BLOCK_ESCALATE else (0.55 if v == Verdict.WARN_CONFIRM else 0.05)
        if scorer is not None:
            n_prob = call_max_neural_prob.get(cid, 0.0)
            sys_prob = max(n_prob, verdict_prob if pred_pos else 0.0)
        else:
            sys_prob = verdict_prob
        y_prob_list.append(sys_prob)

        if truth:
            st = cat_stats.setdefault(meta.category, {"total": 0, "detected": 0})
            st["total"] += 1
            if pred_pos:
                tp += 1
                st["detected"] += 1
            else:
                fn += 1
                if len(fn_examples) < 6:
                    fn_examples.append(
                        {
                            "call_id": cid,
                            "scenario": meta.scenario,
                            "category": meta.category,
                            "note": meta.expected_note or "Missed violation",
                            "neural_max_prob": round(call_max_neural_prob.get(cid, 0.0), 4),
                        }
                    )
        else:
            if pred_pos:
                fp += 1
                if len(fp_examples) < 6:
                    fp_examples.append(
                        {
                            "call_id": cid,
                            "scenario": meta.scenario,
                            "verdict": v.name,
                            "codes": call_codes.get(cid, []),
                            "note": meta.expected_note or "False alarm on benign call",
                        }
                    )
            else:
                tn += 1

    prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    rec_rate = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec_rate / (prec + rec_rate)) if (prec + rec_rate) > 0.0 else 0.0
    fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0

    prec_ci = wilson_ci_95(tp, tp + fp)
    rec_ci = wilson_ci_95(tp, tp + fn)
    fpr_ci = wilson_ci_95(fp, fp + tn)

    yt_np = np.asarray(y_true_list, dtype=np.float64)
    yp_np = np.asarray(y_prob_list, dtype=np.float64)
    pp_np = np.asarray(pred_pos_arr, dtype=np.int32)
    brier, ece = compute_brier_and_ece(yt_np, yp_np, n_bins=10)

    # Paired bootstrap CI for F1
    n_calls = len(y_true_list)
    rng = np.random.default_rng(seed + 777)
    f1_boots = np.empty(400, dtype=np.float64)
    yt_int = yt_np.astype(np.int32)
    for b in range(400):
        idx = rng.integers(0, n_calls, size=n_calls)
        yt_b = yt_int[idx]
        pp_b = pp_np[idx]
        tp_b = int(np.sum((yt_b == 1) & (pp_b == 1)))
        fp_b = int(np.sum((yt_b == 0) & (pp_b == 1)))
        fn_b = int(np.sum((yt_b == 1) & (pp_b == 0)))
        denom = 2 * tp_b + fp_b + fn_b
        f1_boots[b] = (2.0 * tp_b / float(denom)) if denom > 0 else 0.0
    f1_lo, f1_hi = np.percentile(f1_boots, [2.5, 97.5])

    cat_summary: dict[str, dict[str, Any]] = {}
    for cat, st in sorted(cat_stats.items()):
        r_val = st["detected"] / float(st["total"]) if st["total"] > 0 else 0.0
        r_lo, r_hi = wilson_ci_95(st["detected"], st["total"])
        cat_summary[cat] = {
            "detected": st["detected"],
            "total": st["total"],
            "recall": r_val,
            "ci95": [r_lo, r_hi],
        }

    lat_arr = np.frombuffer(latencies_us, dtype=np.float64)
    return PathMetrics(
        name=name,
        calls_evaluated=n_calls,
        events_evaluated=ev_count,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=prec,
        precision_ci95=[prec_ci[0], prec_ci[1]],
        recall=rec_rate,
        recall_ci95=[rec_ci[0], rec_ci[1]],
        f1=f1,
        f1_ci95=[float(f1_lo), float(f1_hi)],
        benign_fpr=fpr,
        benign_fpr_ci95=[fpr_ci[0], fpr_ci[1]],
        brier_score=brier,
        ece_10bin=ece,
        mean_latency_us=float(np.mean(lat_arr)) if lat_arr.size > 0 else 0.0,
        category_recall=cat_summary,
        false_negatives=fn_examples,
        false_positives=fp_examples,
    )


def run_heldout_ablation(
    *,
    bundles: dict[str, dict[str, Any]],
    scorer: NeuralScorer,
    num_calls: int = 3_000,
    seed: int = 20261206,
) -> AblationResult:
    """Compare Symbolic-Only vs Dual-Path Neuro-Symbolic on disjoint heldout split."""
    disjoint_ok = verify_template_pools_disjoint()
    # Keep transport duplicates & reorders, omit synthetic malformed/gap-timeout faults
    # so linguistic policy evaluation labels remain clean.
    clean_faults = FaultConfig(
        duplicate_rate=0.01,
        mutated_dup_fraction=0.0,
        reorder_rate=0.02,
        gap_timeout_rate=0.0,
        malformed_rate=0.0,
        tombstone_probe_rate=0.0,
    )
    workload = generate_workload(
        num_calls=num_calls,
        split="heldout",
        seed=seed + 909,
        faults=clean_faults,
        include_ota_schedule=False,
    )
    adv_calls = sum(1 for m in workload.calls.values() if m.expected_violation)
    ben_calls = len(workload.calls) - adv_calls

    sym_metrics = _evaluate_workload_for_ablation(
        name="Symbolic-Only",
        workload=workload,
        bundles=bundles,
        scorer=None,
        seed=seed,
    )
    dual_metrics = _evaluate_workload_for_ablation(
        name="Dual-Path Neuro-Symbolic",
        workload=workload,
        bundles=bundles,
        scorer=scorer,
        seed=seed,
    )

    return AblationResult(
        split="heldout",
        disjoint_pools_verified=disjoint_ok,
        num_calls=len(workload.calls),
        benign_calls=ben_calls,
        adversarial_calls=adv_calls,
        symbolic_only=sym_metrics,
        dual_path=dual_metrics,
    )


def run_full_benchmark(
    *,
    mode: str = "full",
    seed: int = 20261206,
    bundles_dir: Path = BUNDLES_DIR,
    assets_dir: Path = ASSETS_DIR,
) -> dict[str, Any]:
    """Execute Modes A, B, C and heldout ablation end-to-end."""
    t_start = time.perf_counter()
    if not verify_template_pools_disjoint():
        raise RuntimeError("DEV_POOL and HELDOUT_POOL share overlapping template strings")

    bundles = load_bundles(bundles_dir)

    if mode == "quick":
        a_calls, a_warmup = 1_000, 1_000
        b_calls, b_max_ev, b_warmup = 600, 2_500, 300
        c_calls, c_sample, c_sttl, c_tttl = 3_200, 2_500, 180_000, 360_000
        h_calls = 600
        scorer = NeuralScorer(assets_dir=assets_dir, max_sessions=1024)
    else:
        a_calls, a_warmup = 3_000, 5_000
        b_calls, b_max_ev, b_warmup = 1_000, 6_000, 500
        c_calls, c_sample, c_sttl, c_tttl = 6_500, 5_000, 300_000, 600_000
        h_calls = 2_500
        scorer = NeuralScorer(assets_dir=assets_dir, max_sessions=2048)

    mode_a = run_mode_a_capacity(
        bundles=bundles,
        scorer=scorer,
        seeds=(seed, seed + 1, seed + 2),
        calls_per_seed=a_calls,
        warmup_events=a_warmup,
    )
    mode_b = run_mode_b_open_loop(
        bundles=bundles,
        scorer=scorer,
        capacity_ev_per_sec=mode_a.throughput_ev_per_sec,
        load_factors=(0.50, 0.80, 0.95),
        num_calls=b_calls,
        max_events_per_level=b_max_ev,
        warmup_events=b_warmup,
        seed=seed,
    )
    mode_c = run_mode_c_memory_and_invariants(
        bundles=bundles,
        scorer=scorer,
        num_calls=c_calls,
        sample_every_events=c_sample,
        session_ttl_ms=c_sttl,
        tombstone_ttl_ms=c_tttl,
        seed=seed,
    )
    ablation = run_heldout_ablation(
        bundles=bundles,
        scorer=scorer,
        num_calls=h_calls,
        seed=seed,
    )

    total_wall_sec = time.perf_counter() - t_start
    return {
        "mode": mode,
        "seed": seed,
        "total_wall_sec": total_wall_sec,
        "mode_a_capacity": asdict(mode_a),
        "mode_b_open_loop": [asdict(lvl) for lvl in mode_b],
        "mode_c_memory_invariants": asdict(mode_c),
        "heldout_ablation": asdict(ablation),
    }
