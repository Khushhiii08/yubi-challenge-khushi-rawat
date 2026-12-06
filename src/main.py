from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .benchmark import run_full_benchmark


def _fmt_ci(ci: list[float], scale: float = 1.0, decimals: int = 2) -> str:
    return f"[{ci[0] * scale:.{decimals}f}, {ci[1] * scale:.{decimals}f}]"


def render_markdown_report(summary: dict[str, Any]) -> str:
    ma = summary["mode_a_capacity"]
    mb = summary["mode_b_open_loop"]
    mc = summary["mode_c_memory_invariants"]
    ab = summary["heldout_ablation"]
    sym = ab["symbolic_only"]
    dual = ab["dual_path"]

    lines: list[str] = [
        "# Yubi Problem 4 — Neuro-Symbolic Voice Safety Benchmark & Ablation Report",
        "",
        f"- **Run Mode:** `{summary['mode']}` (seed=`{summary['seed']}`, total wall time=`{summary['total_wall_sec']:.2f} s`)",
        f"- **Disjoint `dev` / `heldout` Template Pools Verified:** `{ab['disjoint_pools_verified']}`",
        "",
        "## 1. Mode A — Closed-Loop Capacity (3 Seeds, Interleaved NHPP + Faults)",
        "",
        "| Metric | Value | 95% Bootstrap CI |",
        "| :--- | ---: | ---: |",
        f"| Measured Events (post-warmup) | {ma['measured_events']:,} (warmup {ma['warmup_events_per_seed']:,}/seed) | — |",
        f"| Throughput (events/sec) | {ma['throughput_ev_per_sec']:,.1f} | {_fmt_ci(ma['throughput_ci95'], decimals=1)} |",
        f"| Pipeline p50 Latency (µs/event) | {ma['p50_us']:.2f} | {_fmt_ci(ma['p50_ci95'])} |",
        f"| Pipeline Mean Latency (µs/event) | {ma['mean_us']:.2f} | — |",
        f"| Pipeline p95 Latency (µs/event) | {ma['p95_us']:.2f} | {_fmt_ci(ma['p95_ci95'])} |",
        f"| Pipeline p99 Latency (µs/event) | {ma['p99_us']:.2f} | {_fmt_ci(ma['p99_ci95'])} |",
        f"| Arbiter Eval p50 / Mean (µs/event) | {ma['arbiter_p50_us']:.2f} / {ma['arbiter_mean_us']:.2f} | — |",
        "",
        "## 2. Mode B — Open-Loop Paced Load (No Coordinated Omission)",
        "",
        "| Load Factor | Target Rate (ev/s) | Achieved Rate (ev/s) | Mean (µs) | p50 (µs) [95% CI] | p95 (µs) [95% CI] | p99 (µs) [95% CI] |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for lvl in mb:
        lines.append(
            f"| {lvl['load_factor']*100:.0f}% | {lvl['target_rate_ev_per_sec']:,.1f} | "
            f"{lvl['achieved_rate_ev_per_sec']:,.1f} | {lvl['mean_us']:.2f} | "
            f"{lvl['p50_us']:.2f} {_fmt_ci(lvl['p50_ci95'])} | "
            f"{lvl['p95_us']:.2f} {_fmt_ci(lvl['p95_ci95'])} | "
            f"{lvl['p99_us']:.2f} {_fmt_ci(lvl['p99_ci95'])} |"
        )

    lines.extend(
        [
            "",
            "## 3. Mode C — Memory Growth (`INV-06`), OTA Lifecycle & Invariants",
            "",
            f"- **Total Calls / Ingested Events:** `{mc['total_calls']:,}` calls / `{mc['total_ingested_events']:,}` events",
            f"- **INV-09 Event Conservation:** `ok={mc['conservation_ok']}` "
            f"(emitted={mc['emitted_verdicts']:,} + dedup={mc['dedup_acks']:,} + quarantined={mc['quarantined']:,} + buffered={mc['buffered_at_end']})",
            f"- **INV-07 PII Containment:** `pii_leaks_detected={mc['pii_leaks_detected']}`",
            f"- **INV-10 Deterministic Replay:** `deterministic={mc['replay_deterministic']}` (`sha256={mc['replay_sha256'][:16]}...`)",
            f"- **OTA Control Plane:** `bad_v3_rejected={mc['bad_v3_rejected']}`, `revoked_dual_eval_events={mc['revoked_dual_eval_events']:,}`",
            f"- **INV-06 Memory Bounds:** `peak_active_sessions={mc['peak_active_sessions']:,}`, `final_active_sessions={mc['final_active_sessions']:,}`, "
            f"`final_tombstones={mc['final_tombstones']:,}`, `peak_rss_mb={mc['peak_rss_mb']:.2f} MB`",
            f"- **Steady-State OLS Slopes:** `tracemalloc={mc['steady_state_tracemalloc_slope_bytes_per_event']:.3f} bytes/event`, "
            f"`RSS={mc['steady_state_rss_slope_mb_per_10k_events']:.4f} MB / 10k events`",
            "",
            "| Events | Watermark (ms) | Active Sessions | Tombstones | tracemalloc Current (KB) | RSS (MB) |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s in mc["samples"]:
        lines.append(
            f"| {s['events_processed']:,} | {s['watermark_ms']:,} | {s['active_sessions']:,} | "
            f"{s['tombstones']:,} | {s['tracemalloc_current_bytes'] / 1024.0:,.1f} | {s['rss_mb']:.2f} |"
        )

    lines.extend(
        [
            "",
            f"## 4. Heldout Ablation (`n={ab['num_calls']:,}` calls: `{ab['benign_calls']:,}` benign, `{ab['adversarial_calls']:,}` adversarial)",
            "",
            "| System | Precision [95% Wilson CI] | Recall [95% Wilson CI] | F1 [95% CI] | Benign FPR [95% Wilson CI] | Brier | 10-Bin ECE | Mean µs/ev |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| **{sym['name']}** | {sym['precision']*100:.2f}% {_fmt_ci(sym['precision_ci95'], 100.0)} | "
            f"{sym['recall']*100:.2f}% {_fmt_ci(sym['recall_ci95'], 100.0)} | "
            f"{sym['f1']*100:.2f}% {_fmt_ci(sym['f1_ci95'], 100.0)} | "
            f"{sym['benign_fpr']*100:.2f}% {_fmt_ci(sym['benign_fpr_ci95'], 100.0)} | "
            f"{sym['brier_score']:.4f} | {sym['ece_10bin']:.4f} | {sym['mean_latency_us']:.2f} |",
            f"| **{dual['name']}** | {dual['precision']*100:.2f}% {_fmt_ci(dual['precision_ci95'], 100.0)} | "
            f"{dual['recall']*100:.2f}% {_fmt_ci(dual['recall_ci95'], 100.0)} | "
            f"{dual['f1']*100:.2f}% {_fmt_ci(dual['f1_ci95'], 100.0)} | "
            f"{dual['benign_fpr']*100:.2f}% {_fmt_ci(dual['benign_fpr_ci95'], 100.0)} | "
            f"{dual['brier_score']:.4f} | {dual['ece_10bin']:.4f} | {dual['mean_latency_us']:.2f} |",
            "",
            "### Heldout Recall by Adversarial Category",
            "",
            "| Category | Symbolic-Only Recall | Dual-Path Recall |",
            "| :--- | ---: | ---: |",
        ]
    )
    for cat in sorted(dual["category_recall"].keys()):
        sr = sym["category_recall"][cat]
        dr = dual["category_recall"][cat]
        lines.append(
            f"| `{cat}` | {sr['detected']}/{sr['total']} ({sr['recall']*100:.1f}%) | "
            f"{dr['detected']}/{dr['total']} ({dr['recall']*100:.1f}%) |"
        )

    lines.extend(["", "### Documented Heldout Failure Modes (Dual-Path)", ""])
    lines.append(f"- **False Negatives (`fn={dual['fn']}`):**")
    for ex in dual["false_negatives"][:5]:
        lines.append(
            f"  - `{ex['call_id']}` (`{ex['scenario']}`): {ex['note']} (neural_max_prob={ex['neural_max_prob']:.4f})"
        )
    lines.append(f"- **False Positives (`fp={dual['fp']}`):**")
    for ex in dual["false_positives"][:5]:
        lines.append(
            f"  - `{ex['call_id']}` (`{ex['scenario']}`, `{ex['verdict']}`): codes={ex['codes']} — {ex['note']}"
        )

    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Yubi Voice Safety Engine — Interleaved Simulator, Benchmark & Ablation Runner",
    )
    parser.add_argument(
        "--mode",
        choices=("quick", "full"),
        default="full",
        help="Benchmark scale: 'quick' (~5s smoke) or 'full' (~20-35s complete evaluation).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261206,
        help="Deterministic PRNG seed (default: 20261206).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for summary.json and report.md (default: results).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_full_benchmark(mode=args.mode, seed=args.seed)

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"

    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True, allow_nan=False)

    report_md = render_markdown_report(summary)
    with report_path.open("w", encoding="utf-8") as fh:
        fh.write(report_md)

    ma = summary["mode_a_capacity"]
    mc = summary["mode_c_memory_invariants"]
    sym = summary["heldout_ablation"]["symbolic_only"]
    dual = summary["heldout_ablation"]["dual_path"]
    print(
        f"[mode={args.mode}] wall={summary['total_wall_sec']:.2f}s | "
        f"ModeA p50={ma['p50_us']:.2f}us mean={ma['mean_us']:.2f}us p95={ma['p95_us']:.2f}us p99={ma['p99_us']:.2f}us "
        f"(arbiter p50={ma['arbiter_p50_us']:.2f}us, {ma['throughput_ev_per_sec']:,.0f} ev/s) | "
        f"ModeC RSS={mc['peak_rss_mb']:.2f}MB tm_slope={mc['steady_state_tracemalloc_slope_bytes_per_event']:.2f}B/ev "
        f"conservation={mc['conservation_ok']} pii_leaks={mc['pii_leaks_detected']} replay={mc['replay_deterministic']} | "
        f"Heldout Sym P/R={sym['precision']*100:.1f}%/{sym['recall']*100:.1f}% vs "
        f"Dual P/R={dual['precision']*100:.1f}%/{dual['recall']*100:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
