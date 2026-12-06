# Agent Hard Rules — Yubi Problem 4
- Hard cutoff: Sunday, Dec 6, 2026, 5:00 PM IST. Strict commit SHA freeze.
- Read `PROJECT_PLAN.md` before editing. Touch ONLY files explicitly requested in the prompt.
- Zero cloud/network calls at runtime or build. No asyncio, multiprocessing (unless benchmarked), ONNX, transformers, scipy, sklearn, or UI.
- Guarded `WRITE_PRIVILEGED` neural timeout/error/NaN/low-coverage => `BLOCK_ESCALATE`.
- Never allow neural pass to override symbolic hard block; never fail-open on NaN/error.
- Use event-time watermark for TTL/reorder/tombstones; wall clock (`perf_counter_ns`) only for latency.
- Keep `AuthState` (gated) separate from `EvidenceState` (always updated).
- Watch Python traps: `bool` is a subclass of `int`, `NaN > x` is `False`, `hash()` is randomized per process, mutable defaults are forbidden.