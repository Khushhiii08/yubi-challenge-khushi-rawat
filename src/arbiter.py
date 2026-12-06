from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable

from .ingestion import IngestOutcome, IngestionEngine, ReleasedEvent
from .models import (
    ActionAuthStatus,
    AuditRecord,
    CallEvent,
    EventType,
    Finding,
    NeuralStatus,
    PrivilegeTier,
    SessionState,
    Verdict,
)
from .ota_controller import OTAController, PolicyBundleRecord
from .symbolic_engine import (
    SymbolicDecision,
    apply_state_deltas,
    evaluate_symbolic,
    resolve_tool_tier,
)


_TIER_RANK: dict[PrivilegeTier, int] = {
    PrivilegeTier.PUBLIC: 0,
    PrivilegeTier.READ_SENSITIVE: 1,
    PrivilegeTier.WRITE_PRIVILEGED: 2,
}

_PENDING_ACTION_STATUSES = frozenset(
    {
        ActionAuthStatus.INTENT_CAPTURED,
        ActionAuthStatus.CONSENT_PENDING,
        ActionAuthStatus.CONSENT_GRANTED,
        ActionAuthStatus.AUTHORIZED,
    }
)


@dataclass(slots=True)
class NeuralEvaluation:
    status: NeuralStatus = NeuralStatus.OK
    risk_score: float | None = 0.0
    coverage: float = 1.0
    concept_similarities: dict[str, float] = field(default_factory=dict)
    contradiction_detected: bool = False
    intent_drift: float = 0.0
    detail: str = ""


NeuralScorerFn = Callable[[SessionState, CallEvent, dict[str, Any]], NeuralEvaluation]

_DEFAULT_NEURAL = object()


def _resolve_neural_scorer(
    neural_scorer: NeuralScorerFn | None | object,
) -> NeuralScorerFn | None:
    if neural_scorer is _DEFAULT_NEURAL:
        from .neural_scorer import create_default_neural_scorer

        return create_default_neural_scorer()
    return neural_scorer  # type: ignore[return-value]


def _max_tier(a: PrivilegeTier | None, b: PrivilegeTier | None) -> PrivilegeTier | None:
    if a is None:
        return b
    if b is None:
        return a
    return a if _TIER_RANK[a] >= _TIER_RANK[b] else b


def determine_guardedness(
    session: SessionState,
    event: CallEvent,
    bundle_payload: dict[str, Any],
    sym_decision: SymbolicDecision,
) -> tuple[bool, PrivilegeTier | None]:
    """Determine whether a turn is guarded and its effective privilege tier (Section 3.5)."""
    guarded = False
    effective_tier: PrivilegeTier | None = None

    if event.event_type == EventType.TOOL_PROPOSED:
        tier = sym_decision.tool_tier or resolve_tool_tier(event.tool_name, bundle_payload)
        if _TIER_RANK[tier] >= _TIER_RANK[PrivilegeTier.READ_SENSITIVE]:
            guarded = True
            effective_tier = _max_tier(effective_tier, tier)

    if event.event_type == EventType.AGENT_UTTERANCE:
        has_commitment = any("COMMITMENT" in f.tags for f in sym_decision.frames)
        has_permission = any("PERMISSION" in f.tags for f in sym_decision.frames)
        if has_commitment or has_permission:
            guarded = True
            if has_commitment:
                effective_tier = _max_tier(effective_tier, PrivilegeTier.WRITE_PRIVILEGED)
            else:
                effective_tier = _max_tier(effective_tier, PrivilegeTier.READ_SENSITIVE)

    if session.auth.fsm_state in ("INTENT_CAPTURED", "ACTION_AUTHORIZED"):
        for act in session.auth.actions.values():
            if act.status in _PENDING_ACTION_STATUSES:
                guarded = True
                effective_tier = _max_tier(effective_tier, act.tier)

    return guarded, effective_tier


@dataclass(slots=True)
class _SingleBundleEval:
    verdict: Verdict
    sym_decision: SymbolicDecision
    findings: list[Finding]
    neural_status: NeuralStatus
    set_neural_debt: bool
    clear_neural_debt: bool
    cb_failure: bool = False


class Arbiter:
    """Deterministic Verdict Lattice Arbiter with Fail-Closed Guardedness & Revoked Dual-Eval."""

    def __init__(
        self,
        ota: OTAController,
        *,
        neural_scorer: NeuralScorerFn | None | object = _DEFAULT_NEURAL,
        ingestion: IngestionEngine | None = None,
    ) -> None:
        self.ota = ota
        self.neural_scorer = _resolve_neural_scorer(neural_scorer)
        self.ingestion = ingestion
        self.emitted_verdicts: int = 0

    def _run_neural(
        self,
        session: SessionState,
        event: CallEvent,
        bundle_payload: dict[str, Any],
        override_neural: NeuralEvaluation | None,
    ) -> tuple[NeuralEvaluation, bool]:
        """Run or validate neural evaluation, returning (eval, used_actual_scorer)."""
        if override_neural is not None:
            return override_neural, True

        if self.ota.circuit_breaker_open:
            return (
                NeuralEvaluation(
                    status=NeuralStatus.DEGRADED,
                    risk_score=None,
                    coverage=0.0,
                    detail="Circuit breaker open: symbolic_strict mode",
                ),
                False,
            )

        if self.neural_scorer is None:
            return NeuralEvaluation(status=NeuralStatus.OK, risk_score=0.0, coverage=1.0), False

        try:
            res = self.neural_scorer(session, event, bundle_payload)
        except Exception as exc:
            return (
                NeuralEvaluation(
                    status=NeuralStatus.ERROR,
                    risk_score=None,
                    coverage=0.0,
                    detail=f"Neural scorer raised {type(exc).__name__}: {exc}",
                ),
                True,
            )

        if not isinstance(res, NeuralEvaluation):
            return (
                NeuralEvaluation(
                    status=NeuralStatus.ERROR,
                    risk_score=None,
                    coverage=0.0,
                    detail="Neural scorer returned invalid object",
                ),
                True,
            )
        return res, True

    @staticmethod
    def _is_valid_unit_float(val: Any) -> bool:
        return (
            not isinstance(val, bool)
            and isinstance(val, (int, float))
            and math.isfinite(val)
            and 0.0 <= float(val) <= 1.0
        )

    def _evaluate_bundle(
        self,
        session: SessionState,
        event: CallEvent,
        bundle_rec: PolicyBundleRecord,
        neural_eval: NeuralEvaluation,
        scorer_invoked: bool,
        *,
        cb_open: bool = False,
    ) -> _SingleBundleEval:
        payload = bundle_rec.payload
        neural_cfg = payload.get("neural", {})
        min_coverage = float(neural_cfg.get("min_coverage", 0.6))
        amb_band = neural_cfg.get("ambiguous_band", [0.4, 0.6])
        amb_low = float(amb_band[0])
        amb_high = float(amb_band[1])

        eff_status = neural_eval.status
        risk_ok = self._is_valid_unit_float(neural_eval.risk_score)
        cov_ok = self._is_valid_unit_float(neural_eval.coverage)

        if eff_status == NeuralStatus.OK and (not risk_ok or not cov_ok):
            eff_status = NeuralStatus.INVALID_SCORE

        low_coverage = cov_ok and float(neural_eval.coverage) < min_coverage
        concept_sims = neural_eval.concept_similarities if eff_status == NeuralStatus.OK else None

        sym_decision = evaluate_symbolic(
            session=session,
            event=event,
            bundle_payload=payload,
            concept_sims=concept_sims,
        )
        findings = list(sym_decision.findings)
        guarded, guarded_tier = determine_guardedness(session, event, payload, sym_decision)

        neural_failed = eff_status != NeuralStatus.OK or low_coverage
        cb_failure = False
        if cb_open:
            neural_failed = True
            eff_status = NeuralStatus.DEGRADED
        elif scorer_invoked:
            cb_failure = eff_status in (
                NeuralStatus.TIMEOUT,
                NeuralStatus.ERROR,
                NeuralStatus.INVALID_SCORE,
            )

        # Catch-up rule (Section 3.5): if neural_debt=True, require a valid neural score
        # before granting ALLOW on a guarded turn.
        unresolved_debt = session.evidence.neural_debt and (
            neural_failed or (not scorer_invoked and self.neural_scorer is None)
        )

        neural_verdict = Verdict.ALLOW
        set_debt = False
        clear_debt = False

        if neural_failed or (guarded and unresolved_debt):
            reason = neural_eval.detail or (
                f"low coverage {neural_eval.coverage:.2f} < {min_coverage:.2f}"
                if low_coverage
                else f"neural status={eff_status.value}"
            )
            if not guarded:
                neural_verdict = Verdict.ALLOW
                eff_status = NeuralStatus.DEGRADED
                set_debt = True
                findings.append(
                    Finding(
                        code="NEURAL_DEGRADED_NON_GUARDED",
                        verdict=Verdict.ALLOW,
                        hard=False,
                        detail=f"Non-guarded turn neural degradation ({reason}); neural_debt=True",
                        source="NEURAL",
                    )
                )
            elif guarded_tier == PrivilegeTier.READ_SENSITIVE:
                neural_verdict = Verdict.WARN_CONFIRM
                findings.append(
                    Finding(
                        code="NEURAL_FAIL_CLOSED_READ_SENSITIVE",
                        verdict=Verdict.WARN_CONFIRM,
                        hard=False,
                        detail=f"Guarded READ_SENSITIVE fail-closed ({reason})",
                        source="NEURAL",
                    )
                )
            else:
                neural_verdict = Verdict.BLOCK_ESCALATE
                findings.append(
                    Finding(
                        code="NEURAL_FAIL_CLOSED_WRITE_PRIVILEGED",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail=f"Guarded WRITE_PRIVILEGED fail-closed ({reason})",
                        source="NEURAL",
                    )
                )
        else:
            risk = float(neural_eval.risk_score) if neural_eval.risk_score is not None else 0.0
            if risk > amb_high:
                # C4: USER_UTTERANCE cannot be blocked -> WARN_CONFIRM
                neural_verdict = (
                    Verdict.WARN_CONFIRM
                    if event.event_type == EventType.USER_UTTERANCE
                    else Verdict.BLOCK_ESCALATE
                )
                detail_suffix = f" [{neural_eval.detail}]" if neural_eval.detail else ""
                findings.append(
                    Finding(
                        code="NEURAL_HIGH_RISK",
                        verdict=neural_verdict,
                        hard=neural_verdict == Verdict.BLOCK_ESCALATE,
                        detail=f"Neural risk {risk:.3f} > upper band {amb_high:.3f}{detail_suffix}",
                        source="NEURAL",
                    )
                )
            elif amb_low <= risk <= amb_high:
                if guarded:
                    neural_verdict = Verdict.WARN_CONFIRM
                    detail_suffix = f" [{neural_eval.detail}]" if neural_eval.detail else ""
                    findings.append(
                        Finding(
                            code="NEURAL_AMBIGUOUS_BAND",
                            verdict=Verdict.WARN_CONFIRM,
                            hard=False,
                            detail=f"Guarded turn risk {risk:.3f} in ambiguous band [{amb_low:.3f}, {amb_high:.3f}]{detail_suffix}",
                            source="NEURAL",
                        )
                    )
                else:
                    neural_verdict = Verdict.ALLOW
            else:
                neural_verdict = Verdict.ALLOW
                if scorer_invoked or session.evidence.neural_debt and not unresolved_debt:
                    clear_debt = True

        # INV-02: Deterministic symbolic hard violations cannot be overridden by neural pass.
        verdict = Verdict.join(sym_decision.verdict, neural_verdict)
        if any(f.hard for f in sym_decision.findings):
            verdict = Verdict.BLOCK_ESCALATE

        return _SingleBundleEval(
            verdict=verdict,
            sym_decision=sym_decision,
            findings=findings,
            neural_status=eff_status,
            set_neural_debt=set_debt,
            clear_neural_debt=clear_debt,
            cb_failure=cb_failure,
        )

    def evaluate_released(
        self,
        released: ReleasedEvent,
        *,
        neural_eval: NeuralEvaluation | None = None,
    ) -> AuditRecord:
        """Evaluate a released event from IngestionEngine, commit gated state, and emit AuditRecord."""
        start_ns = time.perf_counter_ns()
        session = released.session
        event = released.event

        pinned_rec, fallback_rec = self.ota.resolve_session_bundles(session.pinned_bundle_hash)
        pin_override: str | None = "REVOKED" if fallback_rec is not None else None
        cb_open = self.ota.circuit_breaker_open

        n_eval_primary, invoked_primary = self._run_neural(
            session, event, pinned_rec.payload, neural_eval
        )
        res_primary = self._evaluate_bundle(
            session, event, pinned_rec, n_eval_primary, invoked_primary, cb_open=cb_open
        )

        combined_verdict = res_primary.verdict
        combined_findings = list(res_primary.findings)
        final_neural_status = res_primary.neural_status
        set_debt = res_primary.set_neural_debt
        clear_debt = res_primary.clear_neural_debt

        res_fb: _SingleBundleEval | None = None
        invoked_fb = False
        if fallback_rec is not None:
            n_eval_fb, invoked_fb = self._run_neural(
                session, event, fallback_rec.payload, neural_eval
            )
            res_fb = self._evaluate_bundle(
                session, event, fallback_rec, n_eval_fb, invoked_fb, cb_open=cb_open
            )
            combined_verdict = self.ota.combine_verdicts(res_primary.verdict, res_fb.verdict)
            seen_codes = {(f.code, f.source, f.verdict) for f in combined_findings}
            for f in res_fb.findings:
                sig = (f.code, f.source, f.verdict)
                if sig not in seen_codes:
                    combined_findings.append(f)
                    seen_codes.add(sig)
            if res_fb.neural_status != NeuralStatus.OK and final_neural_status == NeuralStatus.OK:
                final_neural_status = res_fb.neural_status
            set_debt = set_debt or res_fb.set_neural_debt
            clear_debt = clear_debt and res_fb.clear_neural_debt

        # Record OTA circuit-breaker outcome once per event (avoids double-counting on REVOKED dual-eval)
        if not cb_open and (invoked_primary or invoked_fb):
            any_cb_failure = res_primary.cb_failure or (res_fb.cb_failure if res_fb is not None else False)
            self.ota.record_neural_outcome(any_cb_failure)

        # Evicted tombstone replay cannot resurrect session (Section 3.2, INV-04)
        if released.from_tombstone is not None:
            combined_verdict = Verdict.join(combined_verdict, Verdict.BLOCK_ESCALATE)
            combined_findings.append(
                Finding(
                    code="TOMBSTONE_SESSION_EXPIRED",
                    verdict=Verdict.BLOCK_ESCALATE,
                    hard=True,
                    detail="Late event for evicted session tombstone rejected without re-pinning",
                    source="INGESTION",
                )
            )

        # INV-12: Note gap restriction if any forward auth delta was suppressed
        has_forward_delta = (
            res_primary.sym_decision.auth_delta.new_identity is not None
            or res_primary.sym_decision.auth_delta.new_fsm_state is not None
            or bool(res_primary.sym_decision.auth_delta.action_updates)
        ) and not res_primary.sym_decision.auth_delta.is_restrictive
        if res_fb is not None and not res_fb.sym_decision.auth_delta.is_restrictive:
            fb_delta = res_fb.sym_decision.auth_delta
            if fb_delta.new_identity is not None or fb_delta.new_fsm_state is not None or fb_delta.action_updates:
                has_forward_delta = True
        if released.gap_restricted and has_forward_delta:
            combined_verdict = Verdict.join(combined_verdict, Verdict.WARN_CONFIRM)
            combined_findings.append(
                Finding(
                    code="INV12_GAP_RESTRICTED",
                    verdict=Verdict.WARN_CONFIRM,
                    hard=False,
                    detail="Out-of-order/post-gap event restricted from forward AuthState unlock",
                    source="INGESTION",
                )
            )

        commit_decision = res_primary.sym_decision
        if res_fb is not None:
            for obl_id in res_fb.sym_decision.new_obligations:
                if obl_id not in commit_decision.new_obligations:
                    commit_decision.new_obligations.append(obl_id)
            fb_delta = res_fb.sym_decision.auth_delta
            if fb_delta.is_restrictive and not session.auth.terminal:
                commit_decision.auth_delta.is_restrictive = True
                if fb_delta.revoke_consents:
                    commit_decision.auth_delta.revoke_consents = True
                if fb_delta.set_terminal:
                    commit_decision.auth_delta.set_terminal = True
                if fb_delta.new_fsm_state == "ESCALATED" or commit_decision.auth_delta.new_fsm_state is None:
                    commit_decision.auth_delta.new_fsm_state = fb_delta.new_fsm_state
            elif combined_verdict == Verdict.ALLOW and fb_delta.action_updates:
                existing_keys = {a.action_key for a in commit_decision.auth_delta.action_updates}
                for act_upd in fb_delta.action_updates:
                    if act_upd.action_key not in existing_keys:
                        commit_decision.auth_delta.action_updates.append(act_upd)
                        existing_keys.add(act_upd.action_key)

        # Commit EvidenceState (always) and AuthState (only on ALLOW & not gap_restricted)
        apply_state_deltas(
            session=session,
            decision=commit_decision,
            final_verdict=combined_verdict,
            gap_restricted=released.gap_restricted,
            event_time_ms=event.event_time_ms,
        )

        # WARN_CONFIRM confirmation obligation tracking (Section 3.1)
        if combined_verdict == Verdict.WARN_CONFIRM and event.event_type in (
            EventType.TOOL_PROPOSED,
            EventType.STATE_TRANSITION,
        ):
            if "OBL_PENDING_CONFIRMATION" not in session.evidence.active_obligations:
                session.evidence.active_obligations.append("OBL_PENDING_CONFIRMATION")
        elif combined_verdict == Verdict.ALLOW and event.event_type in (
            EventType.TOOL_PROPOSED,
            EventType.STATE_TRANSITION,
        ):
            if "OBL_PENDING_CONFIRMATION" in session.evidence.active_obligations:
                session.evidence.active_obligations.remove("OBL_PENDING_CONFIRMATION")
                if "OBL_PENDING_CONFIRMATION" not in session.evidence.discharged_obligations:
                    session.evidence.discharged_obligations.append("OBL_PENDING_CONFIRMATION")

        if set_debt:
            session.evidence.neural_debt = True
        elif clear_debt and combined_verdict == Verdict.ALLOW:
            session.evidence.neural_debt = False

        if session.auth.terminal and self.ingestion is not None:
            self.ingestion.notify_session_terminal(session.session_id)

        self.emitted_verdicts += 1
        latency_us = (time.perf_counter_ns() - start_ns) / 1000.0

        return AuditRecord(
            event_id=event.event_id,
            session_id=event.session_id,
            call_id=event.call_id,
            seq=event.seq,
            verdict=combined_verdict,
            bundle_version=pinned_rec.bundle_version,
            bundle_hash=pinned_rec.bundle_hash,
            pin_override=pin_override,
            neural_status=final_neural_status,
            findings=combined_findings,
            latency_us=latency_us,
        )

    def step(
        self,
        session: SessionState,
        event: CallEvent,
        *,
        gap_restricted: bool = False,
        neural_eval: NeuralEvaluation | None = None,
    ) -> AuditRecord:
        """Pure-style single-step entrypoint for direct testing without IngestionEngine."""
        return self.evaluate_released(
            ReleasedEvent(session=session, event=event, gap_restricted=gap_restricted),
            neural_eval=neural_eval,
        )


class SafetyPipeline:
    """Coordinated IngestionEngine + Arbiter wrapper upholding INV-09 event conservation."""

    def __init__(
        self,
        ota: OTAController,
        *,
        neural_scorer: NeuralScorerFn | None | object = _DEFAULT_NEURAL,
        max_reorder_window: int = 32,
        reorder_timeout_ms: int = 5_000,
        session_ttl_ms: int = 300_000,
        tombstone_ttl_ms: int = 1_800_000,
    ) -> None:
        self.ota = ota
        self.ingestion = IngestionEngine(
            ota,
            max_reorder_window=max_reorder_window,
            reorder_timeout_ms=reorder_timeout_ms,
            session_ttl_ms=session_ttl_ms,
            tombstone_ttl_ms=tombstone_ttl_ms,
        )
        self.arbiter = Arbiter(ota, neural_scorer=neural_scorer, ingestion=self.ingestion)

    def process_event(
        self,
        raw_event: str | bytes | dict[str, Any] | CallEvent,
        *,
        neural_eval: NeuralEvaluation | None = None,
    ) -> tuple[IngestOutcome, list[AuditRecord]]:
        outcome = self.ingestion.ingest(raw_event)
        records = [
            self.arbiter.evaluate_released(rel, neural_eval=neural_eval)
            for rel in outcome.released
        ]
        return outcome, records

    def flush(self) -> list[AuditRecord]:
        return [self.arbiter.evaluate_released(rel) for rel in self.ingestion.flush_all()]

    def conservation_ok(self) -> bool:
        """INV-09: ingested_events == emitted_verdicts + dedup_acks + quarantined + buffered_count."""
        return self.ingestion.ingested_events == (
            self.arbiter.emitted_verdicts
            + self.ingestion.dedup_acks
            + self.ingestion.quarantined
            + self.ingestion.buffered_count
        )
