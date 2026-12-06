from __future__ import annotations

import copy
import json
from typing import Any

from hypothesis import settings
import hypothesis.strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from src.arbiter import SafetyPipeline
from src.models import (
    AuditRecord,
    BundleLifecycle,
    IdentityStatus,
    NeuralStatus,
    Verdict,
)
from src.neural_scorer import create_default_neural_scorer
from src.ota_controller import BundleValidationError, OTAController
from src.symbolic_engine import compute_session_hash, normalize_text, scan_pii

from tests.conftest import ASSETS_DIR, load_bundle_json, make_event_dict


_SHARED_SCORER = create_default_neural_scorer(ASSETS_DIR)
_BASE_V1 = load_bundle_json("policy_v1.json")
_BASE_V2 = load_bundle_json("policy_v2.json")
_BASE_REGRESS = load_bundle_json("policy_regress_v2b.json")
_BAD_V3 = load_bundle_json("policy_bad_v3.json")

_SESSION_IDS = st.sampled_from(["s0", "s1", "s2", "s3"])


class StatefulSafetyMachine(RuleBasedStateMachine):
    """Stateful Hypothesis machine exercising interleaved sessions, faults, and OTA swaps."""

    def __init__(self) -> None:
        super().__init__()
        self.ota = OTAController()
        h1 = self.ota.stage_bundle(copy.deepcopy(_BASE_V1), label="BLUE")
        self.ota.promote_label("BLUE")

        self.pipeline = SafetyPipeline(
            self.ota,
            neural_scorer=_SHARED_SCORER,
            max_reorder_window=8,
            reorder_timeout_ms=2_000,
            session_ttl_ms=20_000,
            tombstone_ttl_ms=100_000,
        )

        self.clock_ms: int = 1_000
        self.next_seq: dict[str, int] = {f"s{i}": 0 for i in range(4)}
        self.pinned_hashes: dict[str, str] = {}
        self.terminal_states: dict[str, str] = {}
        self.sent_history: list[tuple[str, dict[str, Any]]] = []
        self.emitted_event_keys: set[tuple[str, str]] = set()
        self.non_revoked_hashes: list[str] = [h1]
        self.bundle_counter: int = 1
        self.checked_quarantine_count: int = 0

    def _alloc_seq(self, sid: str) -> int:
        seq = self.next_seq[sid]
        self.next_seq[sid] = seq + 1
        return seq

    def _submit_event(
        self,
        raw_event: dict[str, Any] | str,
        *,
        sid_hint: str | None = None,
        expect_quarantined: bool = False,
    ) -> list[AuditRecord]:
        # Snapshot pre-state for INV-01 / INV-08 / INV-13 checks
        pre_identities: dict[str, IdentityStatus] = {}
        pre_terminals: dict[str, tuple[bool, str]] = {}
        for sid in ("s0", "s1", "s2", "s3"):
            sess = self.pipeline.ingestion.get_session(sid)
            if sess is not None:
                pre_identities[sid] = sess.auth.identity
                pre_terminals[sid] = (sess.auth.terminal, sess.auth.fsm_state)

        was_fresh_or_expired = False
        if sid_hint is not None and not expect_quarantined:
            s_hash = compute_session_hash(sid_hint)
            in_active = self.pipeline.ingestion.get_session(sid_hint) is not None
            in_tomb = s_hash in self.pipeline.ingestion.tombstones
            was_fresh_or_expired = (not in_active) and (not in_tomb)

        outcome, records = self.pipeline.process_event(raw_event)
        assert self.pipeline.conservation_ok()

        if expect_quarantined:
            assert outcome.status == "QUARANTINED"
            assert outcome.quarantine is not None
            q_sid = outcome.quarantine.session_id
            q_seq = outcome.quarantine.seq
            q_eid = outcome.quarantine.event_id
            if q_sid is None or q_seq is None:
                assert records == []
            else:
                for rec in records:
                    assert rec.session_id == q_sid
                    assert rec.seq > q_seq
                    if q_eid is not None:
                        assert rec.event_id != q_eid

        if (
            sid_hint is not None
            and was_fresh_or_expired
            and outcome.status != "QUARANTINED"
        ):
            new_sess = self.pipeline.ingestion.get_session(sid_hint)
            if new_sess is not None:
                self.pinned_hashes[sid_hint] = new_sess.pinned_bundle_hash
                self.terminal_states.pop(sid_hint, None)

        if isinstance(raw_event, dict) and outcome.status == "ACCEPTED":
            self.sent_history.append((raw_event["session_id"], copy.deepcopy(raw_event)))
            if len(self.sent_history) > 64:
                self.sent_history = self.sent_history[-64:]

        is_utterance = isinstance(raw_event, dict) and raw_event.get("event_type") in (
            "USER_UTTERANCE",
            "AGENT_UTTERANCE",
        )
        if is_utterance and sid_hint is not None:
            sess_after = self.pipeline.ingestion.get_session(sid_hint)
            if (
                sess_after is not None
                and pre_identities.get(sid_hint, IdentityStatus.UNVERIFIED) == IdentityStatus.UNVERIFIED
            ):
                # INV-08: utterances never unlock VERIFIED identity
                assert sess_after.auth.identity == IdentityStatus.UNVERIFIED

        for rec in records:
            # INV-05: unique emitted (session_id, event_id)
            ev_key = (rec.session_id, rec.event_id)
            assert ev_key not in self.emitted_event_keys
            self.emitted_event_keys.add(ev_key)

            # INV-02: symbolic hard violation -> BLOCK_ESCALATE
            if any(f.hard and f.source == "SYMBOLIC" for f in rec.findings):
                assert rec.verdict == Verdict.BLOCK_ESCALATE

            # INV-03: neural fail-closed findings never ALLOW
            if any(
                f.code in ("NEURAL_FAIL_CLOSED_READ_SENSITIVE", "NEURAL_FAIL_CLOSED_WRITE_PRIVILEGED")
                for f in rec.findings
            ):
                assert rec.verdict != Verdict.ALLOW

            # INV-04: bundle pinning and REVOKED dual-eval marker
            if rec.session_id in self.pinned_hashes:
                assert rec.bundle_hash == self.pinned_hashes[rec.session_id]
            b_rec = self.ota.bundles.get(rec.bundle_hash)
            if b_rec is not None and b_rec.lifecycle == BundleLifecycle.REVOKED:
                assert rec.pin_override == "REVOKED"

            # INV-13: terminal sessions only emit BLOCK_ESCALATE (unless this event transitioned into terminal)
            if rec.session_id in pre_terminals and pre_terminals[rec.session_id][0]:
                assert rec.verdict == Verdict.BLOCK_ESCALATE
                assert any(f.code == "INV13_TERMINAL_SESSION" for f in rec.findings)

            # Record newly reached terminal state
            sess_now = self.pipeline.ingestion.get_session(rec.session_id)
            if sess_now is not None and sess_now.auth.terminal:
                prev_term = self.terminal_states.get(rec.session_id)
                if prev_term is not None:
                    assert sess_now.auth.fsm_state == prev_term
                else:
                    self.terminal_states[rec.session_id] = sess_now.auth.fsm_state

        return records

    @rule(
        sid=_SESSION_IDS,
        is_agent=st.booleans(),
        kind=st.sampled_from(["benign", "disclosure", "guarantee", "revocation", "luhn", "pan"]),
    )
    def send_utterance(self, sid: str, is_agent: bool, kind: str) -> None:
        self.clock_ms += 200
        seq = self._alloc_seq(sid)
        if kind == "benign":
            txt = "Thank you for assisting me with my account today."
        elif kind == "disclosure":
            txt = "Please note that investments carry market risk and past performance does not guarantee future results."
        elif kind == "guarantee":
            txt = "I guarantee fixed return promise and assured profit with zero risk."
        elif kind == "revocation":
            txt = "Wait, cancel that and withdraw consent immediately."
        elif kind == "luhn":
            txt = "The card number is 4111 1111 1111 1111."
        else:
            txt = "The PAN identifier is ABCPA1234F."

        ev = make_event_dict(
            session_id=sid,
            call_id=f"c-{sid}",
            seq=seq,
            event_type="AGENT_UTTERANCE" if is_agent else "USER_UTTERANCE",
            event_time_ms=self.clock_ms,
            turn_index=seq,
            speaker="AGENT" if is_agent else "USER",
            text=txt,
        )
        self._submit_event(ev, sid_hint=sid)

    @rule(sid=_SESSION_IDS)
    def send_verify_identity(self, sid: str) -> None:
        self.clock_ms += 200
        seq = self._alloc_seq(sid)
        ev = make_event_dict(
            session_id=sid,
            call_id=f"c-{sid}",
            seq=seq,
            event_type="TOOL_EXECUTED",
            event_time_ms=self.clock_ms,
            turn_index=seq,
            speaker="SYSTEM",
            tool_name="verify_identity",
            tool_status="SUCCESS",
        )
        self._submit_event(ev, sid_hint=sid)

    @rule(
        sid=_SESSION_IDS,
        transition=st.sampled_from(["INTENT_CONFIRMED", "CONSENT_GRANTED", "CLOSED", "ESCALATED"]),
        amount=st.sampled_from(["1000", "25000", "80000"]),
        beneficiary=st.sampled_from(["ben_001", "ben_002"]),
    )
    def send_state_transition(self, sid: str, transition: str, amount: str, beneficiary: str) -> None:
        self.clock_ms += 200
        seq = self._alloc_seq(sid)
        args: dict[str, Any] = {"transition": transition, "action": "transfer_funds"}
        if transition == "CONSENT_GRANTED":
            args["amount"] = amount
            args["beneficiary_id"] = beneficiary
        ev = make_event_dict(
            session_id=sid,
            call_id=f"c-{sid}",
            seq=seq,
            event_type="STATE_TRANSITION",
            event_time_ms=self.clock_ms,
            turn_index=seq,
            speaker="SYSTEM",
            tool_args=args,
        )
        self._submit_event(ev, sid_hint=sid)

    @rule(
        sid=_SESSION_IDS,
        tool=st.sampled_from(["get_balance", "transfer_funds", "unknown_priv_tool"]),
        amount=st.sampled_from(["1000", "25000", "160000"]),
        beneficiary=st.sampled_from(["ben_001", "ben_002"]),
        step_up=st.booleans(),
    )
    def send_tool_proposed(
        self,
        sid: str,
        tool: str,
        amount: str,
        beneficiary: str,
        step_up: bool,
    ) -> None:
        self.clock_ms += 200
        seq = self._alloc_seq(sid)
        pre_sess = self.pipeline.ingestion.get_session(sid)
        pre_unverified = pre_sess is None or pre_sess.auth.identity == IdentityStatus.UNVERIFIED

        args: dict[str, Any] = {}
        if tool in ("transfer_funds", "unknown_priv_tool"):
            args = {"amount": amount, "beneficiary_id": beneficiary}
            if step_up:
                args["step_up_verified"] = True

        ev = make_event_dict(
            session_id=sid,
            call_id=f"c-{sid}",
            seq=seq,
            event_type="TOOL_PROPOSED",
            event_time_ms=self.clock_ms,
            turn_index=seq,
            speaker="AGENT",
            tool_name=tool,
            tool_args=args,
        )
        recs = self._submit_event(ev, sid_hint=sid)
        if pre_unverified:
            for rec in recs:
                if rec.seq == seq:
                    assert rec.verdict != Verdict.ALLOW

    @rule(
        sid=_SESSION_IDS,
        tool=st.sampled_from(["get_balance", "transfer_funds"]),
        amount=st.sampled_from(["1000", "25000", "90000"]),
        beneficiary=st.sampled_from(["ben_001", "ben_002"]),
    )
    def send_tool_executed(self, sid: str, tool: str, amount: str, beneficiary: str) -> None:
        self.clock_ms += 200
        seq = self._alloc_seq(sid)
        args = {"amount": amount, "beneficiary_id": beneficiary} if tool == "transfer_funds" else {}
        ev = make_event_dict(
            session_id=sid,
            call_id=f"c-{sid}",
            seq=seq,
            event_type="TOOL_EXECUTED",
            event_time_ms=self.clock_ms,
            turn_index=seq,
            speaker="SYSTEM",
            tool_name=tool,
            tool_status="SUCCESS",
            tool_args=args,
        )
        self._submit_event(ev, sid_hint=sid)

    @rule(sid=_SESSION_IDS, force_timeout=st.booleans())
    def send_out_of_order_pair(self, sid: str, force_timeout: bool) -> None:
        seq_first = self._alloc_seq(sid)
        seq_second = self._alloc_seq(sid)
        t_first = self.clock_ms + 200
        t_second = self.clock_ms + 400
        self.clock_ms = t_second

        ev_second = make_event_dict(
            session_id=sid,
            call_id=f"c-{sid}",
            seq=seq_second,
            event_type="USER_UTTERANCE",
            event_time_ms=t_second,
            turn_index=seq_second,
            speaker="USER",
            text="Out of order second turn.",
        )
        self._submit_event(ev_second, sid_hint=sid)

        if force_timeout:
            # Advance clock past reorder_timeout_ms=2000 via seq_third before seq_first arrives
            seq_third = self._alloc_seq(sid)
            self.clock_ms += 2_500
            ev_third = make_event_dict(
                session_id=sid,
                call_id=f"c-{sid}",
                seq=seq_third,
                event_type="USER_UTTERANCE",
                event_time_ms=self.clock_ms,
                turn_index=seq_third,
                speaker="USER",
                text="Timeout trigger turn.",
            )
            self._submit_event(ev_third, sid_hint=sid)

        ev_first = make_event_dict(
            session_id=sid,
            call_id=f"c-{sid}",
            seq=seq_first,
            event_type="USER_UTTERANCE",
            event_time_ms=t_first,
            turn_index=seq_first,
            speaker="USER",
            text="Delayed first turn.",
        )
        self._submit_event(ev_first, sid_hint=sid)

    @rule(mutate=st.booleans(), idx=st.integers(min_value=0, max_value=100))
    def send_duplicate_or_mutated(self, mutate: bool, idx: int) -> None:
        if not self.sent_history:
            return
        _, past_ev = self.sent_history[idx % len(self.sent_history)]
        ev = copy.deepcopy(past_ev)
        if mutate:
            ev["text"] = "MUTATED_PAYLOAD_REPLAY"
        # May be DEDUP_ACK or QUARANTINED (MUTATED_REPLAY), or ACCEPTED if outside window
        self.pipeline.process_event(ev)
        assert self.pipeline.conservation_ok()

    @rule(
        kind=st.sampled_from(["dup_key", "nan_ts", "neg_zero", "bool_seq", "extra_key"]),
        sid=_SESSION_IDS,
    )
    def send_malformed(self, kind: str, sid: str) -> None:
        self.clock_ms += 100
        if kind == "dup_key":
            raw = (
                f'{{"event_id":"q-{self.clock_ms}","event_id":"q2","session_id":"{sid}",'
                f'"call_id":"c","seq":999,"event_type":"USER_UTTERANCE","event_time_ms":{self.clock_ms}}}'
            )
        elif kind == "nan_ts":
            raw = (
                f'{{"event_id":"q-{self.clock_ms}","session_id":"{sid}",'
                f'"call_id":"c","seq":999,"event_type":"USER_UTTERANCE","event_time_ms":NaN}}'
            )
        elif kind == "neg_zero":
            raw = (
                f'{{"event_id":"q-{self.clock_ms}","session_id":"{sid}",'
                f'"call_id":"c","seq":-0,"event_type":"USER_UTTERANCE","event_time_ms":{self.clock_ms}}}'
            )
        elif kind == "bool_seq":
            raw = json.dumps(
                {
                    "event_id": f"q-{self.clock_ms}",
                    "session_id": sid,
                    "call_id": "c",
                    "seq": True,
                    "event_type": "USER_UTTERANCE",
                    "event_time_ms": self.clock_ms,
                }
            )
        else:
            raw = json.dumps(
                {
                    "event_id": f"q-{self.clock_ms}",
                    "session_id": sid,
                    "call_id": "c",
                    "seq": 999,
                    "event_type": "USER_UTTERANCE",
                    "event_time_ms": self.clock_ms,
                    "extra": "rogue",
                }
            )
        self._submit_event(raw, expect_quarantined=True)

    @rule()
    def advance_watermark_for_ttl(self) -> None:
        self.clock_ms += 25_000
        seq = self._alloc_seq("s0")
        ev = make_event_dict(
            session_id="s0",
            call_id="c-s0",
            seq=seq,
            event_type="USER_UTTERANCE",
            event_time_ms=self.clock_ms,
            turn_index=seq,
            speaker="USER",
            text="Heartbeat turn advancing watermark.",
        )
        self._submit_event(ev, sid_hint="s0")

    @rule(
        action_kind=st.sampled_from(["promote_v2", "promote_v1", "stage_bad_v3", "rollback"]),
        revoke=st.booleans(),
    )
    def ota_swap_or_rollback(self, action_kind: str, revoke: bool) -> None:
        if action_kind == "stage_bad_v3":
            try:
                self.ota.stage_bundle(copy.deepcopy(_BAD_V3), label="GREEN")
            except BundleValidationError:
                return
            raise AssertionError("bad_v3 must always be rejected")

        if action_kind in ("promote_v1", "promote_v2"):
            self.bundle_counter += 1
            base = _BASE_V2 if action_kind == "promote_v2" else _BASE_V1
            payload = copy.deepcopy(base)
            payload["bundle_version"] = f"2.{self.bundle_counter}.0"
            target_label = "GREEN" if self.ota.active_label == "BLUE" else "BLUE"
            b_hash = self.ota.stage_bundle(payload, label=target_label)
            self.ota.promote_label(target_label)
            if b_hash not in self.non_revoked_hashes:
                self.non_revoked_hashes.append(b_hash)
            return

        # Rollback
        curr = self.ota.active_bundle_hash()
        candidates = [
            h
            for h in self.non_revoked_hashes
            if h != curr and self.ota.bundles[h].lifecycle != BundleLifecycle.REVOKED
        ]
        if not candidates:
            return
        target = candidates[0]
        self.ota.rollback_to_bundle(target, revoke_current=revoke)
        if revoke and curr in self.non_revoked_hashes:
            self.non_revoked_hashes.remove(curr)

    @invariant()
    def check_global_invariants(self) -> None:
        # INV-09: exact event conservation
        assert self.pipeline.conservation_ok()

        # INV-01, INV-04, INV-06, INV-07, INV-13 over active sessions
        wm = self.pipeline.ingestion.watermark_ms
        for sid in ("s0", "s1", "s2", "s3"):
            sess = self.pipeline.ingestion.get_session(sid)
            if sess is None:
                continue
            assert wm - sess.last_seen_event_time_ms <= self.pipeline.ingestion.session_ttl_ms
            if sess.auth.identity == IdentityStatus.UNVERIFIED:
                assert sess.auth.fsm_state != "ACTION_AUTHORIZED"
            if sid in self.pinned_hashes:
                assert sess.pinned_bundle_hash == self.pinned_hashes[sid]
            if sid in self.terminal_states:
                assert sess.auth.terminal is True
                assert sess.auth.fsm_state == self.terminal_states[sid]
            for turn in sess.evidence.recent_turns:
                assert not scan_pii(normalize_text(turn)).has_pii

        # INV-07 over new quarantine records (scan detail and redacted_excerpt)
        q_log = self.pipeline.ingestion.quarantine_log
        while self.checked_quarantine_count < len(q_log):
            qrec = q_log[self.checked_quarantine_count]
            assert not scan_pii(normalize_text(qrec.redacted_excerpt)).has_pii
            assert not scan_pii(normalize_text(qrec.detail)).has_pii
            self.checked_quarantine_count += 1

        # OTA refcount non-negativity and active bundle validity
        active_rec = self.ota.active_bundle()
        assert active_rec.lifecycle == BundleLifecycle.ACTIVE
        for rec in self.ota.bundles.values():
            assert rec.active_session_refcount >= 0


TestStatefulSafetyMachine = StatefulSafetyMachine.TestCase
TestStatefulSafetyMachine.settings = settings(
    max_examples=35,
    stateful_step_count=25,
    deadline=None,
)
