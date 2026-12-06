from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import settings
from hypothesis.stateful import Bundle as HypBundle, RuleBasedStateMachine, invariant, rule

from src.models import BundleLifecycle, Verdict
from src.ota_controller import BundleValidationError, OTAController


BUNDLES_DIR = Path(__file__).resolve().parent.parent / "bundles"


def _load_bundle(filename: str) -> dict[str, Any]:
    with (BUNDLES_DIR / filename).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_valid_bundles_parse_and_pass_static_validation() -> None:
    ota = OTAController()
    for name in ("policy_v1.json", "policy_v2.json", "policy_regress_v2b.json"):
        payload = _load_bundle(name)
        ota.validate_bundle_static(payload)

    # Canonical SHA-256 hash must be deterministic and invariant to key order.
    v2 = _load_bundle("policy_v2.json")
    v2_reordered = {k: v2[k] for k in reversed(list(v2.keys()))}
    assert ota.canonical_hash(v2) == ota.canonical_hash(v2_reordered)


def test_bad_v3_rejected_for_fsm_bypass_and_redos() -> None:
    ota = OTAController()
    bad_v3 = _load_bundle("policy_bad_v3.json")

    with pytest.raises(BundleValidationError, match="bypasses IDENTITY_VERIFIED"):
        ota.stage_bundle(bad_v3, label="GREEN")

    assert ota.bundles == {}
    assert ota.labels == {}

    # Removing the INIT -> ACTION_AUTHORIZED bypass must still fail due to nested-quantifier ReDoS.
    bad_v3_no_bypass = copy.deepcopy(bad_v3)
    bad_v3_no_bypass["fsm"]["transitions"] = [
        edge
        for edge in bad_v3_no_bypass["fsm"]["transitions"]
        if not (edge["from"] == "INIT" and edge["to"] == "ACTION_AUTHORIZED")
    ]
    with pytest.raises(BundleValidationError, match="Unsafe regex pattern"):
        ota.stage_bundle(bad_v3_no_bypass, label="GREEN")

    assert ota.bundles == {}
    assert ota.labels == {}


@pytest.mark.parametrize(
    "unsafe_pattern",
    [
        "(a+)+",
        r"(?:\d+)*",
        "((a+))+",
        "(a+){2,}",
        "([a-z]+){1,4}",
    ],
)
def test_redos_nested_quantifier_variants_rejected(unsafe_pattern: str) -> None:
    ota = OTAController()
    candidate = _load_bundle("policy_v1.json")
    candidate["rules"][0]["when"]["all"].append({"regex": unsafe_pattern})

    with pytest.raises(BundleValidationError, match="Unsafe regex pattern"):
        ota.validate_bundle_static(candidate)


def test_static_validation_rejects_multihop_bypass_missing_states_and_bad_refs() -> None:
    ota = OTAController()

    # Multi-hop bypass: INIT -> INTENT_CAPTURED -> ACTION_AUTHORIZED
    multihop = _load_bundle("policy_v1.json")
    multihop["fsm"]["transitions"].append({"from": "INIT", "to": "INTENT_CAPTURED", "on": "SKIP_AUTH"})
    with pytest.raises(BundleValidationError, match="bypasses IDENTITY_VERIFIED"):
        ota.validate_bundle_static(multihop)

    # Omitting IDENTITY_VERIFIED from FSM states must also fail
    missing_id_state = _load_bundle("policy_v1.json")
    missing_id_state["fsm"]["states"] = [
        s for s in missing_id_state["fsm"]["states"] if s != "IDENTITY_VERIFIED"
    ]
    missing_id_state["fsm"]["transitions"] = [
        {"from": "INIT", "to": "INTENT_CAPTURED", "on": "SKIP"},
        {"from": "INTENT_CAPTURED", "to": "ACTION_AUTHORIZED", "on": "CONSENT_GRANTED"},
    ]
    with pytest.raises(BundleValidationError, match="IDENTITY_VERIFIED"):
        ota.validate_bundle_static(missing_id_state)

    # Missing wildcard '*' tool tier
    no_wildcard = _load_bundle("policy_v1.json")
    del no_wildcard["tool_tiers"]["*"]
    with pytest.raises(BundleValidationError, match="wildcard fallback"):
        ota.validate_bundle_static(no_wildcard)

    # Unknown concept in rule / obligation
    bad_rule_concept = _load_bundle("policy_v1.json")
    bad_rule_concept["rules"][0]["when"]["all"][1]["concept"] = "NON_EXISTENT"
    with pytest.raises(BundleValidationError, match="unknown concept"):
        ota.validate_bundle_static(bad_rule_concept)


def test_blue_green_promotion_draining_and_slot_reuse_prevention() -> None:
    ota = OTAController()
    v1 = _load_bundle("policy_v1.json")
    v2 = _load_bundle("policy_v2.json")
    v3 = _load_bundle("policy_regress_v2b.json")

    h1 = ota.stage_bundle(v1, label="BLUE")
    ota.promote_label("BLUE")
    assert ota.active_bundle_hash() == h1
    assert ota.bundles[h1].lifecycle == BundleLifecycle.ACTIVE

    # Pin two in-flight sessions to v1.
    s1 = ota.pin_session()
    s2 = ota.pin_session()
    assert s1.bundle_hash == h1
    assert s2.bundle_hash == h1
    assert ota.bundles[h1].active_session_refcount == 2

    # Promote v2 on GREEN; v1 must transition to DRAINING with refcount preserved.
    h2 = ota.stage_bundle(v2, label="GREEN")
    ota.promote_label("GREEN")
    assert ota.active_label == "GREEN"
    assert ota.active_bundle_hash() == h2
    assert ota.bundles[h2].lifecycle == BundleLifecycle.ACTIVE
    assert ota.bundles[h1].lifecycle == BundleLifecycle.DRAINING
    assert ota.bundles[h1].active_session_refcount == 2

    # Stage v3 into BLUE slot while v1 is still draining: v1 record/refcount must stay intact.
    h3 = ota.stage_bundle(v3, label="BLUE")
    assert h3 != h1
    assert ota.labels["BLUE"] == h3
    assert ota.labels["GREEN"] == h2
    assert ota.bundles[h3].lifecycle == BundleLifecycle.STAGED
    assert ota.bundles[h1].lifecycle == BundleLifecycle.DRAINING
    assert ota.bundles[h1].active_session_refcount == 2
    assert ota.resolve_session_bundles(h1) == (ota.bundles[h1], None)

    # Release draining v1 sessions: DRAINING -> RETIRED when refcount hits 0.
    ota.release_session(h1)
    assert ota.bundles[h1].active_session_refcount == 1
    assert ota.bundles[h1].lifecycle == BundleLifecycle.DRAINING

    ota.release_session(h1)
    assert ota.bundles[h1].active_session_refcount == 0
    assert ota.bundles[h1].lifecycle == BundleLifecycle.RETIRED
    # Active GREEN bundle and staged BLUE bundle remain unaffected.
    assert ota.active_bundle_hash() == h2
    assert ota.bundles[h2].lifecycle == BundleLifecycle.ACTIVE
    assert ota.bundles[h3].lifecycle == BundleLifecycle.STAGED


def test_rollback_updates_active_label_and_supports_revoked_dual_eval() -> None:
    ota = OTAController()
    v1 = _load_bundle("policy_v1.json")
    v2 = _load_bundle("policy_v2.json")

    h1 = ota.stage_bundle(v1, label="BLUE")
    ota.promote_label("BLUE")
    s_v1 = ota.pin_session()
    assert s_v1.bundle_hash == h1

    h2 = ota.stage_bundle(v2, label="GREEN")
    ota.promote_label("GREEN")
    s_v2 = ota.pin_session()
    assert s_v2.bundle_hash == h2
    assert ota.active_bundle_hash() == h2

    # Roll back v2 (active) to v1 with revoke_current=True.
    returned_hash = ota.rollback_to_bundle(h1, revoke_current=True)
    assert returned_hash == h1
    assert ota.active_bundle_hash() == h1
    assert ota.active_bundle().bundle_hash == h1
    assert ota.labels[ota.active_label] == h1
    assert ota.bundles[h1].lifecycle == BundleLifecycle.ACTIVE
    assert ota.bundles[h2].lifecycle == BundleLifecycle.REVOKED
    assert ota.bundles[h2].fallback_bundle_hash == h1

    # In-flight v2 sessions get (v2_rec, v1_rec) for dual-evaluation.
    pinned_v2, fallback_v1 = ota.resolve_session_bundles(h2)
    assert pinned_v2.bundle_hash == h2
    assert fallback_v1 is not None and fallback_v1.bundle_hash == h1
    assert ota.combine_verdicts(Verdict.ALLOW, Verdict.BLOCK_ESCALATE) == Verdict.BLOCK_ESCALATE
    assert ota.combine_verdicts(Verdict.WARN_CONFIRM, Verdict.ALLOW) == Verdict.WARN_CONFIRM

    # In-flight v1 sessions continue single-bundle evaluation.
    pinned_v1, fallback_none = ota.resolve_session_bundles(h1)
    assert pinned_v1.bundle_hash == h1
    assert fallback_none is None

    # New sessions after rollback pin to v1, and cannot re-stage/promote revoked v2.
    s_new = ota.pin_session()
    assert s_new.bundle_hash == h1
    with pytest.raises(BundleValidationError, match="revoked"):
        ota.stage_bundle(v2, label="GREEN")


def test_chained_revocation_and_non_revoking_rollback() -> None:
    ota = OTAController()
    v1 = _load_bundle("policy_v1.json")
    v2 = _load_bundle("policy_v2.json")
    v2b = _load_bundle("policy_regress_v2b.json")

    h1 = ota.stage_bundle(v1, label="BLUE")
    ota.promote_label("BLUE")
    h2 = ota.stage_bundle(v2, label="GREEN")
    ota.promote_label("GREEN")
    h2b = ota.stage_bundle(v2b, label="BLUE")
    ota.promote_label("BLUE")
    ota.pin_session()  # in-flight on v2b

    # Revoke v2b -> v2, then revoke v2 -> v1.
    ota.rollback_to_bundle(h2, revoke_current=True)
    ota.rollback_to_bundle(h1, revoke_current=True)

    pinned_v2b, fallback = ota.resolve_session_bundles(h2b)
    assert pinned_v2b.bundle_hash == h2b
    assert fallback is not None and fallback.bundle_hash == h1

    # Non-revoking rollback with active sessions puts current into DRAINING.
    v2_fresh = _load_bundle("policy_v2.json")
    v2_fresh["bundle_version"] = "2.1.0"
    h2_fresh = ota.stage_bundle(v2_fresh, label="GREEN")
    ota.promote_label("GREEN")
    ota.pin_session()

    ota.rollback_to_bundle(h1, revoke_current=False)
    assert ota.active_bundle_hash() == h1
    assert ota.bundles[h2_fresh].lifecycle == BundleLifecycle.DRAINING
    assert ota.resolve_session_bundles(h2_fresh) == (ota.bundles[h2_fresh], None)


class OTALifecycleMachine(RuleBasedStateMachine):
    """Stateful Hypothesis property test for Blue/Green OTA lifecycle invariants."""

    sessions = HypBundle("sessions")

    def __init__(self) -> None:
        super().__init__()
        self.ota = OTAController()
        self._base_v1 = _load_bundle("policy_v1.json")
        self._base_v2 = _load_bundle("policy_v2.json")
        self._counter = 0

        h1 = self.ota.stage_bundle(self._base_v1, label="BLUE")
        self.ota.promote_label("BLUE")
        self.known_non_revoked: list[str] = [h1]
        self.all_hashes: list[str] = [h1]

    @rule(target=sessions)
    def pin(self) -> str:
        rec = self.ota.pin_session()
        return rec.bundle_hash

    @rule(bundle_hash=sessions)
    def release(self, bundle_hash: str) -> None:
        self.ota.release_session(bundle_hash)

    @rule()
    def stage_and_promote_next(self) -> None:
        self._counter += 1
        payload = copy.deepcopy(self._base_v2 if self._counter % 2 else self._base_v1)
        payload["bundle_version"] = f"2.0.{self._counter}"
        next_label = "GREEN" if self.ota.active_label == "BLUE" else "BLUE"
        b_hash = self.ota.stage_bundle(payload, label=next_label)
        self.ota.promote_label(next_label)
        if b_hash not in self.known_non_revoked:
            self.known_non_revoked.append(b_hash)
        if b_hash not in self.all_hashes:
            self.all_hashes.append(b_hash)

    @rule()
    def rollback_previous(self) -> None:
        curr = self.ota.active_bundle_hash()
        candidates = [
            h
            for h in self.known_non_revoked
            if h != curr and self.ota.bundles[h].lifecycle != BundleLifecycle.REVOKED
        ]
        if not candidates:
            return
        target = candidates[0]
        self.ota.rollback_to_bundle(target, revoke_current=True)
        if curr in self.known_non_revoked:
            self.known_non_revoked.remove(curr)

    @invariant()
    def check_registry_invariants(self) -> None:
        active_hash = self.ota.active_bundle_hash()
        assert active_hash is not None
        active_rec = self.ota.active_bundle()
        assert active_rec.bundle_hash == active_hash
        assert active_rec.lifecycle == BundleLifecycle.ACTIVE

        for b_hash, rec in self.ota.bundles.items():
            assert rec.active_session_refcount >= 0
            pinned, fallback = self.ota.resolve_session_bundles(b_hash)
            assert pinned.bundle_hash == b_hash
            if rec.lifecycle == BundleLifecycle.REVOKED:
                assert fallback is not None
                assert fallback.lifecycle != BundleLifecycle.REVOKED
            else:
                assert fallback is None


TestOTALifecycleStateMachine = OTALifecycleMachine.TestCase
TestOTALifecycleStateMachine.settings = settings(max_examples=30, stateful_step_count=20)
