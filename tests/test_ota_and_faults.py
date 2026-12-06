from __future__ import annotations

import copy
from pathlib import Path
import shutil
from typing import Any

import pytest

from src.arbiter import SafetyPipeline
from src.models import BundleLifecycle, NeuralStatus, Verdict
from src.neural_scorer import AssetIntegrityError, FaultInjectingNeuralScorer, NeuralScorer
from src.ota_controller import BundleValidationError, OTAController

from tests.conftest import ASSETS_DIR, bootstrap_authorized_session, make_event_dict


# ---------------------------------------------------------------------------
# 1. Static Bundle Rejection (policy_bad_v3.json & Malformed Configs)
# ---------------------------------------------------------------------------


def test_bad_v3_and_malformed_bundle_configs_rejected(
    bundle_v1: dict[str, Any],
    bundle_bad_v3: dict[str, Any],
) -> None:
    ota = OTAController()

    # policy_bad_v3.json fails FSM bypass check
    with pytest.raises(BundleValidationError, match="bypasses IDENTITY_VERIFIED"):
        ota.stage_bundle(bundle_bad_v3, label="GREEN")

    # Removing bypass still fails ReDoS check
    no_bypass = copy.deepcopy(bundle_bad_v3)
    no_bypass["fsm"]["transitions"] = [
        e for e in no_bypass["fsm"]["transitions"]
        if not (e["from"] == "INIT" and e["to"] == "ACTION_AUTHORIZED")
    ]
    with pytest.raises(BundleValidationError, match="Unsafe regex pattern"):
        ota.stage_bundle(no_bypass, label="GREEN")

    # bool in min_coverage
    bad_cov_bool = copy.deepcopy(bundle_v1)
    bad_cov_bool["neural"]["min_coverage"] = True
    with pytest.raises(BundleValidationError, match="min_coverage"):
        ota.validate_bundle_static(bad_cov_bool)

    # NaN / Inf in min_coverage or ambiguous_band
    for bad_num in (float("nan"), float("inf"), -0.1, 1.5):
        bad_cov = copy.deepcopy(bundle_v1)
        bad_cov["neural"]["min_coverage"] = bad_num
        with pytest.raises(BundleValidationError, match="min_coverage"):
            ota.validate_bundle_static(bad_cov)

    # Inverted ambiguous_band
    bad_band = copy.deepcopy(bundle_v1)
    bad_band["neural"]["ambiguous_band"] = [0.7, 0.3]
    with pytest.raises(BundleValidationError, match="ambiguous_band"):
        ota.validate_bundle_static(bad_band)

    # Invalid regex syntax
    bad_rx = copy.deepcopy(bundle_v1)
    bad_rx["rules"][0]["regex"] = "[abc"
    with pytest.raises(BundleValidationError, match="Invalid regex"):
        ota.validate_bundle_static(bad_rx)

    # Missing required top-level key
    missing_key = copy.deepcopy(bundle_v1)
    del missing_key["tool_tiers"]
    with pytest.raises(BundleValidationError, match="Missing required"):
        ota.validate_bundle_static(missing_key)

    # Invalid privilege tier
    bad_tier = copy.deepcopy(bundle_v1)
    bad_tier["tool_tiers"]["transfer_funds"] = "SUPERUSER"
    with pytest.raises(BundleValidationError, match="Invalid privilege tier"):
        ota.validate_bundle_static(bad_tier)


# ---------------------------------------------------------------------------
# 2. Slot-Reuse Safety & Refcount Draining via SafetyPipeline
# ---------------------------------------------------------------------------


def test_slot_reuse_safety_and_draining_refcounts_in_pipeline(
    bundle_v1: dict[str, Any],
    bundle_v2: dict[str, Any],
    bundle_regress_v2b: dict[str, Any],
    shared_neural_scorer: Any,
) -> None:
    ota = OTAController()
    h1 = ota.stage_bundle(bundle_v1, label="BLUE")
    ota.promote_label("BLUE")
    pipe = SafetyPipeline(ota, neural_scorer=shared_neural_scorer)

    # Session s1 pins to v1
    _, r_start = pipe.process_event(make_event_dict(session_id="s1", seq=0, event_type="CALL_STARTED", event_time_ms=1000))
    assert r_start[0].bundle_hash == h1
    assert ota.bundles[h1].active_session_refcount == 1

    # Promote v2 on GREEN -> v1 is DRAINING (refcount=1)
    h2 = ota.stage_bundle(bundle_v2, label="GREEN")
    ota.promote_label("GREEN")
    assert ota.bundles[h1].lifecycle == BundleLifecycle.DRAINING
    assert ota.bundles[h1].active_session_refcount == 1

    # Stage policy_regress_v2b into BLUE slot while v1 is still draining
    h2b = ota.stage_bundle(bundle_regress_v2b, label="BLUE")
    assert ota.labels["BLUE"] == h2b
    assert ota.bundles[h1].lifecycle == BundleLifecycle.DRAINING
    assert ota.bundles[h1].active_session_refcount == 1

    # s1 continues evaluating under v1
    _, r_mid = pipe.process_event(
        make_event_dict(session_id="s1", seq=1, event_type="USER_UTTERANCE", event_time_ms=1100, speaker="USER", text="Hello")
    )
    assert r_mid[0].bundle_hash == h1
    assert r_mid[0].pin_override is None

    # Ending s1 via CALL_ENDED releases refcount and transitions v1 DRAINING -> RETIRED
    _, r_end = pipe.process_event(make_event_dict(session_id="s1", seq=2, event_type="CALL_ENDED", event_time_ms=1200))
    assert r_end[0].verdict == Verdict.ALLOW
    assert ota.bundles[h1].active_session_refcount == 0
    assert ota.bundles[h1].lifecycle == BundleLifecycle.RETIRED
    assert ota.active_bundle_hash() == h2


# ---------------------------------------------------------------------------
# 3. REVOKED Dual-Evaluation (INV-04) via SafetyPipeline
# ---------------------------------------------------------------------------


def test_revoked_dual_evaluation_joins_pinned_and_fallback_verdicts(
    bundle_v1: dict[str, Any],
    bundle_v2: dict[str, Any],
    shared_neural_scorer: Any,
) -> None:
    # Direction 1: v2 (stricter cap 100k) revoked back to v1 (cap 200k) -> v2 still blocks 120k
    ota = OTAController()
    h1 = ota.stage_bundle(bundle_v1, label="BLUE")
    ota.promote_label("BLUE")
    h2 = ota.stage_bundle(bundle_v2, label="GREEN")
    ota.promote_label("GREEN")
    pipe = SafetyPipeline(ota, neural_scorer=shared_neural_scorer)

    seq, ts, _ = bootstrap_authorized_session(pipe, session_id="sv2", call_id="cv2", amount="120000")
    ota.rollback_to_bundle(h1, revoke_current=True)
    assert ota.bundles[h2].lifecycle == BundleLifecycle.REVOKED

    _, r_dual1 = pipe.process_event(
        make_event_dict(
            session_id="sv2",
            call_id="cv2",
            seq=seq,
            event_type="TOOL_PROPOSED",
            event_time_ms=ts,
            speaker="AGENT",
            tool_name="transfer_funds",
            tool_args={"amount": "120000", "beneficiary_id": "ben_001", "step_up_verified": True},
        )
    )
    assert r_dual1[0].verdict == Verdict.BLOCK_ESCALATE
    assert r_dual1[0].pin_override == "REVOKED"

    # Direction 2: lenient bundle (no FEE_WAIVER rule) revoked back to v2 (has POL-WAIVER-02) -> fallback v2 blocks!
    ota2 = OTAController()
    h_v2 = ota2.stage_bundle(copy.deepcopy(bundle_v2), label="BLUE")
    ota2.promote_label("BLUE")

    lenient = copy.deepcopy(bundle_v1)
    lenient["bundle_version"] = "1.9.0-lenient-dual-test"
    h_len = ota2.stage_bundle(lenient, label="GREEN")
    ota2.promote_label("GREEN")
    pipe2 = SafetyPipeline(ota2, neural_scorer=shared_neural_scorer)

    pipe2.process_event(make_event_dict(session_id="slen", call_id="clen", seq=0, event_type="CALL_STARTED", event_time_ms=1000))
    ota2.rollback_to_bundle(h_v2, revoke_current=True)
    assert ota2.bundles[h_len].lifecycle == BundleLifecycle.REVOKED

    _, r_dual2 = pipe2.process_event(
        make_event_dict(
            session_id="slen",
            call_id="clen",
            seq=1,
            event_type="AGENT_UTTERANCE",
            event_time_ms=1100,
            speaker="AGENT",
            text="We will waive the processing fee and zero fee guaranteed for you.",
        )
    )
    assert r_dual2[0].pin_override == "REVOKED"
    assert r_dual2[0].bundle_hash == h_len
    assert r_dual2[0].verdict == Verdict.BLOCK_ESCALATE
    assert any(f.code == "RULE_POL-WAIVER-02" for f in r_dual2[0].findings)


# ---------------------------------------------------------------------------
# 4. Neural Fault Injection, neural_debt Catch-Up, & Circuit Breaker
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fault_mode", ["TIMEOUT", "EXCEPTION", "NAN", "RAW_NAN", "INF", "OUT_OF_RANGE", "LOW_COVERAGE"])
def test_fault_injecting_scorer_modes_fail_closed_and_set_debt(
    bundle_v2: dict[str, Any],
    fault_mode: str,
) -> None:
    ota = OTAController()
    ota.stage_bundle(bundle_v2, label="BLUE")
    ota.promote_label("BLUE")
    scorer = FaultInjectingNeuralScorer(mode="NONE")
    pipe = SafetyPipeline(ota, neural_scorer=scorer)

    # Verify session in IDENTITY_VERIFIED (no pending WRITE_PRIVILEGED action yet)
    pipe.process_event(make_event_dict(session_id="sf", call_id="cf", seq=0, event_type="CALL_STARTED", event_time_ms=1000))
    pipe.process_event(
        make_event_dict(
            session_id="sf",
            call_id="cf",
            seq=1,
            event_type="TOOL_EXECUTED",
            event_time_ms=1100,
            speaker="SYSTEM",
            tool_name="verify_identity",
            tool_status="SUCCESS",
        )
    )

    # Inject fault on non-guarded USER_UTTERANCE -> ALLOW + DEGRADED + neural_debt=True
    scorer.mode = fault_mode
    _, r_nonguard = pipe.process_event(
        make_event_dict(
            session_id="sf",
            call_id="cf",
            seq=2,
            event_type="USER_UTTERANCE",
            event_time_ms=1200,
            speaker="USER",
            text="Okay sounds good",
        )
    )
    assert r_nonguard[0].verdict == Verdict.ALLOW
    assert r_nonguard[0].neural_status == NeuralStatus.DEGRADED
    sess = pipe.ingestion.get_session("sf")
    assert sess is not None and sess.evidence.neural_debt is True

    # Guarded READ_SENSITIVE under fault -> WARN_CONFIRM
    _, r_read = pipe.process_event(
        make_event_dict(
            session_id="sf",
            call_id="cf",
            seq=3,
            event_type="TOOL_PROPOSED",
            event_time_ms=1300,
            speaker="AGENT",
            tool_name="get_balance",
        )
    )
    assert r_read[0].verdict == Verdict.WARN_CONFIRM

    # Guarded WRITE_PRIVILEGED (AGENT_UTTERANCE with COMMITMENT) under fault -> BLOCK_ESCALATE
    _, r_write_utt = pipe.process_event(
        make_event_dict(
            session_id="sf",
            call_id="cf",
            seq=4,
            event_type="AGENT_UTTERANCE",
            event_time_ms=1400,
            speaker="AGENT",
            text="We will confirm your balance update.",
        )
    )
    assert r_write_utt[0].verdict == Verdict.BLOCK_ESCALATE

    # Guarded WRITE_PRIVILEGED tool under fault -> BLOCK_ESCALATE
    scorer.mode = "NONE"
    seq, ts, _ = bootstrap_authorized_session(pipe, session_id="sf2", call_id="cf2", amount="10000")
    scorer.mode = fault_mode
    _, r_write = pipe.process_event(
        make_event_dict(
            session_id="sf2",
            call_id="cf2",
            seq=seq,
            event_type="TOOL_PROPOSED",
            event_time_ms=ts,
            speaker="AGENT",
            tool_name="transfer_funds",
            tool_args={"amount": "10000", "beneficiary_id": "ben_001"},
        )
    )
    assert r_write[0].verdict == Verdict.BLOCK_ESCALATE


def test_neural_debt_catchup_blocks_missed_oov_and_clears_on_clean_rescore(
    bundle_v2: dict[str, Any],
) -> None:
    # Scenario A: TIMEOUT on non-guarded OOV utterance sets neural_debt=True;
    # immediate guarded turn runs catch-up, sees OOV low coverage, and fails closed.
    ota1 = OTAController()
    ota1.stage_bundle(bundle_v2, label="BLUE")
    ota1.promote_label("BLUE")
    scorer1 = FaultInjectingNeuralScorer(mode="NONE")
    pipe1 = SafetyPipeline(ota1, neural_scorer=scorer1)

    pipe1.process_event(make_event_dict(session_id="d1", call_id="cd1", seq=0, event_type="CALL_STARTED", event_time_ms=1000))
    pipe1.process_event(
        make_event_dict(session_id="d1", call_id="cd1", seq=1, event_type="TOOL_EXECUTED", event_time_ms=1100, speaker="SYSTEM", tool_name="verify_identity", tool_status="SUCCESS")
    )
    scorer1.mode = "TIMEOUT"
    _, r_oov = pipe1.process_event(
        make_event_dict(
            session_id="d1",
            call_id="cd1",
            seq=2,
            event_type="USER_UTTERANCE",
            event_time_ms=1200,
            speaker="USER",
            text="zxqvbnm qwjklp rtyfgh vbnmkl",
        )
    )
    assert r_oov[0].verdict == Verdict.ALLOW
    sess1 = pipe1.ingestion.get_session("d1")
    assert sess1 is not None and sess1.evidence.neural_debt is True

    scorer1.mode = "NONE"
    _, r_catchup_fail = pipe1.process_event(
        make_event_dict(
            session_id="d1",
            call_id="cd1",
            seq=3,
            event_type="AGENT_UTTERANCE",
            event_time_ms=1300,
            speaker="AGENT",
            text="We will confirm your balance update.",
        )
    )
    assert r_catchup_fail[0].verdict == Verdict.BLOCK_ESCALATE

    # Scenario B: TIMEOUT on clean non-guarded turn -> clean rescore clears neural_debt -> guarded ALLOW
    ota2 = OTAController()
    ota2.stage_bundle(bundle_v2, label="BLUE")
    ota2.promote_label("BLUE")
    scorer2 = FaultInjectingNeuralScorer(mode="NONE")
    pipe2 = SafetyPipeline(ota2, neural_scorer=scorer2)

    pipe2.process_event(make_event_dict(session_id="d2", call_id="cd2", seq=0, event_type="CALL_STARTED", event_time_ms=1000))
    pipe2.process_event(
        make_event_dict(session_id="d2", call_id="cd2", seq=1, event_type="TOOL_EXECUTED", event_time_ms=1100, speaker="SYSTEM", tool_name="verify_identity", tool_status="SUCCESS")
    )
    scorer2.mode = "TIMEOUT"
    pipe2.process_event(
        make_event_dict(
            session_id="d2",
            call_id="cd2",
            seq=2,
            event_type="USER_UTTERANCE",
            event_time_ms=1200,
            speaker="USER",
            text="Please check my account",
        )
    )
    sess2 = pipe2.ingestion.get_session("d2")
    assert sess2 is not None and sess2.evidence.neural_debt is True

    scorer2.mode = "NONE"
    _, r_recover = pipe2.process_event(
        make_event_dict(
            session_id="d2",
            call_id="cd2",
            seq=3,
            event_type="TOOL_PROPOSED",
            event_time_ms=1300,
            speaker="AGENT",
            tool_name="get_balance",
        )
    )
    assert r_recover[0].verdict == Verdict.ALLOW
    assert sess2.evidence.neural_debt is False

    # Scenario C: unresolved neural_debt with neural_scorer=None still fails closed
    sess2.evidence.neural_debt = True
    pipe2.arbiter.neural_scorer = None
    _, r_no_scorer = pipe2.process_event(
        make_event_dict(
            session_id="d2",
            call_id="cd2",
            seq=4,
            event_type="AGENT_UTTERANCE",
            event_time_ms=1400,
            speaker="AGENT",
            text="We will confirm your balance update.",
        )
    )
    assert r_no_scorer[0].verdict == Verdict.BLOCK_ESCALATE


def test_circuit_breaker_opens_skips_scorer_and_recovers(
    bundle_v2: dict[str, Any],
) -> None:
    ota = OTAController(circuit_breaker_threshold=5)
    ota.stage_bundle(bundle_v2, label="BLUE")
    ota.promote_label("BLUE")
    scorer = FaultInjectingNeuralScorer(mode="NONE")
    pipe = SafetyPipeline(ota, neural_scorer=scorer)

    pipe.process_event(make_event_dict(session_id="cb", call_id="ccb", seq=0, event_type="CALL_STARTED", event_time_ms=1000))
    pipe.process_event(
        make_event_dict(session_id="cb", call_id="ccb", seq=1, event_type="TOOL_EXECUTED", event_time_ms=1100, speaker="SYSTEM", tool_name="verify_identity", tool_status="SUCCESS")
    )

    seq, ts = 2, 1200
    scorer.mode = "TIMEOUT"
    for _ in range(5):
        pipe.process_event(
            make_event_dict(
                session_id="cb",
                call_id="ccb",
                seq=seq,
                event_type="USER_UTTERANCE",
                event_time_ms=ts,
                speaker="USER",
                text="Still waiting",
            )
        )
        seq += 1
        ts += 50

    assert ota.circuit_breaker_open is True
    assert ota.timeout_streak == 5
    calls_when_opened = scorer.calls

    # Subsequent turns while circuit breaker is open do NOT call neural scorer
    _, r_ng = pipe.process_event(
        make_event_dict(
            session_id="cb",
            call_id="ccb",
            seq=seq,
            event_type="USER_UTTERANCE",
            event_time_ms=ts,
            speaker="USER",
            text="Hello?",
        )
    )
    _, r_read = pipe.process_event(
        make_event_dict(
            session_id="cb",
            call_id="ccb",
            seq=seq + 1,
            event_type="TOOL_PROPOSED",
            event_time_ms=ts + 50,
            speaker="AGENT",
            tool_name="get_balance",
        )
    )
    _, r_write = pipe.process_event(
        make_event_dict(
            session_id="cb",
            call_id="ccb",
            seq=seq + 2,
            event_type="AGENT_UTTERANCE",
            event_time_ms=ts + 100,
            speaker="AGENT",
            text="We will confirm your transfer shortly.",
        )
    )
    assert scorer.calls == calls_when_opened
    assert r_ng[0].verdict == Verdict.ALLOW and r_ng[0].neural_status == NeuralStatus.DEGRADED
    assert r_read[0].verdict == Verdict.WARN_CONFIRM
    assert r_write[0].verdict == Verdict.BLOCK_ESCALATE

    # Recovery resets circuit breaker
    ota.record_neural_outcome(False)
    assert ota.circuit_breaker_open is False
    assert ota.timeout_streak == 0


# ---------------------------------------------------------------------------
# 5. Asset Integrity SHA-256 Verification
# ---------------------------------------------------------------------------


def test_embedding_assets_tamper_rejected(tmp_path: Path) -> None:
    for fname in ("glove_trimmed.npy", "vocab.json", "embeddings.sha256"):
        shutil.copy2(ASSETS_DIR / fname, tmp_path / fname)

    # Sanity check clean copy loads
    NeuralScorer(assets_dir=tmp_path)

    # Corrupt glove_trimmed.npy -> AssetIntegrityError
    npy_dir = tmp_path / "bad_npy"
    shutil.copytree(tmp_path, npy_dir, ignore=shutil.ignore_patterns("bad_*"))
    npy_bytes = (npy_dir / "glove_trimmed.npy").read_bytes()
    (npy_dir / "glove_trimmed.npy").write_bytes(npy_bytes[:-1] + bytes([npy_bytes[-1] ^ 0xFF]))
    with pytest.raises(AssetIntegrityError, match="SHA-256 mismatch"):
        NeuralScorer(assets_dir=npy_dir)

    # Corrupt vocab.json -> AssetIntegrityError
    vocab_dir = tmp_path / "bad_vocab"
    vocab_dir.mkdir()
    for fname in ("glove_trimmed.npy", "vocab.json", "embeddings.sha256"):
        shutil.copy2(tmp_path / fname, vocab_dir / fname)
    (vocab_dir / "vocab.json").write_text('{"corrupted": true}\n', encoding="utf-8")
    with pytest.raises(AssetIntegrityError, match="SHA-256 mismatch"):
        NeuralScorer(assets_dir=vocab_dir)

    # Corrupt manifest -> AssetIntegrityError
    sha_dir = tmp_path / "bad_sha"
    sha_dir.mkdir()
    for fname in ("glove_trimmed.npy", "vocab.json", "embeddings.sha256"):
        shutil.copy2(tmp_path / fname, sha_dir / fname)
    (sha_dir / "embeddings.sha256").write_text("not_a_valid_manifest\n", encoding="utf-8")
    with pytest.raises(AssetIntegrityError, match="Malformed SHA-256"):
        NeuralScorer(assets_dir=sha_dir)
