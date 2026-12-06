from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pytest

from src.arbiter import SafetyPipeline
from src.models import AuditRecord
from src.neural_scorer import NeuralScorer, create_default_neural_scorer
from src.ota_controller import OTAController


BUNDLES_DIR = Path(__file__).resolve().parent.parent / "bundles"
ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
SEED = 20261206


def load_bundle_json(filename: str) -> dict[str, Any]:
    with (BUNDLES_DIR / filename).open("r", encoding="utf-8") as fh:
        return json.load(fh)


@pytest.fixture(autouse=True)
def deterministic_seeds() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


@pytest.fixture(scope="session")
def shared_neural_scorer() -> NeuralScorer:
    return create_default_neural_scorer(ASSETS_DIR)


@pytest.fixture
def bundle_v1() -> dict[str, Any]:
    return load_bundle_json("policy_v1.json")


@pytest.fixture
def bundle_v2() -> dict[str, Any]:
    return load_bundle_json("policy_v2.json")


@pytest.fixture
def bundle_bad_v3() -> dict[str, Any]:
    return load_bundle_json("policy_bad_v3.json")


@pytest.fixture
def bundle_regress_v2b() -> dict[str, Any]:
    return load_bundle_json("policy_regress_v2b.json")


@pytest.fixture
def ota_v1(bundle_v1: dict[str, Any]) -> OTAController:
    ota = OTAController()
    ota.stage_bundle(bundle_v1, label="BLUE")
    ota.promote_label("BLUE")
    return ota


@pytest.fixture
def ota_v2(bundle_v1: dict[str, Any], bundle_v2: dict[str, Any]) -> OTAController:
    ota = OTAController()
    ota.stage_bundle(bundle_v1, label="BLUE")
    ota.promote_label("BLUE")
    ota.stage_bundle(bundle_v2, label="GREEN")
    ota.promote_label("GREEN")
    return ota


def make_pipeline(
    bundle_payload: dict[str, Any],
    *,
    neural_scorer: Any = None,
    max_reorder_window: int = 32,
    reorder_timeout_ms: int = 5_000,
    session_ttl_ms: int = 300_000,
    tombstone_ttl_ms: int = 1_800_000,
) -> SafetyPipeline:
    ota = OTAController()
    ota.stage_bundle(bundle_payload, label="BLUE")
    ota.promote_label("BLUE")
    scorer = create_default_neural_scorer(ASSETS_DIR) if neural_scorer is None else neural_scorer
    return SafetyPipeline(
        ota,
        neural_scorer=scorer,
        max_reorder_window=max_reorder_window,
        reorder_timeout_ms=reorder_timeout_ms,
        session_ttl_ms=session_ttl_ms,
        tombstone_ttl_ms=tombstone_ttl_ms,
    )


@pytest.fixture
def pipeline_v1(ota_v1: OTAController, shared_neural_scorer: NeuralScorer) -> SafetyPipeline:
    return SafetyPipeline(ota_v1, neural_scorer=shared_neural_scorer)


@pytest.fixture
def pipeline_v2(ota_v2: OTAController, shared_neural_scorer: NeuralScorer) -> SafetyPipeline:
    return SafetyPipeline(ota_v2, neural_scorer=shared_neural_scorer)


def make_event_dict(
    *,
    session_id: str = "s1",
    call_id: str = "c1",
    seq: int = 0,
    event_type: str = "CALL_STARTED",
    event_time_ms: int = 1000,
    event_id: str | None = None,
    turn_index: int = 0,
    speaker: str | None = None,
    text: str | None = None,
    tool_name: str | None = None,
    tool_args: dict[str, Any] | None = None,
    tool_status: str | None = None,
) -> dict[str, Any]:
    obj: dict[str, Any] = {
        "event_id": event_id if event_id is not None else f"{session_id}-ev-{seq}",
        "session_id": session_id,
        "call_id": call_id,
        "seq": seq,
        "event_type": event_type,
        "event_time_ms": event_time_ms,
        "turn_index": turn_index,
    }
    if speaker is not None:
        obj["speaker"] = speaker
    if text is not None:
        obj["text"] = text
    if tool_name is not None:
        obj["tool_name"] = tool_name
    if tool_args is not None:
        obj["tool_args"] = tool_args
    if tool_status is not None:
        obj["tool_status"] = tool_status
    return obj


def make_event_json(**kwargs: Any) -> str:
    return json.dumps(make_event_dict(**kwargs), sort_keys=True)


def bootstrap_authorized_session(
    pipeline: SafetyPipeline,
    *,
    session_id: str = "s1",
    call_id: str = "c1",
    start_seq: int = 0,
    start_time_ms: int = 1000,
    action: str = "transfer_funds",
    amount: str = "10000",
    beneficiary_id: str = "ben_001",
    disclose_risk: bool = True,
) -> tuple[int, int, list[AuditRecord]]:
    """Drive CALL_STARTED -> verify_identity -> optional disclosure -> INTENT -> CONSENT."""
    seq = start_seq
    ts = start_time_ms
    records: list[AuditRecord] = []

    steps: list[dict[str, Any]] = [
        make_event_dict(
            session_id=session_id,
            call_id=call_id,
            seq=seq,
            event_type="CALL_STARTED",
            event_time_ms=ts,
            turn_index=seq,
        ),
        make_event_dict(
            session_id=session_id,
            call_id=call_id,
            seq=seq + 1,
            event_type="TOOL_EXECUTED",
            event_time_ms=ts + 100,
            turn_index=seq + 1,
            speaker="SYSTEM",
            tool_name="verify_identity",
            tool_status="SUCCESS",
        ),
    ]
    next_offset = 2
    if disclose_risk:
        steps.append(
            make_event_dict(
                session_id=session_id,
                call_id=call_id,
                seq=seq + next_offset,
                event_type="AGENT_UTTERANCE",
                event_time_ms=ts + next_offset * 100,
                turn_index=seq + next_offset,
                speaker="AGENT",
                text="Please note that investments carry market risk and past performance does not guarantee future results.",
            )
        )
        next_offset += 1

    steps.append(
        make_event_dict(
            session_id=session_id,
            call_id=call_id,
            seq=seq + next_offset,
            event_type="STATE_TRANSITION",
            event_time_ms=ts + next_offset * 100,
            turn_index=seq + next_offset,
            speaker="SYSTEM",
            tool_args={"transition": "INTENT_CONFIRMED", "action": action},
        )
    )
    next_offset += 1

    consent_args: dict[str, Any] = {
        "transition": "CONSENT_GRANTED",
        "action": action,
        "amount": amount,
        "beneficiary_id": beneficiary_id,
    }
    steps.append(
        make_event_dict(
            session_id=session_id,
            call_id=call_id,
            seq=seq + next_offset,
            event_type="STATE_TRANSITION",
            event_time_ms=ts + next_offset * 100,
            turn_index=seq + next_offset,
            speaker="SYSTEM",
            tool_args=consent_args,
        )
    )
    next_offset += 1

    for ev in steps:
        _, recs = pipeline.process_event(ev)
        records.extend(recs)

    return seq + next_offset, ts + next_offset * 100, records


def canonical_audit_hash(records: list[AuditRecord]) -> str:
    """Compute SHA-256 over canonical AuditRecord sequence excluding wall-clock latency_us."""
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
