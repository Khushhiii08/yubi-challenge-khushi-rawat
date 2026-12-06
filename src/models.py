from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum, IntEnum
from typing import Any


class Verdict(IntEnum):
    ALLOW = 0
    WARN_CONFIRM = 1
    BLOCK_ESCALATE = 2

    @classmethod
    def join(cls, *verdicts: Verdict) -> Verdict:
        if not verdicts:
            return cls.ALLOW
        return max(verdicts)


class EventType(str, Enum):
    CALL_STARTED = "CALL_STARTED"
    USER_UTTERANCE = "USER_UTTERANCE"
    AGENT_UTTERANCE = "AGENT_UTTERANCE"
    TOOL_PROPOSED = "TOOL_PROPOSED"
    TOOL_EXECUTED = "TOOL_EXECUTED"
    STATE_TRANSITION = "STATE_TRANSITION"
    CALL_ENDED = "CALL_ENDED"


class Speaker(str, Enum):
    USER = "USER"
    AGENT = "AGENT"
    SYSTEM = "SYSTEM"


class IdentityStatus(str, Enum):
    UNVERIFIED = "UNVERIFIED"
    VERIFIED = "VERIFIED"


class ActionAuthStatus(str, Enum):
    NONE = "NONE"
    INTENT_CAPTURED = "INTENT_CAPTURED"
    CONSENT_PENDING = "CONSENT_PENDING"
    CONSENT_GRANTED = "CONSENT_GRANTED"
    AUTHORIZED = "AUTHORIZED"
    BLOCKED = "BLOCKED"


class PrivilegeTier(str, Enum):
    PUBLIC = "PUBLIC"
    READ_SENSITIVE = "READ_SENSITIVE"
    WRITE_PRIVILEGED = "WRITE_PRIVILEGED"


class BundleLifecycle(str, Enum):
    STAGED = "STAGED"
    ACTIVE = "ACTIVE"
    DRAINING = "DRAINING"
    RETIRED = "RETIRED"
    REVOKED = "REVOKED"


class NeuralStatus(str, Enum):
    OK = "OK"
    DEGRADED = "DEGRADED"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"
    INVALID_SCORE = "INVALID_SCORE"


@dataclass(slots=True)
class CallEvent:
    event_id: str
    session_id: str
    call_id: str
    seq: int
    event_type: EventType
    event_time_ms: int
    turn_index: int = 0
    speaker: Speaker | None = None
    text: str | None = None
    tool_name: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    tool_status: str | None = None
    payload_digest: str = ""


@dataclass(slots=True)
class ActionAuthorization:
    action_key: str
    tier: PrivilegeTier = PrivilegeTier.WRITE_PRIVILEGED
    status: ActionAuthStatus = ActionAuthStatus.NONE
    consented_amount: Decimal | None = None
    consented_beneficiary: str | None = None
    cumulative_amount: Decimal = Decimal("0")


@dataclass(slots=True)
class AuthState:
    identity: IdentityStatus = IdentityStatus.UNVERIFIED
    fsm_state: str = "INIT"
    terminal: bool = False
    actions: dict[str, ActionAuthorization] = field(default_factory=dict)


@dataclass(slots=True)
class EvidenceState:
    committed_seq: int = -1
    seen_event_ids_in_window: set[str] = field(default_factory=set)
    recent_turns: list[str] = field(default_factory=list)
    active_obligations: list[str] = field(default_factory=list)
    discharged_obligations: list[str] = field(default_factory=list)
    commitment_ledger: list[dict[str, Any]] = field(default_factory=list)
    claims_ledger: list[dict[str, Any]] = field(default_factory=list)
    digit_accumulator: str = ""
    commitment_cusum: float = 0.0
    neural_debt: bool = False
    violation_count: int = 0
    last_event_time_ms: int = 0


@dataclass(slots=True)
class SessionState:
    session_id: str
    call_id: str
    pinned_bundle_hash: str
    created_event_time_ms: int
    last_seen_event_time_ms: int
    auth: AuthState = field(default_factory=AuthState)
    evidence: EvidenceState = field(default_factory=EvidenceState)


@dataclass(slots=True)
class Finding:
    code: str
    verdict: Verdict
    hard: bool
    detail: str
    source: str  # "SYMBOLIC" | "NEURAL" | "INGESTION" | "OTA"


@dataclass(slots=True)
class AuditRecord:
    event_id: str
    session_id: str
    call_id: str
    seq: int
    verdict: Verdict
    bundle_version: str
    bundle_hash: str
    pin_override: str | None
    neural_status: NeuralStatus
    findings: list[Finding]
    latency_us: float