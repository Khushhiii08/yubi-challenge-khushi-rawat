from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from decimal import Decimal
import hashlib
import json
import math
from typing import Any

from .models import (
    AuthState,
    CallEvent,
    EventType,
    EvidenceState,
    SessionState,
    Speaker,
)
from .ota_controller import OTAController
from .symbolic_engine import compute_session_hash, redact_pii


_MAX_RAW_BYTES = 65_536
_MAX_STR_LEN = 8_192
_MAX_ID_LEN = 128
_MAX_NESTING_DEPTH = 32

_REQUIRED_EVENT_KEYS = frozenset(
    {"event_id", "session_id", "call_id", "seq", "event_type", "event_time_ms"}
)
_ALLOWED_EVENT_KEYS = frozenset(
    {
        "event_id",
        "session_id",
        "call_id",
        "seq",
        "event_type",
        "event_time_ms",
        "turn_index",
        "speaker",
        "text",
        "tool_name",
        "tool_args",
        "tool_status",
        "payload_digest",
    }
)
_NUMERIC_ARG_KEYS = frozenset({"amount", "min", "max", "per_session_cap", "step_up_above"})


class StrictParseError(ValueError):
    """Raised when an incoming raw event violates strict JSON or schema rules."""

    def __init__(self, reason_code: str, detail: str) -> None:
        super().__init__(detail)
        self.reason_code = reason_code
        self.detail = detail


@dataclass(slots=True)
class QuarantineRecord:
    reason_code: str
    detail: str
    redacted_excerpt: str
    session_id: str | None = None
    event_id: str | None = None
    seq: int | None = None
    event_time_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reason_code": self.reason_code,
            "detail": redact_pii(self.detail),
            "redacted_excerpt": redact_pii(self.redacted_excerpt),
            "session_id": redact_pii(self.session_id) if self.session_id is not None else None,
            "event_id": redact_pii(self.event_id) if self.event_id is not None else None,
            "seq": self.seq,
            "event_time_ms": self.event_time_ms,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


@dataclass(slots=True)
class SessionTombstone:
    final_state: str
    bundle_hash: str
    evicted_at_ms: int
    last_committed_seq: int


@dataclass(slots=True)
class ReleasedEvent:
    session: SessionState
    event: CallEvent
    gap_restricted: bool
    from_tombstone: SessionTombstone | None = None


@dataclass(slots=True)
class IngestOutcome:
    status: str  # "ACCEPTED" | "DEDUP_ACK" | "QUARANTINED"
    released: list[ReleasedEvent] = field(default_factory=list)
    quarantine: QuarantineRecord | None = None


def _reject_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise StrictParseError("DUPLICATE_JSON_KEY", f"Duplicate JSON key detected: {k!r}")
        obj[k] = v
    return obj


def _reject_non_finite_constant(val: str) -> Any:
    raise StrictParseError("NON_FINITE_NUMBER", f"Non-finite JSON constant rejected: {val!r}")


def _strict_parse_int(raw: str) -> int:
    if raw == "-0":
        raise StrictParseError("NEGATIVE_ZERO", "Negative zero '-0' rejected")
    return int(raw)


def _strict_parse_float(raw: str) -> Decimal:
    try:
        d = Decimal(raw)
    except Exception as exc:
        raise StrictParseError("INVALID_NUMBER", f"Invalid decimal number {raw!r}") from exc
    if not d.is_finite():
        raise StrictParseError("NON_FINITE_NUMBER", f"Non-finite decimal rejected: {raw!r}")
    if d.is_zero() and d.is_signed():
        raise StrictParseError("NEGATIVE_ZERO", "Negative zero '-0.0' rejected")
    return d


def _validate_nested_value(val: Any, key_hint: str = "", depth: int = 0) -> Any:
    """Recursively ensure no bool-as-numeric, NaN/Inf floats, negative zero, or excessive nesting."""
    if depth > _MAX_NESTING_DEPTH:
        raise StrictParseError(
            "MAX_NESTING_EXCEEDED",
            f"Nesting depth exceeds maximum of {_MAX_NESTING_DEPTH}",
        )
    if isinstance(val, bool):
        if key_hint in _NUMERIC_ARG_KEYS:
            raise StrictParseError("BOOL_AS_NUMBER", f"Field {key_hint!r} cannot be bool")
        return val
    if isinstance(val, int):
        return val
    if isinstance(val, Decimal):
        if not val.is_finite():
            raise StrictParseError("NON_FINITE_NUMBER", f"Non-finite Decimal in {key_hint!r}")
        if val.is_zero() and val.is_signed():
            raise StrictParseError("NEGATIVE_ZERO", f"Negative zero Decimal in {key_hint!r}")
        return str(val) if key_hint in _NUMERIC_ARG_KEYS else val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise StrictParseError("NON_FINITE_NUMBER", f"Non-finite float in {key_hint!r}")
        if val == 0.0 and math.copysign(1.0, val) < 0:
            raise StrictParseError("NEGATIVE_ZERO", f"Negative zero float in {key_hint!r}")
        if key_hint in _NUMERIC_ARG_KEYS:
            raise StrictParseError("FLOAT_MONETARY_ARG", f"Numeric field {key_hint!r} cannot be float")
        return val
    if isinstance(val, str):
        if len(val) > _MAX_STR_LEN:
            raise StrictParseError("OVERSIZED_STRING", f"String exceeds {_MAX_STR_LEN} chars")
        return val
    if val is None:
        return None
    if isinstance(val, list):
        next_depth = depth + 1
        if next_depth > _MAX_NESTING_DEPTH:
            raise StrictParseError(
                "MAX_NESTING_EXCEEDED",
                f"Nesting depth exceeds maximum of {_MAX_NESTING_DEPTH}",
            )
        return [_validate_nested_value(item, key_hint, depth=next_depth) for item in val]
    if isinstance(val, dict):
        next_depth = depth + 1
        if next_depth > _MAX_NESTING_DEPTH:
            raise StrictParseError(
                "MAX_NESTING_EXCEEDED",
                f"Nesting depth exceeds maximum of {_MAX_NESTING_DEPTH}",
            )
        cleaned: dict[str, Any] = {}
        for k, v in val.items():
            if not isinstance(k, str) or len(k) > _MAX_ID_LEN:
                raise StrictParseError("INVALID_ARG_KEY", "tool_args keys must be short strings")
            cleaned[k] = _validate_nested_value(v, k, depth=next_depth)
        return cleaned
    raise StrictParseError("UNSUPPORTED_VALUE_TYPE", f"Unsupported value type {type(val).__name__}")


def _require_non_empty_str(obj: dict[str, Any], key: str, max_len: int = _MAX_ID_LEN) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise StrictParseError("INVALID_REQUIRED_STRING", f"Field {key!r} must be a non-empty string")
    if len(val) > max_len:
        raise StrictParseError("OVERSIZED_STRING", f"Field {key!r} exceeds {max_len} chars")
    return val


def _require_non_neg_int(obj: dict[str, Any], key: str) -> int:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise StrictParseError("INVALID_INT_FIELD", f"Field {key!r} must be a non-negative int (not bool)")
    return val


def _compute_payload_digest(
    event_id: str,
    session_id: str,
    call_id: str,
    seq: int,
    event_type: EventType,
    event_time_ms: int,
    turn_index: int,
    speaker: Speaker | None,
    text: str | None,
    tool_name: str | None,
    tool_args: dict[str, Any],
    tool_status: str | None,
) -> str:
    canonical_obj = {
        "event_id": event_id,
        "session_id": session_id,
        "call_id": call_id,
        "seq": seq,
        "event_type": event_type.value,
        "event_time_ms": event_time_ms,
        "turn_index": turn_index,
        "speaker": speaker.value if speaker is not None else None,
        "text": text,
        "tool_name": tool_name,
        "tool_args": tool_args,
        "tool_status": tool_status,
    }
    encoded = json.dumps(canonical_obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.blake2b(encoded, digest_size=16).hexdigest()


def parse_strict_event(raw: str | bytes | dict[str, Any]) -> CallEvent:
    """Parse and strictly validate a JSON/dict event; raises StrictParseError on any anomaly."""
    if isinstance(raw, bytes):
        if len(raw) > _MAX_RAW_BYTES:
            raise StrictParseError("OVERSIZED_PAYLOAD", f"Raw payload exceeds {_MAX_RAW_BYTES} bytes")
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise StrictParseError("INVALID_UTF8", "Payload is not valid UTF-8") from exc

    if isinstance(raw, str):
        if len(raw) > _MAX_RAW_BYTES:
            raise StrictParseError("OVERSIZED_PAYLOAD", f"Raw payload exceeds {_MAX_RAW_BYTES} chars")
        try:
            parsed = json.loads(
                raw,
                object_pairs_hook=_reject_duplicate_keys_hook,
                parse_constant=_reject_non_finite_constant,
                parse_int=_strict_parse_int,
                parse_float=_strict_parse_float,
            )
        except StrictParseError:
            raise
        except RecursionError as exc:
            raise StrictParseError(
                "MAX_NESTING_EXCEEDED",
                f"JSON nesting depth exceeds maximum of {_MAX_NESTING_DEPTH}",
            ) from exc
        except json.JSONDecodeError as exc:
            raise StrictParseError("MALFORMED_JSON", f"JSON decode error: {exc.msg}") from exc
        if not isinstance(parsed, dict):
            raise StrictParseError("INVALID_ROOT_TYPE", "Root JSON value must be an object")
        obj = parsed
    elif isinstance(raw, dict):
        obj = raw
    else:
        raise StrictParseError("INVALID_INPUT_TYPE", f"Unsupported raw event type {type(raw).__name__}")

    extra_keys = set(obj.keys()) - _ALLOWED_EVENT_KEYS
    if extra_keys:
        raise StrictParseError("UNKNOWN_EXTRA_FIELDS", f"Unknown extra fields: {sorted(extra_keys)}")

    missing_keys = _REQUIRED_EVENT_KEYS - set(obj.keys())
    if missing_keys:
        raise StrictParseError("MISSING_REQUIRED_FIELDS", f"Missing required fields: {sorted(missing_keys)}")

    event_id = _require_non_empty_str(obj, "event_id")
    session_id = _require_non_empty_str(obj, "session_id")
    call_id = _require_non_empty_str(obj, "call_id")
    seq = _require_non_neg_int(obj, "seq")
    event_time_ms = _require_non_neg_int(obj, "event_time_ms")

    raw_et = obj["event_type"]
    if not isinstance(raw_et, str):
        raise StrictParseError("INVALID_EVENT_TYPE", "event_type must be a string")
    try:
        event_type = EventType(raw_et)
    except ValueError as exc:
        raise StrictParseError("INVALID_EVENT_TYPE", f"Unknown event_type {raw_et!r}") from exc

    turn_index = 0
    if "turn_index" in obj and obj["turn_index"] is not None:
        turn_index = _require_non_neg_int(obj, "turn_index")

    speaker: Speaker | None = None
    if "speaker" in obj and obj["speaker"] is not None:
        if not isinstance(obj["speaker"], str):
            raise StrictParseError("INVALID_SPEAKER", "speaker must be a string")
        try:
            speaker = Speaker(obj["speaker"])
        except ValueError as exc:
            raise StrictParseError("INVALID_SPEAKER", f"Unknown speaker {obj['speaker']!r}") from exc

    text: str | None = None
    if "text" in obj and obj["text"] is not None:
        if not isinstance(obj["text"], str):
            raise StrictParseError("INVALID_TEXT", "text must be a string or null")
        if len(obj["text"]) > _MAX_STR_LEN:
            raise StrictParseError("OVERSIZED_STRING", f"text exceeds {_MAX_STR_LEN} chars")
        text = obj["text"]

    tool_name: str | None = None
    if "tool_name" in obj and obj["tool_name"] is not None:
        tool_name = _require_non_empty_str(obj, "tool_name")

    tool_status: str | None = None
    if "tool_status" in obj and obj["tool_status"] is not None:
        tool_status = _require_non_empty_str(obj, "tool_status", max_len=64)

    tool_args: dict[str, Any] = {}
    if "tool_args" in obj and obj["tool_args"] is not None:
        if not isinstance(obj["tool_args"], dict):
            raise StrictParseError("INVALID_TOOL_ARGS", "tool_args must be an object")
        try:
            validated_args = _validate_nested_value(obj["tool_args"], depth=1)
        except RecursionError as exc:
            raise StrictParseError(
                "MAX_NESTING_EXCEEDED",
                f"tool_args nesting depth exceeds maximum of {_MAX_NESTING_DEPTH}",
            ) from exc
        if not isinstance(validated_args, dict):
            raise StrictParseError("INVALID_TOOL_ARGS", "tool_args must be an object")
        tool_args = validated_args

    if "payload_digest" in obj and obj["payload_digest"] is not None:
        if not isinstance(obj["payload_digest"], str):
            raise StrictParseError("INVALID_DIGEST", "payload_digest must be a string")

    computed_digest = _compute_payload_digest(
        event_id=event_id,
        session_id=session_id,
        call_id=call_id,
        seq=seq,
        event_type=event_type,
        event_time_ms=event_time_ms,
        turn_index=turn_index,
        speaker=speaker,
        text=text,
        tool_name=tool_name,
        tool_args=tool_args,
        tool_status=tool_status,
    )

    return CallEvent(
        event_id=event_id,
        session_id=session_id,
        call_id=call_id,
        seq=seq,
        event_type=event_type,
        event_time_ms=event_time_ms,
        turn_index=turn_index,
        speaker=speaker,
        text=text,
        tool_name=tool_name,
        tool_args=tool_args,
        tool_status=tool_status,
        payload_digest=computed_digest,
    )


def _extract_best_effort_metadata(raw: str | bytes | dict[str, Any]) -> tuple[str | None, str | None, int | None, int | None, str]:
    """Best-effort redacted metadata extraction for quarantine records without failing."""
    if isinstance(raw, bytes):
        raw_str = raw.decode("utf-8", errors="replace")
    elif isinstance(raw, str):
        raw_str = raw
    else:
        try:
            raw_str = repr(raw)
        except Exception:
            raw_str = "<unrepresentable payload>"
    excerpt = redact_pii(raw_str[:256])

    obj: dict[str, Any] | None = None
    if isinstance(raw, dict):
        obj = raw
    elif isinstance(raw_str, str):
        try:
            loaded = json.loads(raw_str, parse_constant=lambda c: c)
            if isinstance(loaded, dict):
                obj = loaded
        except Exception:
            obj = None

    if obj is None:
        return None, None, None, None, excerpt

    sid = obj.get("session_id") if isinstance(obj.get("session_id"), str) else None
    eid = obj.get("event_id") if isinstance(obj.get("event_id"), str) else None
    raw_seq = obj.get("seq")
    seq = raw_seq if isinstance(raw_seq, int) and not isinstance(raw_seq, bool) and raw_seq >= 0 else None
    raw_ts = obj.get("event_time_ms")
    ts = raw_ts if isinstance(raw_ts, int) and not isinstance(raw_ts, bool) and raw_ts >= 0 else None

    stripped = {
        k: v
        for k, v in obj.items()
        if k not in ("event_id", "session_id", "call_id", "seq", "event_time_ms", "turn_index")
    }
    try:
        clean_excerpt = redact_pii(json.dumps(stripped, sort_keys=True, separators=(",", ":"), default=str)[:256])
    except Exception:
        clean_excerpt = excerpt
    return sid, eid, seq, ts, clean_excerpt


@dataclass(slots=True)
class _ManagedSession:
    session: SessionState
    window_digests: OrderedDict[str, str] = field(default_factory=OrderedDict)
    reorder_buffer: dict[int, CallEvent] = field(default_factory=dict)
    skipped_seqs: deque[int] = field(default_factory=deque)
    had_gap: bool = False
    ref_released: bool = False


class IngestionEngine:
    """Strict ingestion, O(1) cursor dedup, bounded reorder buffer, and event-time tombstones."""

    def __init__(
        self,
        ota: OTAController,
        *,
        max_reorder_window: int = 32,
        reorder_timeout_ms: int = 5_000,
        session_ttl_ms: int = 300_000,
        tombstone_ttl_ms: int = 1_800_000,
    ) -> None:
        self.ota = ota
        self.max_reorder_window = max_reorder_window
        self.reorder_timeout_ms = reorder_timeout_ms
        self.session_ttl_ms = session_ttl_ms
        self.tombstone_ttl_ms = tombstone_ttl_ms

        self._sessions: OrderedDict[str, _ManagedSession] = OrderedDict()
        self.tombstones: OrderedDict[str, SessionTombstone] = OrderedDict()
        self.quarantine_log: list[QuarantineRecord] = []

        self.watermark_ms: int = 0
        self.ingested_events: int = 0
        self.dedup_acks: int = 0
        self.quarantined: int = 0

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    @property
    def buffered_count(self) -> int:
        return sum(len(ms.reorder_buffer) for ms in self._sessions.values())

    def get_session(self, session_id: str) -> SessionState | None:
        ms = self._sessions.get(session_id)
        return ms.session if ms is not None else None

    def notify_session_terminal(self, session_id: str) -> None:
        """Release OTA refcount once when a session reaches CLOSED or ESCALATED."""
        ms = self._sessions.get(session_id)
        if ms is not None and not ms.ref_released:
            self.ota.release_session(ms.session.pinned_bundle_hash)
            ms.ref_released = True

    def _record_window_digest(self, ms: _ManagedSession, event_id: str, digest: str) -> None:
        ms.window_digests[event_id] = digest
        ms.window_digests.move_to_end(event_id)
        while len(ms.window_digests) > self.max_reorder_window:
            ms.window_digests.popitem(last=False)
        ms.session.evidence.seen_event_ids_in_window = set(ms.window_digests.keys())

    def _lookup_digest(self, ms: _ManagedSession, event_id: str) -> str | None:
        if event_id in ms.window_digests:
            return ms.window_digests[event_id]
        for buf_ev in ms.reorder_buffer.values():
            if buf_ev.event_id == event_id:
                return buf_ev.payload_digest
        return None

    def _record_quarantined_seq_gap(
        self,
        ms: _ManagedSession,
        seq: int,
        released: list[ReleasedEvent],
    ) -> None:
        """Advance past a quarantined seq == committed_seq + 1 and preserve INV-12 gap tracking."""
        if seq == ms.session.evidence.committed_seq + 1:
            if seq not in ms.skipped_seqs:
                ms.skipped_seqs.append(seq)
                while len(ms.skipped_seqs) > self.max_reorder_window:
                    ms.skipped_seqs.popleft()
            ms.session.evidence.committed_seq = seq
            ms.had_gap = True
            self._drain_contiguous(ms, released, force_gap_restricted=True)

    def _drain_contiguous(
        self,
        ms: _ManagedSession,
        released: list[ReleasedEvent],
        force_gap_restricted: bool = False,
    ) -> None:
        ev_state = ms.session.evidence
        while (ev_state.committed_seq + 1) in ms.reorder_buffer:
            nxt_seq = ev_state.committed_seq + 1
            nxt_event = ms.reorder_buffer.pop(nxt_seq)
            ev_state.committed_seq = nxt_seq
            released.append(
                ReleasedEvent(
                    session=ms.session,
                    event=nxt_event,
                    gap_restricted=force_gap_restricted or ms.had_gap,
                )
            )

    def _flush_oldest_gap(self, ms: _ManagedSession, released: list[ReleasedEvent]) -> None:
        """Force-advance past the earliest missing seq so bounded buffer never stalls."""
        if not ms.reorder_buffer:
            return
        min_seq = min(ms.reorder_buffer.keys())
        ev_state = ms.session.evidence
        for missing_seq in range(ev_state.committed_seq + 1, min_seq):
            ms.skipped_seqs.append(missing_seq)
            if len(ms.skipped_seqs) > self.max_reorder_window:
                ms.skipped_seqs.popleft()
        ms.had_gap = True
        next_ev = ms.reorder_buffer.pop(min_seq)
        ev_state.committed_seq = min_seq
        released.append(
            ReleasedEvent(
                session=ms.session,
                event=next_ev,
                gap_restricted=True,
            )
        )
        self._drain_contiguous(ms, released, force_gap_restricted=True)

    def _flush_all_remaining(self, ms: _ManagedSession, released: list[ReleasedEvent]) -> None:
        if not ms.reorder_buffer:
            return
        for seq in sorted(ms.reorder_buffer.keys()):
            ev = ms.reorder_buffer.pop(seq)
            if seq > ms.session.evidence.committed_seq + 1:
                ms.had_gap = True
            ms.session.evidence.committed_seq = max(ms.session.evidence.committed_seq, seq)
            released.append(
                ReleasedEvent(
                    session=ms.session,
                    event=ev,
                    gap_restricted=True,
                )
            )

    def _evict_expired(self, released: list[ReleasedEvent]) -> None:
        while self._sessions:
            sid, ms = next(iter(self._sessions.items()))
            if self.watermark_ms - ms.session.last_seen_event_time_ms <= self.session_ttl_ms:
                break
            self._sessions.popitem(last=False)
            self._flush_all_remaining(ms, released)
            if not ms.ref_released:
                self.ota.release_session(ms.session.pinned_bundle_hash)
                ms.ref_released = True
            s_hash = compute_session_hash(sid)
            self.tombstones[s_hash] = SessionTombstone(
                final_state=ms.session.auth.fsm_state,
                bundle_hash=ms.session.pinned_bundle_hash,
                evicted_at_ms=self.watermark_ms,
                last_committed_seq=ms.session.evidence.committed_seq,
            )
            self.tombstones.move_to_end(s_hash)

        while self.tombstones:
            _sh, ts = next(iter(self.tombstones.items()))
            if self.watermark_ms - ts.evicted_at_ms <= self.tombstone_ttl_ms:
                break
            self.tombstones.popitem(last=False)

    def flush_all(self) -> list[ReleasedEvent]:
        """Flush all currently buffered events across active sessions (for shutdown/drain)."""
        released: list[ReleasedEvent] = []
        for ms in self._sessions.values():
            self._flush_all_remaining(ms, released)
        return released

    def ingest(self, raw_event: str | bytes | dict[str, Any] | CallEvent) -> IngestOutcome:
        """Ingest one raw or parsed event with strict validation, pinning, dedup, and reorder."""
        self.ingested_events += 1
        released: list[ReleasedEvent] = []

        if isinstance(raw_event, CallEvent):
            event = raw_event
            if not event.payload_digest:
                event.payload_digest = _compute_payload_digest(
                    event_id=event.event_id,
                    session_id=event.session_id,
                    call_id=event.call_id,
                    seq=event.seq,
                    event_type=event.event_type,
                    event_time_ms=event.event_time_ms,
                    turn_index=event.turn_index,
                    speaker=event.speaker,
                    text=event.text,
                    tool_name=event.tool_name,
                    tool_args=event.tool_args,
                    tool_status=event.tool_status,
                )
        else:
            try:
                event = parse_strict_event(raw_event)
            except StrictParseError as exc:
                self.quarantined += 1
                sid, eid, seq, ts, excerpt = _extract_best_effort_metadata(raw_event)
                qrec = QuarantineRecord(
                    reason_code=exc.reason_code,
                    detail=redact_pii(exc.detail),
                    redacted_excerpt=excerpt,
                    session_id=sid,
                    event_id=eid,
                    seq=seq,
                    event_time_ms=ts,
                )
                self.quarantine_log.append(qrec)

                # Liveness: if a quarantined turn sits at committed_seq + 1 on an active session,
                # advance committed_seq past it, record skipped_seqs, and drain subsequent buffered turns.
                if sid is not None and seq is not None and sid in self._sessions:
                    ms = self._sessions[sid]
                    self._record_quarantined_seq_gap(ms, seq, released)

                return IngestOutcome(status="QUARANTINED", released=released, quarantine=qrec)

        # Advance logical event-time watermark
        if event.event_time_ms > self.watermark_ms:
            self.watermark_ms = event.event_time_ms

        # Check compact tombstone first (prevents resurrecting evicted sessions under a new bundle)
        s_hash = compute_session_hash(event.session_id)
        if event.session_id not in self._sessions and s_hash in self.tombstones:
            ts = self.tombstones[s_hash]
            if event.seq <= ts.last_committed_seq:
                self.dedup_acks += 1
                self._evict_expired(released)
                return IngestOutcome(status="DEDUP_ACK", released=released)

            ephemeral = SessionState(
                session_id=event.session_id,
                call_id=event.call_id,
                pinned_bundle_hash=ts.bundle_hash,
                created_event_time_ms=ts.evicted_at_ms,
                last_seen_event_time_ms=event.event_time_ms,
                auth=AuthState(
                    fsm_state=ts.final_state,
                    terminal=ts.final_state in ("CLOSED", "ESCALATED"),
                ),
                evidence=EvidenceState(committed_seq=ts.last_committed_seq),
            )
            released.append(
                ReleasedEvent(
                    session=ephemeral,
                    event=event,
                    gap_restricted=True,
                    from_tombstone=ts,
                )
            )
            self._evict_expired(released)
            return IngestOutcome(status="ACCEPTED", released=released)

        # C1: Pin on FIRST observed event for unknown session_id; late CALL_STARTED never re-pins.
        ms = self._sessions.get(event.session_id)
        if ms is None:
            pinned_rec = self.ota.pin_session()
            session = SessionState(
                session_id=event.session_id,
                call_id=event.call_id,
                pinned_bundle_hash=pinned_rec.bundle_hash,
                created_event_time_ms=event.event_time_ms,
                last_seen_event_time_ms=event.event_time_ms,
            )
            ms = _ManagedSession(session=session)
            self._sessions[event.session_id] = ms
        else:
            ms.session.last_seen_event_time_ms = max(
                ms.session.last_seen_event_time_ms, event.event_time_ms
            )
            self._sessions.move_to_end(event.session_id)

        # Window event_id + payload_digest check (catches duplicate and mutated replay)
        existing_digest = self._lookup_digest(ms, event.event_id)
        if existing_digest is not None:
            if existing_digest == event.payload_digest:
                self.dedup_acks += 1
                self._evict_expired(released)
                return IngestOutcome(status="DEDUP_ACK", released=released)

            self.quarantined += 1
            qrec = QuarantineRecord(
                reason_code="MUTATED_REPLAY",
                detail=f"Duplicate event_id '{event.event_id}' with mismatched payload_digest",
                redacted_excerpt=redact_pii(event.text or ""),
                session_id=event.session_id,
                event_id=event.event_id,
                seq=event.seq,
                event_time_ms=event.event_time_ms,
            )
            self.quarantine_log.append(qrec)
            # Decoupled liveness if mutated replay sits at committed_seq + 1
            self._record_quarantined_seq_gap(ms, event.seq, released)
            self._evict_expired(released)
            return IngestOutcome(status="QUARANTINED", released=released, quarantine=qrec)

        ev_state = ms.session.evidence
        # O(1) cursor check
        if event.seq <= ev_state.committed_seq:
            if event.seq in ms.skipped_seqs:
                ms.skipped_seqs.remove(event.seq)
                self._record_window_digest(ms, event.event_id, event.payload_digest)
                released.append(
                    ReleasedEvent(
                        session=ms.session,
                        event=event,
                        gap_restricted=True,  # INV-12 monotone restriction
                    )
                )
                self._evict_expired(released)
                return IngestOutcome(status="ACCEPTED", released=released)

            self.dedup_acks += 1
            self._evict_expired(released)
            return IngestOutcome(status="DEDUP_ACK", released=released)

        # Duplicate seq in reorder buffer with different event_id -> treat as late/dedup
        if event.seq > ev_state.committed_seq + 1 and event.seq in ms.reorder_buffer:
            self.dedup_acks += 1
            self._evict_expired(released)
            return IngestOutcome(status="DEDUP_ACK", released=released)

        self._record_window_digest(ms, event.event_id, event.payload_digest)

        if event.seq == ev_state.committed_seq + 1:
            ev_state.committed_seq = event.seq
            is_gap_restricted = ms.had_gap or bool(ms.skipped_seqs)
            released.append(
                ReleasedEvent(
                    session=ms.session,
                    event=event,
                    gap_restricted=is_gap_restricted,
                )
            )
            self._drain_contiguous(ms, released, force_gap_restricted=is_gap_restricted)
        else:
            ms.reorder_buffer[event.seq] = event

            # Enforce bounded reorder window (<= max_reorder_window) and event-time reorder timeout
            while ms.reorder_buffer:
                too_many = len(ms.reorder_buffer) > self.max_reorder_window
                oldest_time = min(buf_ev.event_time_ms for buf_ev in ms.reorder_buffer.values())
                timed_out = (self.watermark_ms - oldest_time) > self.reorder_timeout_ms
                if too_many or timed_out:
                    self._flush_oldest_gap(ms, released)
                else:
                    break

        self._evict_expired(released)
        return IngestOutcome(status="ACCEPTED", released=released)
