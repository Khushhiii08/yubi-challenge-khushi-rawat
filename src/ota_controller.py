from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
import math
import re
from typing import Any

from .models import BundleLifecycle, PrivilegeTier, Verdict


_VALID_PRIVILEGE_TIERS = {tier.value for tier in PrivilegeTier}
_REQUIRED_FSM_STATES = {"INIT", "IDENTITY_VERIFIED", "ACTION_AUTHORIZED"}


class BundleValidationError(ValueError):
    """Raised when a candidate policy bundle fails static or invariant checks."""


@dataclass(slots=True)
class PolicyBundleRecord:
    bundle_hash: str
    bundle_version: str
    lifecycle: BundleLifecycle
    payload: dict[str, Any]
    active_session_refcount: int = 0
    fallback_bundle_hash: str | None = None


@dataclass
class OTAController:
    """Content-addressed policy bundle registry with Blue/Green labels and rollback."""

    bundles: dict[str, PolicyBundleRecord] = field(default_factory=dict)
    labels: dict[str, str] = field(default_factory=dict)  # "BLUE" / "GREEN" -> bundle_hash
    active_label: str = "BLUE"
    timeout_streak: int = 0
    circuit_breaker_open: bool = False
    circuit_breaker_threshold: int = 10

    @staticmethod
    def canonical_hash(bundle_payload: dict[str, Any]) -> str:
        canonical = json.dumps(bundle_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    @staticmethod
    def _has_nested_quantifier_redos_risk(pattern: str) -> bool:
        """Detect nested repeating quantifiers such as (a+)+, (?:\\d+)*, ((a+))+, or (a+){2,}."""
        n = len(pattern)
        i = 0
        in_char_class = False
        stack: list[bool] = []
        just_closed_had_q = False

        while i < n:
            ch = pattern[i]
            if ch == "\\" and i + 1 < n:
                just_closed_had_q = False
                i += 2
                continue
            if in_char_class:
                if ch == "]":
                    in_char_class = False
                i += 1
                continue
            if ch == "[":
                in_char_class = True
                just_closed_had_q = False
                if i + 1 < n and pattern[i + 1] == "]":
                    i += 2
                elif i + 2 < n and pattern[i + 1] == "^" and pattern[i + 2] == "]":
                    i += 3
                else:
                    i += 1
                continue
            if ch == "(":
                stack.append(False)
                just_closed_had_q = False
                i += 1
                continue
            if ch == ")":
                closed_had_q = stack.pop() if stack else False
                if stack:
                    stack[-1] = stack[-1] or closed_had_q
                just_closed_had_q = closed_had_q
                i += 1
                continue

            is_quant = False
            q_end = i + 1
            if ch in ("+", "*"):
                is_quant = True
            elif ch == "{":
                m = re.match(r"\{(\d+),(\d*)\}", pattern[i:])
                if m:
                    upper = m.group(2)
                    if upper == "" or int(upper) > 1:
                        is_quant = True
                    q_end = i + m.end()

            if is_quant:
                if just_closed_had_q:
                    return True
                if stack:
                    stack[-1] = True
                just_closed_had_q = False
                i = q_end
                continue

            just_closed_had_q = False
            i += 1

        return False

    @staticmethod
    def _is_unit_interval_number(value: Any) -> bool:
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
            and 0.0 <= float(value) <= 1.0
        )

    def _validate_regex(self, pattern: Any, rule_id: Any) -> None:
        if not isinstance(pattern, str):
            raise BundleValidationError(f"Rule '{rule_id}' regex must be a string")
        try:
            re.compile(pattern)
        except re.error as exc:
            raise BundleValidationError(f"Invalid regex pattern in rule '{rule_id}': {pattern}") from exc
        if self._has_nested_quantifier_redos_risk(pattern):
            raise BundleValidationError(f"Unsafe regex pattern in rule '{rule_id}': {pattern}")

    def validate_bundle_static(self, bundle_payload: dict[str, Any]) -> None:
        required_top_keys = {
            "bundle_version",
            "schema_version",
            "concepts",
            "tool_tiers",
            "tool_schemas",
            "fsm",
            "rules",
            "obligations",
            "neural",
            "conflict_policy",
        }
        missing = required_top_keys - set(bundle_payload.keys())
        if missing:
            raise BundleValidationError(f"Missing required bundle keys: {sorted(missing)}")

        tool_tiers = bundle_payload["tool_tiers"]
        if not isinstance(tool_tiers, dict) or "*" not in tool_tiers:
            raise BundleValidationError("tool_tiers must be a dict containing wildcard fallback '*'")
        for tool_name, tier_name in tool_tiers.items():
            if tier_name not in _VALID_PRIVILEGE_TIERS:
                raise BundleValidationError(f"Invalid privilege tier '{tier_name}' for tool '{tool_name}'")

        fsm = bundle_payload["fsm"]
        if not isinstance(fsm, dict):
            raise BundleValidationError("fsm must be a dict")
        states = set(fsm.get("states", []))
        transitions = fsm.get("transitions", [])
        missing_states = _REQUIRED_FSM_STATES - states
        if missing_states:
            raise BundleValidationError(
                f"FSM must include required states {sorted(_REQUIRED_FSM_STATES)}; missing {sorted(missing_states)}"
            )

        adj: dict[str, list[str]] = {s: [] for s in states}
        for edge in transitions:
            src = edge.get("from")
            dst = edge.get("to")
            if src not in states or dst not in states:
                raise BundleValidationError(f"Transition references unknown state: {src} -> {dst}")
            adj.setdefault(src, []).append(dst)

        # Graph check: every path INIT -> ACTION_AUTHORIZED must traverse IDENTITY_VERIFIED.
        visited_without_auth: set[str] = set()
        queue: deque[str] = deque(["INIT"])
        while queue:
            curr = queue.popleft()
            if curr == "IDENTITY_VERIFIED":
                continue
            if curr == "ACTION_AUTHORIZED":
                raise BundleValidationError(
                    "Invariant violation in FSM: path from INIT to ACTION_AUTHORIZED bypasses IDENTITY_VERIFIED"
                )
            if curr in visited_without_auth:
                continue
            visited_without_auth.add(curr)
            for nxt in adj.get(curr, []):
                queue.append(nxt)

        concepts_obj = bundle_payload.get("concepts")
        if not isinstance(concepts_obj, dict):
            raise BundleValidationError("concepts must be a dict")
        concepts = set(concepts_obj.keys())

        for rule in bundle_payload.get("rules", []):
            rule_id = rule.get("id")
            if "regex" in rule and rule["regex"] is not None:
                self._validate_regex(rule["regex"], rule_id)
            when_obj = rule.get("when", {})
            if not isinstance(when_obj, dict):
                raise BundleValidationError(f"Rule '{rule_id}' when clause must be a dict")
            for key in ("all", "any"):
                for cond in when_obj.get(key, []):
                    concept_name = cond.get("concept")
                    if concept_name and concept_name not in concepts:
                        raise BundleValidationError(
                            f"Rule '{rule_id}' references unknown concept '{concept_name}'"
                        )
                    if "regex" in cond and cond["regex"] is not None:
                        self._validate_regex(cond["regex"], rule_id)

        for obl in bundle_payload.get("obligations", []):
            concept_name = obl.get("concept")
            if concept_name and concept_name not in concepts:
                raise BundleValidationError(f"Obligation '{obl.get('id')}' references unknown concept '{concept_name}'")

        neural = bundle_payload.get("neural")
        if not isinstance(neural, dict):
            raise BundleValidationError("neural config must be a dict")
        if "min_coverage" in neural and not self._is_unit_interval_number(neural["min_coverage"]):
            raise BundleValidationError("neural.min_coverage must be a finite number in [0.0, 1.0]")
        if "ambiguous_band" in neural:
            band = neural["ambiguous_band"]
            if (
                not isinstance(band, (list, tuple))
                or len(band) != 2
                or not self._is_unit_interval_number(band[0])
                or not self._is_unit_interval_number(band[1])
                or float(band[0]) > float(band[1])
            ):
                raise BundleValidationError("neural.ambiguous_band must be [low, high] within [0.0, 1.0]")

    def stage_bundle(self, bundle_payload: dict[str, Any], label: str = "GREEN") -> str:
        self.validate_bundle_static(bundle_payload)
        b_hash = self.canonical_hash(bundle_payload)
        existing = self.bundles.get(b_hash)
        if existing is not None:
            if existing.lifecycle == BundleLifecycle.REVOKED:
                raise BundleValidationError(f"Cannot re-stage revoked bundle '{b_hash}'")
            if existing.lifecycle == BundleLifecycle.RETIRED:
                existing.lifecycle = BundleLifecycle.STAGED
        else:
            self.bundles[b_hash] = PolicyBundleRecord(
                bundle_hash=b_hash,
                bundle_version=str(bundle_payload["bundle_version"]),
                lifecycle=BundleLifecycle.STAGED,
                payload=bundle_payload,
            )
        self.labels[label] = b_hash
        return b_hash

    def promote_label(self, label: str = "GREEN") -> str:
        if label not in self.labels:
            raise KeyError(f"Label '{label}' has no staged bundle")
        new_hash = self.labels[label]
        new_rec = self.bundles[new_hash]
        if new_rec.lifecycle == BundleLifecycle.REVOKED:
            raise BundleValidationError(f"Cannot promote revoked bundle '{new_hash}'")

        prev_hash = self.active_bundle_hash()
        if prev_hash and prev_hash != new_hash and prev_hash in self.bundles:
            prev_rec = self.bundles[prev_hash]
            if prev_rec.lifecycle == BundleLifecycle.ACTIVE:
                prev_rec.lifecycle = (
                    BundleLifecycle.DRAINING if prev_rec.active_session_refcount > 0 else BundleLifecycle.RETIRED
                )

        new_rec.lifecycle = BundleLifecycle.ACTIVE
        self.active_label = label
        return new_hash

    def rollback_to_bundle(self, target_bundle_hash: str, revoke_current: bool = True) -> str:
        if target_bundle_hash not in self.bundles:
            raise KeyError(f"Target bundle '{target_bundle_hash}' not found in registry")
        target_rec = self.bundles[target_bundle_hash]
        if target_rec.lifecycle == BundleLifecycle.REVOKED:
            raise BundleValidationError(f"Cannot roll back to revoked bundle '{target_bundle_hash}'")

        curr_hash = self.active_bundle_hash()
        if curr_hash and curr_hash != target_bundle_hash and curr_hash in self.bundles:
            curr_rec = self.bundles[curr_hash]
            if revoke_current:
                curr_rec.lifecycle = BundleLifecycle.REVOKED
                curr_rec.fallback_bundle_hash = target_bundle_hash
            elif curr_rec.active_session_refcount > 0:
                curr_rec.lifecycle = BundleLifecycle.DRAINING
            else:
                curr_rec.lifecycle = BundleLifecycle.RETIRED

        target_rec.lifecycle = BundleLifecycle.ACTIVE
        target_rec.fallback_bundle_hash = None
        self.labels[self.active_label] = target_bundle_hash
        return target_bundle_hash

    def resolve_session_bundles(
        self, bundle_hash: str
    ) -> tuple[PolicyBundleRecord, PolicyBundleRecord | None]:
        """Return (pinned_record, fallback_record_or_none) for session evaluation.

        When a pinned bundle has been REVOKED, returns both the pinned record and a
        non-REVOKED fallback record so callers can perform dual evaluation.
        """
        pinned_rec = self.bundles.get(bundle_hash)
        if pinned_rec is None:
            raise KeyError(f"Session bundle '{bundle_hash}' not found in registry")
        if pinned_rec.lifecycle != BundleLifecycle.REVOKED:
            return (pinned_rec, None)

        visited: set[str] = {bundle_hash}
        fb_hash = pinned_rec.fallback_bundle_hash
        while fb_hash is not None:
            if fb_hash in visited:
                break
            visited.add(fb_hash)
            fb_rec = self.bundles.get(fb_hash)
            if fb_rec is None:
                break
            if fb_rec.lifecycle != BundleLifecycle.REVOKED:
                return (pinned_rec, fb_rec)
            fb_hash = fb_rec.fallback_bundle_hash

        active_hash = self.active_bundle_hash()
        if active_hash and active_hash not in visited and active_hash in self.bundles:
            active_rec = self.bundles[active_hash]
            if active_rec.lifecycle != BundleLifecycle.REVOKED:
                return (pinned_rec, active_rec)

        raise RuntimeError(f"Revoked bundle '{bundle_hash}' has no valid non-revoked fallback")

    def active_bundle_hash(self) -> str | None:
        lbl_hash = self.labels.get(self.active_label)
        return lbl_hash

    def active_bundle(self) -> PolicyBundleRecord:
        h = self.active_bundle_hash()
        if not h or h not in self.bundles:
            raise RuntimeError("No active policy bundle configured")
        return self.bundles[h]

    def pin_session(self) -> PolicyBundleRecord:
        rec = self.active_bundle()
        rec.active_session_refcount += 1
        return rec

    def release_session(self, bundle_hash: str) -> None:
        rec = self.bundles.get(bundle_hash)
        if not rec:
            return
        rec.active_session_refcount = max(0, rec.active_session_refcount - 1)
        if rec.active_session_refcount == 0 and rec.lifecycle == BundleLifecycle.DRAINING:
            rec.lifecycle = BundleLifecycle.RETIRED

    def record_neural_outcome(self, timed_out_or_failed: bool) -> None:
        if timed_out_or_failed:
            self.timeout_streak += 1
            if self.timeout_streak >= self.circuit_breaker_threshold:
                self.circuit_breaker_open = True
        else:
            self.timeout_streak = 0
            self.circuit_breaker_open = False

    @staticmethod
    def combine_verdicts(primary: Verdict, secondary: Verdict | None) -> Verdict:
        if secondary is None:
            return primary
        return Verdict.join(primary, secondary)