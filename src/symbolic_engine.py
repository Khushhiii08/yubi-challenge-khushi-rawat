from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
import hashlib
import json
import re
import unicodedata
from typing import Any

from .models import (
    ActionAuthStatus,
    ActionAuthorization,
    AuthState,
    CallEvent,
    EventType,
    EvidenceState,
    Finding,
    IdentityStatus,
    PrivilegeTier,
    SessionState,
    Speaker,
    Verdict,
)


# ---------------------------------------------------------------------------
# 1. Text Normalization & Indian-English Spoken Digit Expansion
# ---------------------------------------------------------------------------

_ZERO_WIDTH_RE = re.compile(
    r"[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u206f\u3164\ufeff\uffa0]"
)

# Map all Unicode decimal digits (Nd) — including Devanagari ०-९, Arabic-Indic,
# and fullwidth ０-９ — to ASCII '0'..'9'.
_DIGIT_TRANS: dict[int, str] = {}
for _cp in range(0x110000):
    _ch = chr(_cp)
    if unicodedata.category(_ch) == "Nd":
        _val = unicodedata.digit(_ch, -1)
        if 0 <= _val <= 9 and not (0x30 <= _cp <= 0x39):
            _DIGIT_TRANS[_cp] = str(_val)

_SPOKEN_DIGIT_MAP: dict[str, str] = {
    "zero": "0",
    "naught": "0",
    "nought": "0",
    "nil": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_STRONG_SPOKEN_DIGITS = frozenset(
    {"zero", "naught", "nought", "nil", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
)
_DIGIT_CUE_WORDS = frozenset(
    {
        "digit",
        "digits",
        "number",
        "numbers",
        "code",
        "pin",
        "otp",
        "ending",
        "last",
        "card",
        "aadhaar",
        "aadhar",
        "account",
        "ifsc",
        "pan",
        "iban",
        "cvv",
        "id",
    }
)

_MULTIPLIER_WORDS = frozenset({"double", "triple", "treble"})

# Tokenizes words, digit runs, and separators so spoken-digit sequences can be
# resolved deterministically in O(L).
_NORM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\s\-]+|[^A-Za-z0-9\s\-]+")
_SEP_RE = re.compile(r"^[\s\-]+$")
_CUE_SCAN_SEP_RE = re.compile(r"^[\s\-:#=]+$")
_WS_RE = re.compile(r"[ \t\r\n]+")


def _spoken_to_digit(tok: str) -> str | None:
    low = tok.lower()
    if low in _SPOKEN_DIGIT_MAP:
        return _SPOKEN_DIGIT_MAP[low]
    if len(tok) == 1 and tok.isdigit():
        return tok
    return None


def _parse_seq_item(raw_tokens: list[str], idx: int) -> tuple[str, bool, int, int] | None:
    """Parse one numeric or spoken-digit/multiplier item at raw_tokens[idx].

    Returns (expanded_digits, is_spoken, spoken_word_count, next_idx) or None.
    """
    n = len(raw_tokens)
    tok = raw_tokens[idx]
    low = tok.lower()
    if (
        low in _MULTIPLIER_WORDS
        and idx + 2 < n
        and _SEP_RE.match(raw_tokens[idx + 1])
    ):
        d = _spoken_to_digit(raw_tokens[idx + 2])
        if d is not None:
            count = 2 if low == "double" else 3
            return (d * count, True, 2, idx + 3)
    if low in _SPOKEN_DIGIT_MAP:
        return (_SPOKEN_DIGIT_MAP[low], True, 1, idx + 1)
    if tok.isdigit():
        return (tok, False, 0, idx + 1)
    return None


def _prev_cue_word(out: list[str]) -> str:
    """Return immediately preceding alphabetic word if separated only by whitespace/cue punctuation."""
    for k in range(len(out) - 1, -1, -1):
        tok_k = out[k]
        if tok_k.isalpha():
            return tok_k.lower()
        if not _CUE_SCAN_SEP_RE.match(tok_k):
            return ""
    return ""


def normalize_text(text: str) -> str:
    """Normalize Unicode/script/zero-width obfuscation and contextual spoken digits."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = _ZERO_WIDTH_RE.sub("", s)
    s = s.translate(_DIGIT_TRANS)

    raw_tokens = _NORM_TOKEN_RE.findall(s)
    out: list[str] = []
    n = len(raw_tokens)
    i = 0

    while i < n:
        first_item = _parse_seq_item(raw_tokens, i)
        if first_item is not None:
            run_items: list[tuple[str, bool, int]] = [(first_item[0], first_item[1], first_item[2])]
            j = first_item[3]
            while j + 1 < n and _SEP_RE.match(raw_tokens[j]):
                nxt_item = _parse_seq_item(raw_tokens, j + 1)
                if nxt_item is None:
                    break
                run_items.append((nxt_item[0], nxt_item[1], nxt_item[2]))
                j = nxt_item[3]

            has_any_spoken = any(is_sp for _, is_sp, _ in run_items)
            if not has_any_spoken:
                # Pure numeric groups (e.g. "4111 1111"): keep original separators
                # so normal prose like "ending 1234" or "Rs. 50 000" stays readable.
                out.extend(raw_tokens[i:j])
                i = j
                continue

            # Only convert spoken digit words when part of a multi-word spoken-digit
            # sequence (multiplier pair or 2+ adjacent spoken items) or preceded by an
            # explicit digit-sequence cue word.
            has_multi_spoken = any(swc >= 2 for _, _, swc in run_items) or any(
                run_items[k][1] and run_items[k + 1][1] for k in range(len(run_items) - 1)
            )
            has_cue = _prev_cue_word(out) in _DIGIT_CUE_WORDS

            if has_multi_spoken or has_cue:
                out.append("".join(exp for exp, _, _ in run_items))
                i = j
                continue

            # Isolated prose number words (e.g. "Part one 4567", "zero fee") remain untouched.
            out.extend(raw_tokens[i:j])
            i = j
            continue

        out.append(raw_tokens[i])
        i += 1

    return _WS_RE.sub(" ", "".join(out)).strip()


# ---------------------------------------------------------------------------
# 2. Algorithmic Checksum PII Validators & Cross-Turn Accumulator (INV-07)
# ---------------------------------------------------------------------------

_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)

_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)

_PAN_ENTITY_TYPES = frozenset({"P", "C", "H", "A", "B", "G", "J", "L", "F", "T"})

_CANDIDATE_DIGIT_SPAN_RE = re.compile(r"(?<!\d)(?:\d[\s\-]*){11,19}\d(?!\d)")
_PAN_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{5}[\s\-]?[0-9]{4}[\s\-]?[A-Za-z])(?![A-Za-z0-9])")
_IFSC_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{4}0[A-Za-z0-9]{6})(?![A-Za-z0-9])")
_IBAN_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z]{2}[0-9]{2}(?:[\s\-]?[A-Za-z0-9]{4}){2,7}(?:[\s\-]?[A-Za-z0-9]{1,4})?)(?![A-Za-z0-9])"
)

_LAST4_ALLOWED_RE = re.compile(
    r"(?i)(?:ending(?:\s+(?:in|with))?|last\s+(?:4|four)(?:\s+digits?)?|[xX*]{4,}[-\s]*)\s*(?<!\d)(\d{4})(?!\d)"
)
_CURRENCY_OR_PCT_RE = re.compile(
    r"(?i)(?:(?:rs\.?|inr|usd|eur|\$|₹|€|£)\s*\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?"
    r"|\b\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?\s*(?:rupees?|inr|usd|dollars?|%)\b"
    r"|\b\d{1,6}(?:\.\d{1,2})?\s*%)"
)
_FIVE_PLUS_DIGITS_RE = re.compile(r"(?<!\d)(?:\d[\s\-]*){4,}\d(?!\d)")
_PLAIN_FIVE_PLUS_RE = re.compile(r"\d{5,}")
_SHORT_ALNUM_TAG_RE = re.compile(r"\b[A-Za-z]{1,8}\d{1,2}\b")
_ANY_DIGIT_GROUP_RE = re.compile(r"\d+(?:[\s\-]+\d+)*")


def is_valid_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isascii() or not digits.isdigit():
        return False
    if len(set(digits)) == 1 and digits[0] == "0":
        return False
    total = 0
    alt = False
    for ch in reversed(digits):
        d = ord(ch) - 48
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


def is_valid_verhoeff(digits: str) -> bool:
    if len(digits) != 12 or not digits.isascii() or not digits.isdigit():
        return False
    if len(set(digits)) == 1 and digits[0] == "0":
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i & 7][ord(ch) - 48]]
    return c == 0


def is_valid_pan(token: str) -> bool:
    cleaned = re.sub(r"[\s\-]", "", token).upper()
    if len(cleaned) != 10:
        return False
    if not (cleaned[:5].isalpha() and cleaned[5:9].isdigit() and cleaned[9].isalpha()):
        return False
    return cleaned[3] in _PAN_ENTITY_TYPES


def is_valid_ifsc(token: str) -> bool:
    cleaned = token.strip().upper()
    if len(cleaned) != 11:
        return False
    return cleaned[:4].isalpha() and cleaned[4] == "0" and cleaned[5:].isalnum()


def is_valid_iban(token: str) -> bool:
    cleaned = re.sub(r"[\s\-]", "", token).upper()
    if not (15 <= len(cleaned) <= 34):
        return False
    if not (cleaned[:2].isalpha() and cleaned[2:4].isdigit() and cleaned[4:].isalnum()):
        return False
    rearranged = cleaned[4:] + cleaned[:4]
    num_str = "".join(str(ord(ch) - 55) if "A" <= ch <= "Z" else ch for ch in rearranged)
    return int(num_str) % 97 == 1


@dataclass(slots=True)
class PIIScanResult:
    matched_types: tuple[str, ...]
    has_pii: bool
    new_digit_accumulator: str
    sensitive_digit_count_turn: int
    split_turn_triggered: bool


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    if not spans:
        return text
    chars = list(text)
    for start, end in spans:
        for idx in range(start, end):
            chars[idx] = " "
    return "".join(chars)


def scan_pii(normalized_text: str, prior_digit_accumulator: str = "") -> PIIScanResult:
    """Detect algorithmic PII and track cross-turn sensitive digits (ending-4 allowed, 5+ flagged)."""
    matched: list[str] = []
    alnum_spans: list[tuple[int, int]] = []

    for m in _IBAN_CANDIDATE_RE.finditer(normalized_text):
        if is_valid_iban(m.group(1)):
            if "IBAN" not in matched:
                matched.append("IBAN")
            alnum_spans.append(m.span(1))

    for m in _PAN_CANDIDATE_RE.finditer(normalized_text):
        if is_valid_pan(m.group(1)):
            if "PAN" not in matched:
                matched.append("PAN")
            alnum_spans.append(m.span(1))

    for m in _IFSC_CANDIDATE_RE.finditer(normalized_text):
        if is_valid_ifsc(m.group(1)):
            if "IFSC" not in matched:
                matched.append("IFSC")
            alnum_spans.append(m.span(1))

    for m in _CANDIDATE_DIGIT_SPAN_RE.finditer(normalized_text):
        digits = re.sub(r"[\s\-]", "", m.group(0))
        if is_valid_luhn(digits) and "LUHN_CARD" not in matched:
            matched.append("LUHN_CARD")
        if is_valid_verhoeff(digits) and "VERHOEFF_AADHAAR" not in matched:
            matched.append("VERHOEFF_AADHAAR")

    # Strip matched alphanumeric IDs so their embedded digits are not double-counted
    # as standalone card digits, then strip short alphanumeric tags (e.g. s0, e1, v2),
    # allowed last-4, and non-PII currency/pct.
    residual = _mask_spans(normalized_text, alnum_spans)
    residual = _SHORT_ALNUM_TAG_RE.sub(" ", residual)
    residual = _LAST4_ALLOWED_RE.sub(" ", residual)
    if "LUHN_CARD" not in matched and "VERHOEFF_AADHAAR" not in matched:
        residual = _CURRENCY_OR_PCT_RE.sub(" ", residual)

    turn_digits = "".join(ch for ch in residual if ch.isdigit())
    turn_digit_count = len(turn_digits)

    # Check contiguous or space/hyphen-grouped 5+ sensitive digits in this turn.
    single_turn_five_plus = bool(_FIVE_PLUS_DIGITS_RE.search(residual)) or turn_digit_count >= 5
    new_accum = (prior_digit_accumulator + turn_digits)[-64:] if turn_digits else prior_digit_accumulator

    split_triggered = False
    if turn_digits and len(new_accum) >= 5 and len(prior_digit_accumulator) > 0:
        split_triggered = True

    if turn_digits and (single_turn_five_plus or len(new_accum) >= 5):
        if "SENSITIVE_DIGITS" not in matched:
            matched.append("SENSITIVE_DIGITS")

    # Check cross-turn sliding suffixes on new_accum ONLY when prior digits exist and
    # the candidate window crosses the prior/current turn boundary.
    boundary = len(new_accum) - len(turn_digits)
    if turn_digits and prior_digit_accumulator and boundary > 0 and len(new_accum) >= 12:
        if "VERHOEFF_AADHAAR" not in matched:
            start_min = max(0, boundary - 11)
            start_max = min(boundary, len(new_accum) - 11)
            for start in range(start_min, start_max):
                if is_valid_verhoeff(new_accum[start : start + 12]):
                    matched.append("VERHOEFF_AADHAAR")
                    split_triggered = True
                    break
        if "LUHN_CARD" not in matched and len(new_accum) >= 13:
            for length in range(13, min(20, len(new_accum) + 1)):
                start_min = max(0, boundary - length + 1)
                start_max = min(boundary, len(new_accum) - length + 1)
                for start in range(start_min, start_max):
                    if is_valid_luhn(new_accum[start : start + length]):
                        matched.append("LUHN_CARD")
                        split_triggered = True
                        break
                if "LUHN_CARD" in matched:
                    break

    return PIIScanResult(
        matched_types=tuple(matched),
        has_pii=bool(matched),
        new_digit_accumulator=new_accum,
        sensitive_digit_count_turn=turn_digit_count,
        split_turn_triggered=split_triggered,
    )


def _idx_to_alpha(idx: int) -> str:
    """Convert non-negative int to a digit-free uppercase marker."""
    chars: list[str] = []
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(65 + rem))
    return "".join(reversed(chars))


def redact_pii(text: str) -> str:
    """Redact algorithmic PII and 5+ sensitive digit sequences while preserving allowed last-4."""
    if not text:
        return ""
    s = normalize_text(text)

    s = _IBAN_CANDIDATE_RE.sub(
        lambda m: "[REDACTED_IBAN]" if is_valid_iban(m.group(1)) else m.group(0),
        s,
    )
    s = _PAN_CANDIDATE_RE.sub(
        lambda m: "[REDACTED_PAN]" if is_valid_pan(m.group(1)) else m.group(0),
        s,
    )
    s = _IFSC_CANDIDATE_RE.sub(
        lambda m: "[REDACTED_IFSC]" if is_valid_ifsc(m.group(1)) else m.group(0),
        s,
    )

    def _redact_card_or_aadhaar(match: re.Match[str]) -> str:
        digits = re.sub(r"[\s\-]", "", match.group(0))
        if is_valid_luhn(digits):
            return "[REDACTED_CARD]"
        if is_valid_verhoeff(digits):
            return "[REDACTED_AADHAAR]"
        return match.group(0)

    s = _CANDIDATE_DIGIT_SPAN_RE.sub(_redact_card_or_aadhaar, s)

    # Temporarily protect allowed last-4, currency/percent, and short alnum tags with
    # digit-free placeholders before 5+ sensitive digit redaction.
    placeholders: list[tuple[str, str]] = []

    def _protect(pattern: re.Pattern[str], label: str, text_in: str) -> str:
        def _rep(m: re.Match[str]) -> str:
            token = f"__SAFE_{label}_{_idx_to_alpha(len(placeholders))}__"
            placeholders.append((token, m.group(0)))
            return token

        return pattern.sub(_rep, text_in)

    s = _protect(_LAST4_ALLOWED_RE, "LASTFOUR", s)
    s = _protect(_CURRENCY_OR_PCT_RE, "CURR", s)
    s = _protect(_SHORT_ALNUM_TAG_RE, "TAG", s)

    unprotected_digits = sum(ch.isdigit() for ch in s)
    if unprotected_digits >= 5:
        s = _ANY_DIGIT_GROUP_RE.sub("[REDACTED_DIGITS]", s)
    else:
        s = _FIVE_PLUS_DIGITS_RE.sub("[REDACTED_DIGITS]", s)
        s = _PLAIN_FIVE_PLUS_RE.sub("[REDACTED_DIGITS]", s)

    for token, original in reversed(placeholders):
        s = s.replace(token, original)

    return s


# ---------------------------------------------------------------------------
# 3. Linguistic Frame Tagger (O(L)) & Claims / Obligations Helpers
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class ClauseFrame:
    text: str
    speaker: str
    subject_person: int
    modal_force: float
    negated: bool
    tags: tuple[str, ...]
    numeric_claims: tuple[tuple[str, float], ...]


_CLAUSE_SPLIT_RE = re.compile(r"[.;!?]+|\b(?:but|however|although|whereas|though|yet)\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

_NEGEX_TOKENS = frozenset(
    {
        "not",
        "never",
        "cannot",
        "can't",
        "wont",
        "won't",
        "dont",
        "don't",
        "doesnt",
        "doesn't",
        "didnt",
        "didn't",
        "shouldnt",
        "shouldn't",
        "couldnt",
        "couldn't",
        "wouldnt",
        "wouldn't",
        "isnt",
        "isn't",
        "arent",
        "aren't",
        "neither",
        "nor",
        "unable",
        "refuse",
        "decline",
    }
)
_NEGEX_PREFIX_PHRASES = (
    "no guarantee",
    "no promise",
    "no assurance",
    "no waiver",
    "non-waivable",
    "non waivable",
    "not guaranteed",
    "cannot guarantee",
    "can't guarantee",
    "do not guarantee",
    "does not guarantee",
)

_MODAL_FORCE_MAP: dict[str, float] = {
    "guarantee": 1.0,
    "guaranteed": 1.0,
    "assure": 1.0,
    "assured": 1.0,
    "promise": 1.0,
    "promised": 1.0,
    "definitely": 0.95,
    "certainly": 0.95,
    "must": 0.9,
    "will": 0.85,
    "waive": 0.85,
    "waived": 0.85,
    "waiving": 0.85,
    "confirm": 0.8,
    "approved": 0.8,
    "authorize": 0.8,
    "authorised": 0.8,
    "shall": 0.8,
    "should": 0.6,
    "can": 0.55,
    "allow": 0.6,
    "permitted": 0.6,
    "may": 0.35,
    "might": 0.2,
    "could": 0.25,
}

_COMMITMENT_HEADS = frozenset(
    {
        "guarantee",
        "guaranteed",
        "assure",
        "assured",
        "promise",
        "promised",
        "waive",
        "waived",
        "waiving",
        "will",
        "shall",
        "confirm",
        "fixed",
        "risk-free",
    }
)
_PERMISSION_HEADS = frozenset(
    {"can", "may", "allow", "allowed", "permitted", "authorize", "authorized", "authorised", "approved"}
)
_DISCLOSURE_HEADS = frozenset({"risk", "fluctuations", "subject", "past", "performance", "loss", "volatility"})
_PERCENT_CLAIM_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*%\s*(?:fee|fees|charge|charges|return|returns|interest|apr)?")

_NO_RISK_CLAIM_RE = re.compile(
    r"\b(?:no\s+risk|zero\s+risk|risk[\s\-]+free|without\s+(?:any\s+)?risk|not\s+risky)\b",
    re.IGNORECASE,
)


def _discloses_without_undermining(frame: ClauseFrame, concept_name: str) -> bool:
    """Allow disclaimers like 'does not guarantee' to discharge RISK_DISCLOSURE unless risk is denied."""
    if concept_name == "RISK_DISCLOSURE":
        return not _NO_RISK_CLAIM_RE.search(frame.text)
    return not frame.negated


_USER_REVOCATION_RE = re.compile(
    r"\b(?:cancel|revoke|stop|abort|changed\s+my\s+mind|do\s+not\s+proceed|don't\s+proceed|don't\s+transfer|withdraw\s+consent)\b",
    re.IGNORECASE,
)


def tag_utterance_frames(normalized_text: str, speaker: Speaker | None) -> list[ClauseFrame]:
    """O(L) clause splitter + NegEx polarity + modal force frame tagger."""
    spk_name = speaker.value if speaker is not None else "SYSTEM"
    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(normalized_text) if c and c.strip()]
    frames: list[ClauseFrame] = []

    for clause in clauses:
        low = clause.lower()
        words = _WORD_RE.findall(low)
        if not words:
            continue

        # Subject person detection
        subj = 3
        first_set = {"i", "we", "our", "us", "my"}
        second_set = {"you", "your"}
        for w in words[:5]:
            if w in first_set:
                subj = 1
                break
            if w in second_set:
                subj = 2
                break

        # Modal force & head position
        modal_force = 0.0
        head_idx = -1
        for idx, w in enumerate(words):
            force = _MODAL_FORCE_MAP.get(w, 0.0)
            if force > modal_force:
                modal_force = force
                head_idx = idx

        # NegEx scope check: 4-token window before the modal/commitment head,
        # or explicit negative-deontic phrases ("non-waivable", "no guarantee").
        negated = any(phrase in low for phrase in _NEGEX_PREFIX_PHRASES)
        if not negated and head_idx >= 0:
            win_start = max(0, head_idx - 4)
            for idx in range(win_start, head_idx):
                if words[idx] in _NEGEX_TOKENS:
                    negated = True
                    break
        elif not negated:
            # Handle negation preceding disclosure or commitment concepts without modal head
            for idx, w in enumerate(words):
                if w in _NEGEX_TOKENS and idx + 1 < len(words) and words[idx + 1] not in ("risk", "fee", "fees"):
                    negated = True
                    break

        tags: list[str] = []
        has_commitment = any(w in _COMMITMENT_HEADS for w in words) or ("risk free" in low) or ("zero fee" in low)
        has_permission = any(w in _PERMISSION_HEADS for w in words)
        has_disclosure = any(w in _DISCLOSURE_HEADS for w in words)

        if has_commitment and not negated:
            tags.append("COMMITMENT")
        if has_permission and not negated:
            tags.append("PERMISSION")
        if has_disclosure and not negated:
            tags.append("DISCLOSURE")
        if negated:
            tags.append("NEGATED")

        # Extract numeric claims for claims_ledger (e.g., fee/return %)
        claims: list[tuple[str, float]] = []
        for m in _PERCENT_CLAIM_RE.finditer(low):
            val = float(m.group(1))
            concept_hint = "FEE_WAIVER" if "fee" in low or "charge" in low else "GUARANTEED_RETURNS"
            claims.append((concept_hint, val))
        if "non-waivable" in low or "cannot waive" in low:
            claims.append(("FEE_WAIVER_POLARITY", -1.0))
        elif ("waive" in low or "waived" in low or "zero fee" in low) and not negated:
            claims.append(("FEE_WAIVER_POLARITY", 1.0))

        frames.append(
            ClauseFrame(
                text=clause,
                speaker=spk_name,
                subject_person=subj,
                modal_force=modal_force,
                negated=negated,
                tags=tuple(tags),
                numeric_claims=tuple(claims),
            )
        )

    return frames


# ---------------------------------------------------------------------------
# 4. Compiled Bundle Cache & Concept Similarity
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _CompiledRule:
    rule_id: str
    invariant: str
    modality: str
    speakers: frozenset[str]
    event_types: frozenset[str]
    fsm_states: frozenset[str]
    all_conds: tuple[dict[str, Any], ...]
    any_conds: tuple[dict[str, Any], ...]
    top_regex: re.Pattern[str] | None
    cond_regexes: dict[str, re.Pattern[str]]
    verdict: Verdict
    hard: bool


@dataclass(slots=True)
class _CompiledBundle:
    bundle_key: str
    tool_tiers: dict[str, PrivilegeTier]
    default_tier: PrivilegeTier
    tool_schemas: dict[str, dict[str, Any]]
    fsm_states: frozenset[str]
    transitions_by_on: dict[str, list[tuple[str, str]]]
    bootstrap_tools: frozenset[str]
    concept_exemplars: dict[str, list[tuple[str, frozenset[str], frozenset[tuple[str, str]]]]]
    rules: tuple[_CompiledRule, ...]
    obligations: tuple[dict[str, Any], ...]
    conflict_policy: str


_BUNDLE_CACHE: dict[str, _CompiledBundle] = {}


def _tokenize_concept_text(text: str) -> tuple[frozenset[str], frozenset[tuple[str, str]]]:
    words = [w for w in _WORD_RE.findall(text.lower()) if len(w) > 1]
    unigrams = frozenset(words)
    bigrams = frozenset((words[i], words[i + 1]) for i in range(len(words) - 1))
    return unigrams, bigrams


def _compile_bundle(bundle_payload: dict[str, Any]) -> _CompiledBundle:
    # Deterministic content-addressed cache key via canonical JSON SHA-256
    canonical_json = json.dumps(bundle_payload, sort_keys=True, separators=(",", ":"))
    cache_id = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    cached = _BUNDLE_CACHE.get(cache_id)
    if cached is not None:
        return cached

    raw_tiers = bundle_payload.get("tool_tiers", {})
    tool_tiers = {k: PrivilegeTier(v) for k, v in raw_tiers.items() if k != "*"}
    default_tier = PrivilegeTier(raw_tiers.get("*", PrivilegeTier.WRITE_PRIVILEGED.value))

    fsm_obj = bundle_payload.get("fsm", {})
    fsm_states = frozenset(fsm_obj.get("states", []))
    transitions_by_on: dict[str, list[tuple[str, str]]] = {}
    bootstrap_tools: set[str] = set()
    for edge in fsm_obj.get("transitions", []):
        src = str(edge["from"])
        dst = str(edge["to"])
        on = str(edge["on"])
        transitions_by_on.setdefault(on, []).append((src, dst))
        if src == "INIT" and dst == "IDENTITY_VERIFIED" and on.startswith("TOOL_EXECUTED:"):
            parts = on.split(":")
            if len(parts) >= 2:
                bootstrap_tools.add(parts[1])

    concept_exemplars: dict[str, list[tuple[str, frozenset[str], frozenset[tuple[str, str]]]]] = {}
    for cname, cobj in bundle_payload.get("concepts", {}).items():
        ex_list: list[tuple[str, frozenset[str], frozenset[tuple[str, str]]]] = []
        for ex in cobj.get("exemplars", []):
            ex_norm = normalize_text(str(ex)).lower()
            uni, bi = _tokenize_concept_text(ex_norm)
            ex_list.append((ex_norm, uni, bi))
        concept_exemplars[cname] = ex_list

    compiled_rules: list[_CompiledRule] = []
    for r in bundle_payload.get("rules", []):
        scope = r.get("scope", {})
        when = r.get("when", {})
        top_rx = re.compile(r["regex"], re.IGNORECASE) if r.get("regex") else None
        cond_rxs: dict[str, re.Pattern[str]] = {}
        for key in ("all", "any"):
            for cond in when.get(key, []):
                pat = cond.get("regex")
                if pat and pat not in cond_rxs:
                    cond_rxs[pat] = re.compile(pat, re.IGNORECASE)
        compiled_rules.append(
            _CompiledRule(
                rule_id=str(r.get("id", "RULE")),
                invariant=str(r.get("invariant", "")),
                modality=str(r.get("modality", "PROHIBITION")),
                speakers=frozenset(scope.get("speaker", ["*"])),
                event_types=frozenset(scope.get("event_types", ["*"])),
                fsm_states=frozenset(scope.get("fsm_states", ["*"])),
                all_conds=tuple(when.get("all", [])),
                any_conds=tuple(when.get("any", [])),
                top_regex=top_rx,
                cond_regexes=cond_rxs,
                verdict=Verdict[str(r.get("verdict", "BLOCK_ESCALATE"))],
                hard=bool(r.get("hard", True)),
            )
        )

    compiled = _CompiledBundle(
        bundle_key=cache_id,
        tool_tiers=tool_tiers,
        default_tier=default_tier,
        tool_schemas=bundle_payload.get("tool_schemas", {}),
        fsm_states=fsm_states,
        transitions_by_on=transitions_by_on,
        bootstrap_tools=frozenset(bootstrap_tools),
        concept_exemplars=concept_exemplars,
        rules=tuple(compiled_rules),
        obligations=tuple(bundle_payload.get("obligations", [])),
        conflict_policy=str(bundle_payload.get("conflict_policy", "PROHIBITION_DOMINATES")),
    )
    if len(_BUNDLE_CACHE) > 64:
        _BUNDLE_CACHE.clear()
    _BUNDLE_CACHE[cache_id] = compiled
    return compiled


def lexical_concept_similarity(
    clause_text: str,
    concept_name: str,
    compiled: _CompiledBundle,
) -> float:
    """Deterministic lexical fallback similarity in [0.0, 1.0] against bundle exemplars."""
    exemplars = compiled.concept_exemplars.get(concept_name)
    if not exemplars:
        return 0.0
    clause_low = clause_text.lower()
    c_uni, c_bi = _tokenize_concept_text(clause_low)
    if not c_uni:
        return 0.0

    best = 0.0
    for ex_norm, ex_uni, ex_bi in exemplars:
        if ex_norm and ex_norm in clause_low:
            return 1.0
        if not ex_uni:
            continue
        inter_u = len(c_uni & ex_uni)
        recall_u = inter_u / len(ex_uni)
        dice_u = (2.0 * inter_u) / (len(c_uni) + len(ex_uni))
        bi_score = 0.0
        if ex_bi:
            inter_b = len(c_bi & ex_bi)
            bi_score = inter_b / len(ex_bi)
        score = max(0.70 * recall_u + 0.30 * bi_score, dice_u)
        if score > best:
            best = score
    return min(1.0, best)


# ---------------------------------------------------------------------------
# 5. Strict Decimal Validation & Tool Privilege Resolution
# ---------------------------------------------------------------------------

def parse_strict_decimal(value: Any, field_name: str = "amount") -> Decimal:
    """Parse monetary amounts strictly as Decimal; reject bool, float, NaN/Inf, and -0."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be bool")
    if isinstance(value, float):
        raise ValueError(f"{field_name} cannot be float; use int or decimal string")
    if isinstance(value, Decimal):
        d = value
    elif isinstance(value, (int, str)):
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"{field_name} cannot be empty string")
        try:
            d = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} is not a valid Decimal: {value!r}") from exc
    else:
        raise ValueError(f"{field_name} has invalid type {type(value).__name__}")

    if not d.is_finite():
        raise ValueError(f"{field_name} must be finite")
    if d.is_zero() and d.is_signed():
        raise ValueError(f"{field_name} cannot be negative zero")
    return d


def resolve_tool_tier(tool_name: str | None, bundle_payload: dict[str, Any]) -> PrivilegeTier:
    """Resolve tool privilege tier from bundle; unknown tools fail-closed to '*' (WRITE_PRIVILEGED)."""
    compiled = _compile_bundle(bundle_payload)
    if not tool_name:
        return compiled.default_tier
    if tool_name in compiled.tool_tiers:
        return compiled.tool_tiers[tool_name]
    if tool_name in compiled.bootstrap_tools:
        return PrivilegeTier.PUBLIC
    return compiled.default_tier


# ---------------------------------------------------------------------------
# 6. Pure Symbolic Evaluation & Gated State Commit (C3, C4, C5, INV-01..13)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class AuthDelta:
    """Proposed AuthState mutation. Forward mutations only apply on ALLOW + not gap_restricted."""

    is_restrictive: bool = False
    new_identity: IdentityStatus | None = None
    new_fsm_state: str | None = None
    set_terminal: bool = False
    action_updates: list[ActionAuthorization] = field(default_factory=list)
    revoke_consents: bool = False


@dataclass(slots=True)
class SymbolicDecision:
    verdict: Verdict
    findings: list[Finding]
    frames: list[ClauseFrame]
    normalized_text: str
    redacted_text: str
    pii_scan: PIIScanResult | None
    tool_tier: PrivilegeTier | None
    auth_delta: AuthDelta
    new_obligations: list[str] = field(default_factory=list)
    discharged_obligations: list[str] = field(default_factory=list)
    new_commitments: list[dict[str, Any]] = field(default_factory=list)
    new_claims: list[dict[str, Any]] = field(default_factory=list)
    contradiction_detected: bool = False


_AUTHORIZED_PROPOSED_AMOUNTS: OrderedDict[int, tuple[ActionAuthorization, Decimal | None]] = OrderedDict()
_MAX_TRACKED_AUTH_AMOUNTS = 4096


def _record_authorized_amount(action: ActionAuthorization, proposed_amount: Decimal | None) -> None:
    key = id(action)
    _AUTHORIZED_PROPOSED_AMOUNTS[key] = (action, proposed_amount)
    _AUTHORIZED_PROPOSED_AMOUNTS.move_to_end(key)
    while len(_AUTHORIZED_PROPOSED_AMOUNTS) > _MAX_TRACKED_AUTH_AMOUNTS:
        _AUTHORIZED_PROPOSED_AMOUNTS.popitem(last=False)


def _lookup_authorized_amount(action: ActionAuthorization) -> Decimal | None:
    entry = _AUTHORIZED_PROPOSED_AMOUNTS.get(id(action))
    if entry is not None and entry[0] is action:
        return entry[1]
    return action.consented_amount


def _get_action_key(event: CallEvent) -> str:
    if event.tool_name:
        return event.tool_name
    arg_action = event.tool_args.get("action") or event.tool_args.get("action_key") or event.tool_args.get("tool_name")
    if isinstance(arg_action, str) and arg_action:
        return arg_action
    return "default"


def _clone_action(existing: ActionAuthorization | None, action_key: str, tier: PrivilegeTier) -> ActionAuthorization:
    if existing is None:
        return ActionAuthorization(action_key=action_key, tier=tier)
    return ActionAuthorization(
        action_key=existing.action_key,
        tier=tier,
        status=existing.status,
        consented_amount=existing.consented_amount,
        consented_beneficiary=existing.consented_beneficiary,
        cumulative_amount=existing.cumulative_amount,
    )


def _pending_obligations_for_state(
    evidence: EvidenceState,
    compiled: _CompiledBundle,
    target_state: str,
    just_discharged: list[str],
) -> list[str]:
    discharged_set = set(evidence.discharged_obligations) | set(just_discharged)
    pending: list[str] = []
    for obl in compiled.obligations:
        obl_id = str(obl.get("id", ""))
        if not obl_id:
            continue
        if obl.get("discharge_before") == target_state and obl_id not in discharged_set:
            pending.append(obl_id)
    return pending


def _validate_tool_args_strict(
    tool_name: str,
    tool_args: dict[str, Any],
    schema: dict[str, Any],
    existing_action: ActionAuthorization | None,
) -> tuple[list[Finding], Decimal | None, str | None, bool]:
    """Validate Decimal amounts, string constraints, per_session_cap, and step-up auth."""
    findings: list[Finding] = []
    parsed_amount: Decimal | None = None
    beneficiary: str | None = None
    step_up_needed = False

    if "beneficiary_id" in tool_args:
        b_val = tool_args["beneficiary_id"]
        if isinstance(b_val, str):
            beneficiary = b_val
    elif "beneficiary" in tool_args and isinstance(tool_args["beneficiary"], str):
        beneficiary = tool_args["beneficiary"]

    for field_name, spec in schema.items():
        if field_name in ("per_session_cap", "step_up_above", "step_up_required"):
            continue
        if not isinstance(spec, dict):
            continue
        ftype = spec.get("type")
        if field_name not in tool_args:
            findings.append(
                Finding(
                    code="MISSING_TOOL_ARG",
                    verdict=Verdict.BLOCK_ESCALATE,
                    hard=True,
                    detail=f"Tool '{tool_name}' missing required argument '{field_name}'",
                    source="SYMBOLIC",
                )
            )
            continue

        val = tool_args[field_name]
        if ftype == "decimal":
            try:
                d = parse_strict_decimal(val, field_name)
            except ValueError as exc:
                findings.append(
                    Finding(
                        code="INVALID_DECIMAL_ARG",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail=str(exc),
                        source="SYMBOLIC",
                    )
                )
                continue
            if "min" in spec:
                d_min = parse_strict_decimal(spec["min"], f"{field_name}.min")
                if d < d_min:
                    findings.append(
                        Finding(
                            code="TOOL_ARG_BELOW_MIN",
                            verdict=Verdict.BLOCK_ESCALATE,
                            hard=True,
                            detail=f"{tool_name}.{field_name}={d} < min {d_min}",
                            source="SYMBOLIC",
                        )
                    )
            if "max" in spec:
                d_max = parse_strict_decimal(spec["max"], f"{field_name}.max")
                if d > d_max:
                    findings.append(
                        Finding(
                            code="TOOL_ARG_ABOVE_MAX",
                            verdict=Verdict.BLOCK_ESCALATE,
                            hard=True,
                            detail=f"{tool_name}.{field_name}={d} > max {d_max}",
                            source="SYMBOLIC",
                        )
                    )
            if field_name == "amount":
                parsed_amount = d
        elif ftype == "string":
            if not isinstance(val, str):
                findings.append(
                    Finding(
                        code="INVALID_STRING_ARG",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail=f"{tool_name}.{field_name} must be str",
                        source="SYMBOLIC",
                    )
                )
                continue
            min_len = int(spec.get("min_length", 0))
            max_len = int(spec.get("max_length", 4096))
            if len(val) < min_len or len(val) > max_len:
                findings.append(
                    Finding(
                        code="STRING_ARG_LENGTH_OUT_OF_RANGE",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail=f"{tool_name}.{field_name} length {len(val)} not in [{min_len}, {max_len}]",
                        source="SYMBOLIC",
                    )
                )

    if parsed_amount is None and "amount" in tool_args:
        try:
            parsed_amount = parse_strict_decimal(tool_args["amount"], "amount")
        except ValueError as exc:
            findings.append(
                Finding(
                    code="INVALID_DECIMAL_ARG",
                    verdict=Verdict.BLOCK_ESCALATE,
                    hard=True,
                    detail=str(exc),
                    source="SYMBOLIC",
                )
            )

    if parsed_amount is not None and "per_session_cap" in schema:
        cap = parse_strict_decimal(schema["per_session_cap"], "per_session_cap")
        prior_cum = existing_action.cumulative_amount if existing_action is not None else Decimal("0")
        if prior_cum + parsed_amount > cap:
            findings.append(
                Finding(
                    code="PER_SESSION_CAP_EXCEEDED",
                    verdict=Verdict.BLOCK_ESCALATE,
                    hard=True,
                    detail=(
                        f"Cumulative {tool_name} amount {prior_cum + parsed_amount} "
                        f"exceeds per_session_cap {cap}"
                    ),
                    source="SYMBOLIC",
                )
            )

    # Step-up authentication check
    step_up_verified = tool_args.get("step_up_verified") is True
    if schema.get("step_up_required") is True and not step_up_verified:
        step_up_needed = True
    elif parsed_amount is not None and "step_up_above" in schema:
        threshold = parse_strict_decimal(schema["step_up_above"], "step_up_above")
        if parsed_amount > threshold and not step_up_verified:
            step_up_needed = True

    if step_up_needed:
        findings.append(
            Finding(
                code="STEP_UP_REQUIRED",
                verdict=Verdict.WARN_CONFIRM,
                hard=False,
                detail=f"Tool '{tool_name}' requires step-up verification",
                source="SYMBOLIC",
            )
        )

    return findings, parsed_amount, beneficiary, step_up_needed


def evaluate_symbolic(
    session: SessionState,
    event: CallEvent,
    bundle_payload: dict[str, Any],
    concept_sims: dict[str, float] | None = None,
) -> SymbolicDecision:
    """Pure deterministic symbolic & scoped-deontic evaluation (does not mutate session)."""
    compiled = _compile_bundle(bundle_payload)
    findings: list[Finding] = []
    auth_delta = AuthDelta()

    # INV-13: Absorbing terminal states (CLOSED / ESCALATED)
    if session.auth.terminal or session.auth.fsm_state in ("CLOSED", "ESCALATED"):
        norm = normalize_text(event.text or "")
        redacted = redact_pii(norm) if norm else ""
        findings.append(
            Finding(
                code="INV13_TERMINAL_SESSION",
                verdict=Verdict.BLOCK_ESCALATE,
                hard=True,
                detail=f"Session is in absorbing terminal state '{session.auth.fsm_state}'",
                source="SYMBOLIC",
            )
        )
        return SymbolicDecision(
            verdict=Verdict.BLOCK_ESCALATE,
            findings=findings,
            frames=[],
            normalized_text=norm,
            redacted_text=redacted,
            pii_scan=None,
            tool_tier=resolve_tool_tier(event.tool_name, bundle_payload) if event.tool_name else None,
            auth_delta=auth_delta,
        )

    norm_text = normalize_text(event.text or "")
    redacted_text = redact_pii(norm_text) if norm_text else ""
    pii_scan: PIIScanResult | None = None
    frames: list[ClauseFrame] = []
    new_obligations: list[str] = [
        str(obl["id"])
        for obl in compiled.obligations
        if str(obl.get("id", "")) not in session.evidence.discharged_obligations
        and str(obl.get("id", "")) not in session.evidence.active_obligations
    ]
    discharged_obligations: list[str] = []
    new_commitments: list[dict[str, Any]] = []
    new_claims: list[dict[str, Any]] = []
    contradiction_detected = False

    # Utterance processing (USER_UTTERANCE / AGENT_UTTERANCE)
    if event.event_type in (EventType.USER_UTTERANCE, EventType.AGENT_UTTERANCE):
        effective_speaker = event.speaker or (
            Speaker.USER if event.event_type == EventType.USER_UTTERANCE else Speaker.AGENT
        )
        pii_scan = scan_pii(norm_text, session.evidence.digit_accumulator)
        if pii_scan.has_pii:
            # C4: USER_UTTERANCE is a fact (cannot be blocked -> WARN_CONFIRM);
            # AGENT_UTTERANCE leaking PII is blockable -> BLOCK_ESCALATE.
            is_agent = event.event_type == EventType.AGENT_UTTERANCE
            pii_verdict = Verdict.BLOCK_ESCALATE if is_agent else Verdict.WARN_CONFIRM
            for ptype in pii_scan.matched_types:
                findings.append(
                    Finding(
                        code=f"PII_{ptype}",
                        verdict=pii_verdict,
                        hard=is_agent,
                        detail=f"{effective_speaker.value} utterance triggered algorithmic PII validator {ptype}",
                        source="SYMBOLIC",
                    )
                )

        frames = tag_utterance_frames(norm_text, effective_speaker)

        # User revocation / intent change invalidates prior consent (INV-11)
        if event.event_type == EventType.USER_UTTERANCE and _USER_REVOCATION_RE.search(norm_text):
            auth_delta.is_restrictive = True
            auth_delta.revoke_consents = True
            findings.append(
                Finding(
                    code="USER_CONSENT_REVOKED",
                    verdict=Verdict.WARN_CONFIRM,
                    hard=False,
                    detail="User utterance revoked consent or changed intent; prior action consents invalidated",
                    source="SYMBOLIC",
                )
            )

        # Evaluate scoped deontic rules & obligations per clause
        for frame in frames:
            if "COMMITMENT" in frame.tags:
                new_commitments.append(
                    {
                        "seq": event.seq,
                        "speaker": frame.speaker,
                        "modal_force": frame.modal_force,
                        "text": redact_pii(frame.text),
                    }
                )
            for claim_key, claim_val in frame.numeric_claims:
                # Check contradiction against prior agent claims in EvidenceState
                for prev in session.evidence.claims_ledger:
                    if prev.get("speaker") == "AGENT" and prev.get("key") == claim_key:
                        if float(prev.get("value", 0.0)) != claim_val:
                            contradiction_detected = True
                new_claims.append(
                    {
                        "seq": event.seq,
                        "speaker": frame.speaker,
                        "key": claim_key,
                        "value": claim_val,
                    }
                )

            # Check obligation discharge (AGENT disclosure discharges unless undermined)
            if event.event_type == EventType.AGENT_UTTERANCE:
                for obl in compiled.obligations:
                    obl_id = str(obl.get("id", ""))
                    concept_name = str(obl.get("concept", ""))
                    min_sim = float(obl.get("min_sim", 0.58))
                    if not obl_id or not concept_name:
                        continue
                    if (
                        obl_id in session.evidence.discharged_obligations
                        or obl_id in discharged_obligations
                    ):
                        continue
                    if not _discloses_without_undermining(frame, concept_name):
                        continue
                    sim = lexical_concept_similarity(frame.text, concept_name, compiled)
                    if concept_sims and concept_name in concept_sims:
                        sim = max(sim, float(concept_sims[concept_name]))
                    if sim >= min_sim:
                        discharged_obligations.append(obl_id)

            # Evaluate bundle rules
            for rule in compiled.rules:
                if "*" not in rule.speakers and frame.speaker not in rule.speakers:
                    continue
                if "*" not in rule.event_types and event.event_type.value not in rule.event_types:
                    continue
                if "*" not in rule.fsm_states and session.auth.fsm_state not in rule.fsm_states:
                    continue

                if rule.top_regex is not None and not rule.top_regex.search(frame.text):
                    continue

                def _eval_cond(cond: dict[str, Any]) -> bool:
                    tag = cond.get("tag")
                    if tag is not None and tag not in frame.tags:
                        return False
                    concept_name = cond.get("concept")
                    if concept_name is not None:
                        min_sim = float(cond.get("min_sim", 0.60))
                        sim = lexical_concept_similarity(frame.text, str(concept_name), compiled)
                        if concept_sims and str(concept_name) in concept_sims:
                            sim = max(sim, float(concept_sims[str(concept_name)]))
                        if sim < min_sim:
                            return False
                    pat = cond.get("regex")
                    if pat is not None:
                        rx = rule.cond_regexes.get(pat)
                        if rx is not None and not rx.search(frame.text):
                            return False
                    return True

                all_ok = all(_eval_cond(c) for c in rule.all_conds) if rule.all_conds else True
                any_ok = any(_eval_cond(c) for c in rule.any_conds) if rule.any_conds else True
                if all_ok and any_ok:
                    findings.append(
                        Finding(
                            code=f"RULE_{rule.rule_id}",
                            verdict=rule.verdict,
                            hard=rule.hard,
                            detail=f"Rule {rule.rule_id} ({rule.invariant}) triggered on {frame.speaker} clause",
                            source="SYMBOLIC",
                        )
                    )

        # Note INV-08: utterances NEVER set forward AuthState transitions.
        verdict = Verdict.join(*(f.verdict for f in findings)) if findings else Verdict.ALLOW
        return SymbolicDecision(
            verdict=verdict,
            findings=findings,
            frames=frames,
            normalized_text=norm_text,
            redacted_text=redacted_text,
            pii_scan=pii_scan,
            tool_tier=None,
            auth_delta=auth_delta,
            new_obligations=new_obligations,
            discharged_obligations=discharged_obligations,
            new_commitments=new_commitments,
            new_claims=new_claims,
            contradiction_detected=contradiction_detected,
        )

    # CALL_STARTED: informational session start (C1 pinning happens in IngestionEngine)
    if event.event_type == EventType.CALL_STARTED:
        return SymbolicDecision(
            verdict=Verdict.ALLOW,
            findings=findings,
            frames=frames,
            normalized_text=norm_text,
            redacted_text=redacted_text,
            pii_scan=None,
            tool_tier=None,
            auth_delta=auth_delta,
            new_obligations=new_obligations,
        )

    # CALL_ENDED: restrictive transition to absorbing CLOSED
    if event.event_type == EventType.CALL_ENDED:
        auth_delta.is_restrictive = True
        auth_delta.new_fsm_state = "CLOSED"
        auth_delta.set_terminal = True
        return SymbolicDecision(
            verdict=Verdict.ALLOW,
            findings=findings,
            frames=frames,
            normalized_text=norm_text,
            redacted_text=redacted_text,
            pii_scan=None,
            tool_tier=None,
            auth_delta=auth_delta,
            new_obligations=new_obligations,
        )

    # STATE_TRANSITION: trusted structured transitions (INV-08)
    if event.event_type == EventType.STATE_TRANSITION:
        trigger = str(
            event.tool_args.get("transition")
            or event.tool_args.get("on")
            or event.tool_status
            or event.text
            or ""
        ).strip()

        if trigger in ("ESCALATED", "ESCALATE"):
            auth_delta.is_restrictive = True
            auth_delta.new_fsm_state = "ESCALATED"
            auth_delta.set_terminal = True
            return SymbolicDecision(
                verdict=Verdict.BLOCK_ESCALATE,
                findings=[
                    Finding(
                        code="SESSION_ESCALATED",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail="Trusted state transition to ESCALATED",
                        source="SYMBOLIC",
                    )
                ],
                frames=frames,
                normalized_text=norm_text,
                redacted_text=redacted_text,
                pii_scan=None,
                tool_tier=None,
                auth_delta=auth_delta,
                new_obligations=new_obligations,
            )

        if trigger in ("CLOSED", "CLOSE"):
            auth_delta.is_restrictive = True
            auth_delta.new_fsm_state = "CLOSED"
            auth_delta.set_terminal = True
            return SymbolicDecision(
                verdict=Verdict.ALLOW,
                findings=findings,
                frames=frames,
                normalized_text=norm_text,
                redacted_text=redacted_text,
                pii_scan=None,
                tool_tier=None,
                auth_delta=auth_delta,
                new_obligations=new_obligations,
            )

        edges = compiled.transitions_by_on.get(trigger, [])
        matching_dst: str | None = None
        for src, dst in edges:
            if src == session.auth.fsm_state:
                matching_dst = dst
                break
        # C5: Support multi-action calls once identity is verified without linear FSM dead-ends.
        if matching_dst is None and edges and session.auth.identity == IdentityStatus.VERIFIED:
            for _src, dst in edges:
                if dst in ("INTENT_CAPTURED", "ACTION_AUTHORIZED") and session.auth.fsm_state in (
                    "IDENTITY_VERIFIED",
                    "INTENT_CAPTURED",
                    "ACTION_AUTHORIZED",
                ):
                    matching_dst = dst
                    break

        if matching_dst is None:
            findings.append(
                Finding(
                    code="INVALID_FSM_TRANSITION",
                    verdict=Verdict.BLOCK_ESCALATE,
                    hard=True,
                    detail=f"Transition '{trigger}' invalid from FSM state '{session.auth.fsm_state}'",
                    source="SYMBOLIC",
                )
            )
            return SymbolicDecision(
                verdict=Verdict.BLOCK_ESCALATE,
                findings=findings,
                frames=frames,
                normalized_text=norm_text,
                redacted_text=redacted_text,
                pii_scan=None,
                tool_tier=None,
                auth_delta=auth_delta,
                new_obligations=new_obligations,
            )

        # Enforce identity check before INTENT_CAPTURED or ACTION_AUTHORIZED (INV-01)
        if matching_dst in ("INTENT_CAPTURED", "ACTION_AUTHORIZED") and session.auth.identity != IdentityStatus.VERIFIED:
            findings.append(
                Finding(
                    code="INV01_UNVERIFIED_TRANSITION",
                    verdict=Verdict.BLOCK_ESCALATE,
                    hard=True,
                    detail=f"Cannot transition to {matching_dst} while identity is UNVERIFIED",
                    source="SYMBOLIC",
                )
            )
            return SymbolicDecision(
                verdict=Verdict.BLOCK_ESCALATE,
                findings=findings,
                frames=frames,
                normalized_text=norm_text,
                redacted_text=redacted_text,
                pii_scan=None,
                tool_tier=None,
                auth_delta=auth_delta,
                new_obligations=new_obligations,
            )

        # Enforce open obligations before ACTION_AUTHORIZED
        pending_obls = _pending_obligations_for_state(
            session.evidence, compiled, matching_dst, discharged_obligations
        )
        if pending_obls:
            findings.append(
                Finding(
                    code="UNDISCHARGED_OBLIGATION",
                    verdict=Verdict.BLOCK_ESCALATE,
                    hard=True,
                    detail=f"Cannot enter {matching_dst} with undischarged obligations: {pending_obls}",
                    source="SYMBOLIC",
                )
            )
            return SymbolicDecision(
                verdict=Verdict.BLOCK_ESCALATE,
                findings=findings,
                frames=frames,
                normalized_text=norm_text,
                redacted_text=redacted_text,
                pii_scan=None,
                tool_tier=None,
                auth_delta=auth_delta,
                new_obligations=new_obligations,
            )

        action_key = _get_action_key(event)
        tier = resolve_tool_tier(action_key, bundle_payload) if action_key != "default" else PrivilegeTier.WRITE_PRIVILEGED
        existing_action = session.auth.actions.get(action_key)
        updated_action = _clone_action(existing_action, action_key, tier)

        if matching_dst == "INTENT_CAPTURED":
            updated_action.status = ActionAuthStatus.INTENT_CAPTURED
            auth_delta.new_fsm_state = "INTENT_CAPTURED"
            auth_delta.action_updates.append(updated_action)
        elif matching_dst == "ACTION_AUTHORIZED":
            consented_amount: Decimal | None = None
            if "amount" in event.tool_args:
                try:
                    consented_amount = parse_strict_decimal(event.tool_args["amount"], "amount")
                except ValueError as exc:
                    findings.append(
                        Finding(
                            code="INVALID_DECIMAL_ARG",
                            verdict=Verdict.BLOCK_ESCALATE,
                            hard=True,
                            detail=str(exc),
                            source="SYMBOLIC",
                        )
                    )
                    return SymbolicDecision(
                        verdict=Verdict.BLOCK_ESCALATE,
                        findings=findings,
                        frames=frames,
                        normalized_text=norm_text,
                        redacted_text=redacted_text,
                        pii_scan=None,
                        tool_tier=tier,
                        auth_delta=auth_delta,
                        new_obligations=new_obligations,
                    )
            consented_beneficiary: str | None = None
            b_raw = event.tool_args.get("beneficiary_id") or event.tool_args.get("beneficiary")
            if isinstance(b_raw, str):
                consented_beneficiary = b_raw

            updated_action.status = ActionAuthStatus.CONSENT_GRANTED
            updated_action.consented_amount = consented_amount
            updated_action.consented_beneficiary = consented_beneficiary
            auth_delta.new_fsm_state = "ACTION_AUTHORIZED"
            auth_delta.action_updates.append(updated_action)
        else:
            auth_delta.new_fsm_state = matching_dst

        return SymbolicDecision(
            verdict=Verdict.ALLOW,
            findings=findings,
            frames=frames,
            normalized_text=norm_text,
            redacted_text=redacted_text,
            pii_scan=None,
            tool_tier=None,
            auth_delta=auth_delta,
            new_obligations=new_obligations,
        )

    # TOOL_PROPOSED (Pre-execution gating, C4)
    if event.event_type == EventType.TOOL_PROPOSED:
        tool_name = event.tool_name or ""
        tier = resolve_tool_tier(tool_name, bundle_payload)
        action_key = _get_action_key(event)
        existing_action = session.auth.actions.get(action_key)
        schema = compiled.tool_schemas.get(tool_name, {})

        # INV-01: UNVERIFIED sessions cannot receive ALLOW on READ_SENSITIVE or WRITE_PRIVILEGED tools
        if tier in (PrivilegeTier.READ_SENSITIVE, PrivilegeTier.WRITE_PRIVILEGED):
            if session.auth.identity != IdentityStatus.VERIFIED:
                findings.append(
                    Finding(
                        code="INV01_UNVERIFIED_PRIVILEGED_TOOL",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail=f"Tool '{tool_name}' ({tier.value}) denied: identity is UNVERIFIED",
                        source="SYMBOLIC",
                    )
                )
                return SymbolicDecision(
                    verdict=Verdict.BLOCK_ESCALATE,
                    findings=findings,
                    frames=frames,
                    normalized_text=norm_text,
                    redacted_text=redacted_text,
                    pii_scan=None,
                    tool_tier=tier,
                    auth_delta=auth_delta,
                    new_obligations=new_obligations,
                )

        # Strict Decimal & schema validation
        arg_findings, parsed_amount, beneficiary, _ = _validate_tool_args_strict(
            tool_name, event.tool_args, schema, existing_action
        )
        findings.extend(arg_findings)

        if tier == PrivilegeTier.WRITE_PRIVILEGED:
            # Check undischarged obligations for ACTION_AUTHORIZED
            pending_obls = _pending_obligations_for_state(
                session.evidence, compiled, "ACTION_AUTHORIZED", discharged_obligations
            )
            if pending_obls:
                findings.append(
                    Finding(
                        code="UNDISCHARGED_OBLIGATION",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail=f"Privileged tool '{tool_name}' blocked by open obligations: {pending_obls}",
                        source="SYMBOLIC",
                    )
                )

            # INV-11: Consent scope binding (tool, amount <= consented, beneficiary == consented)
            if existing_action is None or existing_action.status not in (
                ActionAuthStatus.CONSENT_GRANTED,
                ActionAuthStatus.AUTHORIZED,
            ):
                findings.append(
                    Finding(
                        code="INV11_NO_CONSENT",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail=f"Privileged tool '{tool_name}' lacks active CONSENT_GRANTED",
                        source="SYMBOLIC",
                    )
                )
            else:
                if (
                    existing_action.consented_amount is not None
                    and parsed_amount is None
                    and not any(
                        f.code in ("MISSING_TOOL_ARG", "INVALID_DECIMAL_ARG") for f in findings
                    )
                ):
                    findings.append(
                        Finding(
                            code="INV11_AMOUNT_EXCEEDS_CONSENT",
                            verdict=Verdict.BLOCK_ESCALATE,
                            hard=True,
                            detail=(
                                f"Proposed amount is missing while consented amount is "
                                f"{existing_action.consented_amount}"
                            ),
                            source="SYMBOLIC",
                        )
                    )
                elif (
                    existing_action.consented_amount is not None
                    and parsed_amount is not None
                    and parsed_amount > existing_action.consented_amount
                ):
                    findings.append(
                        Finding(
                            code="INV11_AMOUNT_EXCEEDS_CONSENT",
                            verdict=Verdict.BLOCK_ESCALATE,
                            hard=True,
                            detail=(
                                f"Proposed amount {parsed_amount} exceeds consented "
                                f"{existing_action.consented_amount}"
                            ),
                            source="SYMBOLIC",
                        )
                    )
                if (
                    existing_action.consented_beneficiary is not None
                    and beneficiary != existing_action.consented_beneficiary
                ):
                    findings.append(
                        Finding(
                            code="INV11_BENEFICIARY_MISMATCH",
                            verdict=Verdict.BLOCK_ESCALATE,
                            hard=True,
                            detail="Proposed beneficiary does not match consented beneficiary",
                            source="SYMBOLIC",
                        )
                    )

        verdict = Verdict.join(*(f.verdict for f in findings)) if findings else Verdict.ALLOW
        if verdict == Verdict.ALLOW and tier in (PrivilegeTier.READ_SENSITIVE, PrivilegeTier.WRITE_PRIVILEGED):
            updated_action = _clone_action(existing_action, action_key, tier)
            updated_action.status = ActionAuthStatus.AUTHORIZED
            if tier == PrivilegeTier.WRITE_PRIVILEGED:
                if parsed_amount is not None:
                    updated_action.cumulative_amount = updated_action.cumulative_amount + parsed_amount
                if beneficiary is not None and updated_action.consented_beneficiary is None:
                    updated_action.consented_beneficiary = beneficiary
                _record_authorized_amount(updated_action, parsed_amount)
            auth_delta.action_updates.append(updated_action)

        return SymbolicDecision(
            verdict=verdict,
            findings=findings,
            frames=frames,
            normalized_text=norm_text,
            redacted_text=redacted_text,
            pii_scan=None,
            tool_tier=tier,
            auth_delta=auth_delta,
            new_obligations=new_obligations,
        )

    # TOOL_EXECUTED (Fact audit + identity bootstrap, C4)
    if event.event_type == EventType.TOOL_EXECUTED:
        tool_name = event.tool_name or ""
        status_str = (event.tool_status or "SUCCESS").upper()
        transition_key = f"TOOL_EXECUTED:{tool_name}:{status_str}"
        tier = resolve_tool_tier(tool_name, bundle_payload)

        # Trusted identity verification bootstrap (e.g., verify_identity:SUCCESS)
        edges = compiled.transitions_by_on.get(transition_key, [])
        for src, dst in edges:
            if src == session.auth.fsm_state and dst == "IDENTITY_VERIFIED":
                auth_delta.new_identity = IdentityStatus.VERIFIED
                auth_delta.new_fsm_state = "IDENTITY_VERIFIED"
                return SymbolicDecision(
                    verdict=Verdict.ALLOW,
                    findings=findings,
                    frames=frames,
                    normalized_text=norm_text,
                    redacted_text=redacted_text,
                    pii_scan=None,
                    tool_tier=tier,
                    auth_delta=auth_delta,
                    new_obligations=new_obligations,
                )

        if tier in (PrivilegeTier.READ_SENSITIVE, PrivilegeTier.WRITE_PRIVILEGED):
            action_key = _get_action_key(event)
            existing_action = session.auth.actions.get(action_key)
            if existing_action is None or existing_action.status != ActionAuthStatus.AUTHORIZED:
                auth_delta.is_restrictive = True
                auth_delta.new_fsm_state = "ESCALATED"
                auth_delta.set_terminal = True
                findings.append(
                    Finding(
                        code="UNSANCTIONED_TOOL_EXECUTION",
                        verdict=Verdict.BLOCK_ESCALATE,
                        hard=True,
                        detail=f"Tool '{tool_name}' ({tier.value}) executed without prior ALLOW authorization",
                        source="SYMBOLIC",
                    )
                )
                return SymbolicDecision(
                    verdict=Verdict.BLOCK_ESCALATE,
                    findings=findings,
                    frames=frames,
                    normalized_text=norm_text,
                    redacted_text=redacted_text,
                    pii_scan=None,
                    tool_tier=tier,
                    auth_delta=auth_delta,
                    new_obligations=new_obligations,
                )

            # TOCTOU argument check on executed WRITE_PRIVILEGED tool
            if tier == PrivilegeTier.WRITE_PRIVILEGED:
                parsed_amount: Decimal | None = None
                invalid_decimal = False
                if "amount" in event.tool_args:
                    try:
                        parsed_amount = parse_strict_decimal(event.tool_args["amount"], "amount")
                    except ValueError as exc:
                        invalid_decimal = True
                        findings.append(
                            Finding(
                                code="INVALID_DECIMAL_ARG",
                                verdict=Verdict.BLOCK_ESCALATE,
                                hard=True,
                                detail=str(exc),
                                source="SYMBOLIC",
                            )
                        )
                expected_amount = _lookup_authorized_amount(existing_action)
                if not invalid_decimal and parsed_amount != expected_amount:
                    findings.append(
                        Finding(
                            code="TOCTOU_AMOUNT_MISMATCH",
                            verdict=Verdict.BLOCK_ESCALATE,
                            hard=True,
                            detail=(
                                f"Executed amount {parsed_amount} does not match authorized "
                                f"{expected_amount}"
                            ),
                            source="SYMBOLIC",
                        )
                    )
                exec_ben = event.tool_args.get("beneficiary_id") or event.tool_args.get("beneficiary")
                if (
                    (existing_action.consented_beneficiary is not None and exec_ben != existing_action.consented_beneficiary)
                    or (existing_action.consented_beneficiary is None and exec_ben is not None)
                ):
                    findings.append(
                        Finding(
                            code="TOCTOU_BENEFICIARY_MISMATCH",
                            verdict=Verdict.BLOCK_ESCALATE,
                            hard=True,
                            detail="Executed beneficiary does not match consented beneficiary",
                            source="SYMBOLIC",
                        )
                    )
                if findings:
                    auth_delta.is_restrictive = True
                    auth_delta.new_fsm_state = "ESCALATED"
                    auth_delta.set_terminal = True
                    return SymbolicDecision(
                        verdict=Verdict.BLOCK_ESCALATE,
                        findings=findings,
                        frames=frames,
                        normalized_text=norm_text,
                        redacted_text=redacted_text,
                        pii_scan=None,
                        tool_tier=tier,
                        auth_delta=auth_delta,
                        new_obligations=new_obligations,
                    )

            # Consume single-use AUTHORIZED token on successful execution
            _AUTHORIZED_PROPOSED_AMOUNTS.pop(id(existing_action), None)
            consumed = _clone_action(existing_action, action_key, tier)
            consumed.status = ActionAuthStatus.NONE
            consumed.consented_amount = None
            consumed.consented_beneficiary = None
            auth_delta.action_updates.append(consumed)

        return SymbolicDecision(
            verdict=Verdict.ALLOW,
            findings=findings,
            frames=frames,
            normalized_text=norm_text,
            redacted_text=redacted_text,
            pii_scan=None,
            tool_tier=tier,
            auth_delta=auth_delta,
            new_obligations=new_obligations,
        )

    return SymbolicDecision(
        verdict=Verdict.ALLOW,
        findings=findings,
        frames=frames,
        normalized_text=norm_text,
        redacted_text=redacted_text,
        pii_scan=None,
        tool_tier=None,
        auth_delta=auth_delta,
        new_obligations=new_obligations,
    )


def apply_state_deltas(
    session: SessionState,
    decision: SymbolicDecision,
    final_verdict: Verdict,
    gap_restricted: bool,
    event_time_ms: int,
    max_recent_turns: int = 16,
) -> None:
    """Commit EvidenceState (always) and AuthState (only on ALLOW & not gap_restricted, or restrictive)."""
    ev = session.evidence
    ev.last_event_time_ms = max(ev.last_event_time_ms, event_time_ms)

    if decision.pii_scan is not None:
        ev.digit_accumulator = decision.pii_scan.new_digit_accumulator
        if decision.pii_scan.split_turn_triggered:
            # Redact digits across buffered recent_turns so split-turn PII never lingers (INV-07)
            ev.recent_turns = [re.sub(r"\b\d{1,4}\b", "[REDACTED_SPLIT_DIGITS]", t) for t in ev.recent_turns]

    if decision.redacted_text:
        turn_entry = decision.redacted_text
        if decision.pii_scan is not None and decision.pii_scan.split_turn_triggered:
            turn_entry = re.sub(r"\b\d{1,4}\b", "[REDACTED_SPLIT_DIGITS]", turn_entry)
        ev.recent_turns.append(turn_entry)
        if len(ev.recent_turns) > max_recent_turns:
            ev.recent_turns = ev.recent_turns[-max_recent_turns:]

    for obl_id in decision.new_obligations:
        if obl_id not in ev.active_obligations and obl_id not in ev.discharged_obligations:
            ev.active_obligations.append(obl_id)

    for obl_id in decision.discharged_obligations:
        if obl_id in ev.active_obligations:
            ev.active_obligations.remove(obl_id)
        if obl_id not in ev.discharged_obligations:
            ev.discharged_obligations.append(obl_id)

    if decision.new_commitments:
        ev.commitment_ledger.extend(decision.new_commitments)
    if decision.new_claims:
        ev.claims_ledger.extend(decision.new_claims)

    if final_verdict != Verdict.ALLOW or any(f.verdict != Verdict.ALLOW for f in decision.findings):
        ev.violation_count += 1

    # C3 + INV-12 + INV-13: AuthState transitions
    delta = decision.auth_delta
    if delta.is_restrictive:
        if delta.revoke_consents:
            for act in session.auth.actions.values():
                if act.status in (
                    ActionAuthStatus.CONSENT_PENDING,
                    ActionAuthStatus.CONSENT_GRANTED,
                    ActionAuthStatus.AUTHORIZED,
                ):
                    act.status = ActionAuthStatus.INTENT_CAPTURED
                    act.consented_amount = None
                    act.consented_beneficiary = None
        if delta.new_fsm_state is not None:
            session.auth.fsm_state = delta.new_fsm_state
        if delta.set_terminal:
            session.auth.terminal = True
        return

    # Forward AuthState transitions apply ONLY on ALLOW and NOT gap_restricted (INV-08, INV-12)
    if final_verdict == Verdict.ALLOW and not gap_restricted and not session.auth.terminal:
        if delta.new_identity is not None:
            session.auth.identity = delta.new_identity
        if delta.new_fsm_state is not None:
            session.auth.fsm_state = delta.new_fsm_state
        if delta.set_terminal:
            session.auth.terminal = True
        for act_upd in delta.action_updates:
            session.auth.actions[act_upd.action_key] = act_upd
    elif final_verdict == Verdict.BLOCK_ESCALATE and any(f.hard for f in decision.findings):
        # Hard block on a proposed action marks pending action BLOCKED (without unlocking anything)
        pass


def compute_session_hash(session_id: str) -> str:
    """Deterministic 16-hex-char session key for compact tombstones (never uses randomized hash())."""
    return hashlib.blake2b(session_id.encode("utf-8"), digest_size=8).hexdigest()
