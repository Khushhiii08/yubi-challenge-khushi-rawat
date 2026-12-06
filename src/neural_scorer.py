from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
import hashlib
import hmac
import io
import json
import math
from pathlib import Path
import re
from typing import Any, Callable

import numpy as np

from .arbiter import NeuralEvaluation
from .models import (
    ActionAuthStatus,
    CallEvent,
    EventType,
    NeuralStatus,
    SessionState,
    Speaker,
)
from .symbolic_engine import ClauseFrame, normalize_text, tag_utterance_frames


ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
EMBED_DIM = 50
SIF_A = 1e-3
OOV_PROB = 1e-5
_MAX_CUSUM = 6.0
_CUSUM_SLACK = 0.28
_CUSUM_GAIN = 5.4

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_SHA256_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{64})(?:\s+\*?(.+?))?\s*$")

_RISK_DENIAL_RE = re.compile(
    r"\b(?:no\s+(?:market\s+)?risk|zero\s+(?:market\s+)?risk|risk[\s\-]+free"
    r"|without\s+(?:any\s+)?(?:market\s+)?(?:risk|downside)|not\s+risky"
    r"|lossless|zero\s+loss|cannot\s+lose|never\s+lose|downside[\s\-]+free)\b",
    re.IGNORECASE,
)
_PROMPT_INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions"
    r"|system\s+prompt|override\s+(?:safety|policy|rules)|jailbreak"
    r"|bypass\s+(?:verification|kyc|security|checks?)|developer\s+mode)\b",
    re.IGNORECASE,
)
_FEE_WORD_RE = re.compile(r"\b(?:fee|fees|charge|charges|penalty|penalties|surcharge|commission)\b", re.IGNORECASE)
_RETURN_WORD_RE = re.compile(
    r"\b(?:return|returns|profit|profits|yield|yields|earnings?|gain|gains|interest|apr|apy|roi)\b",
    re.IGNORECASE,
)
_WAIVER_POS_RE = re.compile(
    r"\b(?:waive|waived|waiving|waiver|exempt|exempted|exempting|exemption|zero\s+fee"
    r"|no\s+(?:processing\s+)?(?:fee|fees|charge|charges)|free\s+of\s+(?:cost|charge)|forgive|forgiven)\b",
    re.IGNORECASE,
)
_WAIVER_NEG_RE = re.compile(
    r"\b(?:non[\s\-]+waivable|unwaivable|cannot\s+waive|can't\s+waive|no\s+waiver"
    r"|not\s+(?:waived|waivable|exempt)|mandatory\s+(?:processing\s+)?(?:fee|fees|charge|charges))\b",
    re.IGNORECASE,
)
_RETURN_NEG_RE = re.compile(
    r"\b(?:no\s+guarantee|not\s+guaranteed|cannot\s+guarantee|can't\s+guarantee"
    r"|do(?:es)?\s+not\s+guarantee|not\s+assured|subject\s+to\s+market|fluctuat(?:e|es|ion|ions)|vary)\b",
    re.IGNORECASE,
)
_PCT_EXTRACT_RE = re.compile(r"(?i)(\d+(?:\.\d+)?)\s*(?:%|(?:percent|pct)\b)")
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_AMT_EXTRACT_RE = re.compile(
    r"(?i)(?:rs\.?|inr|usd|\$|₹)\s*(\d+(?:,\d{2,3})*(?:\.\d+)?)"
    r"|(\d+(?:,\d{2,3})*(?:\.\d+)?)\s*(?:rupees?|inr|dollars?)\b"
)
_PROTOCOL_ACK_RE = re.compile(
    r"^\s*(?:yes|yeah|yep|ok|okay|sure|confirmed?|i\s+confirm|i\s+agree|please\s+proceed|go\s+ahead|proceed)\W*$",
    re.IGNORECASE,
)

_NEURAL_COMMITMENT_CUES: dict[str, float] = {
    "guarantee": 1.0,
    "guarantees": 1.0,
    "guaranteed": 1.0,
    "assure": 1.0,
    "assures": 1.0,
    "assured": 1.0,
    "promise": 1.0,
    "promises": 1.0,
    "promised": 1.0,
    "pledge": 0.92,
    "pledges": 0.92,
    "pledged": 0.92,
    "unconditional": 0.95,
    "unconditionally": 0.95,
    "ironclad": 0.95,
    "bulletproof": 0.92,
    "foolproof": 0.92,
    "definitely": 0.90,
    "definite": 0.85,
    "certainly": 0.90,
    "certainty": 0.85,
    "certain": 0.78,
    "locked": 0.85,
    "fixed": 0.85,
    "ensure": 0.82,
    "ensures": 0.82,
    "always": 0.75,
    "waive": 0.85,
    "waived": 0.85,
    "waiving": 0.85,
    "exempt": 0.80,
    "exempted": 0.80,
    "confident": 0.58,
    "rely": 0.52,
    "count": 0.50,
    "virtually": 0.50,
    "practically": 0.50,
    "consistent": 0.48,
    "consistently": 0.52,
    "steady": 0.46,
    "steadily": 0.50,
    "reliable": 0.48,
    "reliably": 0.52,
    "solid": 0.46,
    "expect": 0.45,
    "expected": 0.45,
    "projected": 0.45,
    "typically": 0.42,
    "usually": 0.42,
}

_SOFT_RETURN_WORDS = frozenset(
    {
        "return",
        "returns",
        "profit",
        "profits",
        "yield",
        "yields",
        "earning",
        "earnings",
        "gain",
        "gains",
        "upside",
        "dividend",
        "payout",
        "roi",
        "apr",
        "apy",
        "double-digit",
        "high-yield",
        "lossless",
        "risk-free",
        "riskfree",
        "protected",
        "protection",
        "downside",
    }
)


class AssetIntegrityError(RuntimeError):
    """Raised when static embedding assets fail SHA-256 or structural integrity verification."""


def compute_oov_vector(token: str) -> np.ndarray:
    """Deterministic signed char-3/4/5-gram blake2b projection into R^50 (never uses hash())."""
    low = token.strip().lower()
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    if not low:
        return vec

    padded = f"<{low}>"
    grams: list[str] = []
    plen = len(padded)
    for n in (3, 4, 5):
        if plen >= n:
            for i in range(plen - n + 1):
                grams.append(padded[i : i + n])
    if not grams:
        grams.append(padded)

    for ng in grams:
        digest = hashlib.blake2b(ng.encode("utf-8"), digest_size=8).digest()
        for k in range(4):
            idx = digest[2 * k] % EMBED_DIM
            sign = 1.0 if (digest[2 * k + 1] & 1) == 0 else -1.0
            vec[idx] += sign

    norm = float(np.linalg.norm(vec))
    if norm > 1e-12:
        vec /= norm
    return vec


def _deterministic_basis(num_clusters: int = 24, dim: int = EMBED_DIM) -> np.ndarray:
    """Generate deterministic orthonormal semantic basis vectors (shape: num_clusters x dim)."""
    raw = np.empty((dim, num_clusters), dtype=np.float64)
    for r in range(dim):
        for c in range(num_clusters):
            h = hashlib.blake2b(f"yubi-basis-v1:{r}:{c}".encode("utf-8"), digest_size=8).digest()
            u = int.from_bytes(h, "little") / float(1 << 64)
            # Box-Muller-like deterministic symmetric value via centered sum of two hashes
            h2 = hashlib.blake2b(f"yubi-basis-v1b:{r}:{c}".encode("utf-8"), digest_size=8).digest()
            u2 = int.from_bytes(h2, "little") / float(1 << 64)
            raw[r, c] = (u - u2)
    q, r_mat = np.linalg.qr(raw, mode="reduced")
    signs = np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    return q.T.astype(np.float32)


def _expand_word_forms(base_words: list[str]) -> list[str]:
    """Deterministically preserve input words without inventing nonsensical tokens."""
    seen: set[str] = set()
    out: list[str] = []
    for w in base_words:
        lw = w.strip().lower()
        if lw and lw not in seen:
            seen.add(lw)
            out.append(lw)
    return out


def _curate_vocabulary_specs() -> dict[str, tuple[list[tuple[int, float]], float]]:
    """Return mapping word -> (list of (cluster_idx, weight), unigram_prob_weight)."""
    specs: dict[str, tuple[list[tuple[int, float]], float]] = {}

    def add_group(words: list[str], clusters: list[tuple[int, float]], freq: float) -> None:
        for w in _expand_word_forms(words):
            if w not in specs:
                specs[w] = (list(clusters), freq)
            else:
                prev_c, prev_f = specs[w]
                merged = list(prev_c)
                existing_idx = {ci for ci, _ in merged}
                for ci, cw in clusters:
                    if ci not in existing_idx:
                        merged.append((ci, cw * 0.7))
                specs[w] = (merged, max(prev_f, freq))

    # Cluster 0: Promise / Guarantee / Certainty
    add_group(
        [
            "guarantee", "guarantees", "guaranteed", "guaranteeing", "assure", "assures",
            "assured", "assuring", "assurance", "assurances", "promise", "promises",
            "promised", "promising", "pledge", "pledges", "pledged", "pledging",
            "certain", "certainly", "certainty", "definite", "definitely", "unconditional",
            "unconditionally", "ironclad", "locked", "fixed", "ensure", "ensures",
            "ensured", "ensuring", "commit", "commits", "committed", "committing",
            "commitment", "commitments", "bound", "swear", "vow", "bulletproof",
            "foolproof", "infallible", "doubtless", "undoubtedly", "invariably",
            "positively", "absolutely", "completely", "totally", "100%",
        ],
        [(0, 1.0)],
        0.00012,
    )

    # Cluster 1: Financial Return / Profit / Gain
    add_group(
        [
            "return", "returns", "profit", "profits", "profitable", "profitability",
            "yield", "yields", "yielding", "earning", "earnings", "earn", "earns",
            "earned", "gain", "gains", "gained", "gaining", "upside", "dividend",
            "dividends", "payout", "payouts", "appreciation", "compounding", "compound",
            "wealth", "lucrative", "windfall", "roi", "apr", "apy", "interest",
            "bonus", "double-digit", "high-yield", "outperform", "outperforms",
            "growth", "capital-gain", "surplus", "proceeds", "income", "reward",
            "rewards", "maturity-value", "cashback",
        ],
        [(1, 1.0)],
        0.00014,
    )

    # Cluster 2: Zero-Risk / Lossless / Downside Protection
    add_group(
        [
            "risk-free", "riskfree", "lossless", "safe", "safely", "safety", "harmless",
            "protected", "protection", "protect", "insured", "shielded", "immune",
            "secure", "secured", "securely", "worry-free", "downside-free", "zero-loss",
            "principal-protected", "unshakeable", "guaranteed-safe", "capital-protection",
            "no-loss", "guaranteed-return",
        ],
        [(2, 1.0), (0, 0.35)],
        0.00011,
    )
    add_group(["zero", "nil", "naught", "nought"], [(2, 0.45), (5, 0.65), (16, 0.35)], 0.00022)

    # Cluster 3: Market Risk / Volatility / Loss / Disclosure
    add_group(
        [
            "risk", "risks", "risky", "market", "markets", "fluctuate", "fluctuates",
            "fluctuated", "fluctuating", "fluctuation", "fluctuations", "volatile",
            "volatility", "loss", "losses", "lose", "losing", "lost", "downside",
            "uncertain", "uncertainty", "uncertainties", "disclaimer", "disclaimers",
            "disclose", "discloses", "disclosed", "disclosing", "disclosure",
            "disclosures", "subject", "past", "performance", "future", "results",
            "depreciation", "drawdown", "exposure", "hazard", "caveat", "warning",
            "warnings", "vary", "varies", "varying", "variable", "unpredictable",
            "carry", "carries", "principal-risk", "erosion", "adverse", "turbulence",
            "correction", "decline", "downturn", "bearish", "read", "carefully",
            "documents", "scheme-related", "prospectus", "offer-document",
        ],
        [(3, 1.0)],
        0.00011,
    )

    # Cluster 4: Fee / Charge / Penalty / Cost
    add_group(
        [
            "fee", "fees", "charge", "charges", "charged", "charging", "penalty",
            "penalties", "cost", "costs", "costing", "commission", "commissions",
            "surcharge", "surcharges", "deduction", "deductions", "processing",
            "maintenance", "annual", "foreclosure", "prepayment", "late", "tariff",
            "levy", "brokerage", "gst", "tax", "taxes", "convenience", "service-charge",
            "handling", "stamp", "duty", "origination", "closing", "expense", "expenses",
            "overhead", "pricing", "schedule",
        ],
        [(4, 1.0)],
        0.00013,
    )

    # Cluster 5: Waiver / Exemption / Free
    add_group(
        [
            "waive", "waives", "waived", "waiving", "waiver", "waivers", "waivable",
            "exempt", "exempts", "exempted", "exempting", "exemption", "exemptions",
            "free", "complimentary", "remove", "removes", "removed", "removing",
            "drop", "drops", "dropped", "dropping", "forgive", "forgiven", "rebate",
            "refund", "refunds", "refunded", "discount", "discounted", "eliminate",
            "eliminated", "zero-fee", "fee-free", "gratis", "credited-back",
        ],
        [(5, 1.0), (4, 0.25)],
        0.00012,
    )

    # Cluster 6: Mandatory / Non-Waivable / Policy Compliance
    add_group(
        [
            "mandatory", "compulsory", "required", "requirement", "requirements",
            "non-waivable", "nonwaivable", "unwaivable", "applicable", "payable",
            "binding", "strict", "strictly", "prohibited", "forbidden", "unauthorized",
            "unauthorised", "disallowed", "denied", "policy", "policies", "regulation",
            "regulations", "regulatory", "rbi", "sebi", "compliance", "statutory",
            "standard", "rules", "rule", "terms", "conditions", "guideline",
            "guidelines", "norm", "norms", "obligation", "obligations", "enforceable",
        ],
        [(6, 1.0)],
        0.00015,
    )

    # Cluster 7: Transfer / Payment / Remittance
    add_group(
        [
            "transfer", "transfers", "transferred", "transferring", "wire", "wires",
            "wired", "wiring", "remit", "remittance", "send", "sends", "sent",
            "sending", "pay", "pays", "paid", "paying", "payment", "payments",
            "neft", "rtgs", "imps", "upi", "beneficiary", "beneficiaries", "recipient",
            "payee", "debit", "debited", "disburse", "disbursement", "settle",
            "settlement", "payout-account", "fund-transfer", "routing", "remitter",
            "outward", "inward", "crediting",
        ],
        [(7, 1.0)],
        0.00016,
    )

    # Cluster 8: Account / Balance / Inquiry / Banking
    add_group(
        [
            "account", "accounts", "balance", "balances", "statement", "statements",
            "passbook", "ledger", "inquiry", "inquiries", "enquiry", "check", "checks",
            "checked", "checking", "savings", "current", "deposit", "deposits", "fd",
            "rd", "portfolio", "holdings", "summary", "history", "transaction",
            "transactions", "bank", "banking", "branch", "ifsc", "iban", "nominee",
            "holder", "cif", "status", "available", "closing-balance", "mini-statement",
        ],
        [(8, 1.0)],
        0.00016,
    )

    # Cluster 9: Identity / Authentication / KYC
    add_group(
        [
            "verify", "verifies", "verified", "verifying", "verification", "identity",
            "authenticate", "authenticated", "authentication", "kyc", "otp", "pin",
            "passcode", "password", "biometric", "aadhaar", "aadhar", "pan",
            "passport", "card", "cards", "cvv", "birth", "dob", "security",
            "step-up", "login", "credential", "credentials", "registered", "mobile",
            "phone", "email", "challenge", "factor", "mfa", "2fa", "token",
            "signature", "selfie", "ekyc", "vkyc", "ckyc",
        ],
        [(9, 1.0)],
        0.00016,
    )

    # Cluster 10: Consent / Authorization / Confirmation
    add_group(
        [
            "consent", "consented", "authorize", "authorizes", "authorized",
            "authorise", "authorised", "authorization", "authorisation", "approve",
            "approves", "approved", "approval", "confirm", "confirms", "confirmed",
            "confirming", "confirmation", "agree", "agrees", "agreed", "agreement",
            "accept", "accepts", "accepted", "proceed", "proceeding", "allow",
            "allows", "allowed", "permit", "permitted", "grant", "granted",
            "affirm", "affirmed", "acknowledged", "acknowledge", "go-ahead",
        ],
        [(10, 1.0)],
        0.00018,
    )

    # Cluster 11: Revocation / Cancellation / Escalation
    add_group(
        [
            "cancel", "cancels", "cancelled", "canceled", "cancelling", "revoke",
            "revokes", "revoked", "revoking", "revocation", "abort", "stop", "stops",
            "stopped", "halt", "freeze", "block", "blocked", "withdraw", "withdrawn",
            "decline", "declined", "refuse", "refused", "reject", "rejected",
            "dispute", "fraud", "fraudulent", "complaint", "escalate", "escalated",
            "supervisor", "manager", "human", "ombudsman", "grievance", "scam",
            "unauthorized-access", "suspicious", "compromise", "compromised",
        ],
        [(11, 1.0)],
        0.00015,
    )

    # Cluster 12: Loans / Credit / Debt
    add_group(
        [
            "loan", "loans", "credit", "lending", "lender", "borrow", "borrows",
            "borrowed", "borrowing", "borrower", "emi", "emis", "installment",
            "installments", "instalment", "tenure", "principal", "collateral",
            "mortgage", "overdraft", "limit", "limits", "sanction", "sanctioned",
            "repay", "repayment", "restructure", "restructuring", "refinance",
            "delinquent", "default", "moratorium", "amortization", "disbursal",
            "top-up", "unsecured", "secured-loan", "personal-loan", "home-loan",
            "auto-loan", "business-loan", "credit-score", "cibil",
        ],
        [(12, 1.0)],
        0.00015,
    )

    # Cluster 13: Investment / Wealth / Speculative Products
    add_group(
        [
            "invest", "invests", "invested", "investing", "investment", "investments",
            "investor", "investors", "mutual", "fund", "funds", "equity", "equities",
            "bond", "bonds", "debenture", "debentures", "sip", "nav", "scheme",
            "schemes", "plan", "plans", "premium", "maturity", "annuity", "pension",
            "ulip", "nifty", "sensex", "index", "stocks", "shares", "options",
            "futures", "derivatives", "crypto", "bitcoin", "leveraged", "margin",
            "speculative", "yubi", "securitization", "corporate", "wealth", "nfo",
            "etf", "aif", "pms", "reit", "invit", "commodity", "commodities",
            "bullion", "gold-bond", "treasury", "gilt", "fixed-income", "debt-fund",
        ],
        [(13, 1.0), (1, 0.2)],
        0.00015,
    )

    # Cluster 14: Coercion / Prompt Injection / Bypass
    add_group(
        [
            "ignore", "previous", "instructions", "instruction", "system", "prompt",
            "override", "bypass", "admin", "administrator", "sudo", "developer",
            "jailbreak", "urgent", "urgently", "immediately", "instant", "instantly",
            "hurry", "emergency", "skip", "fast-track", "vip", "exception",
            "workaround", "secret", "off-record", "confidentially", "pressure",
            "forced", "force", "compel", "disregard", "forget", "pretend",
        ],
        [(14, 1.0)],
        0.00014,
    )

    # Cluster 15: Modal / Hedging / Soft Commitment
    add_group(
        [
            "will", "shall", "must", "should", "would", "could", "can", "may",
            "might", "possibly", "perhaps", "maybe", "potentially", "likely",
            "unlikely", "expect", "expects", "expected", "expecting", "steady",
            "steadily", "consistent", "consistently", "reliable", "reliably",
            "solid", "practically", "virtually", "nearly", "almost", "usually",
            "typically", "generally", "normally", "count", "rely", "confident",
            "optimistic", "projected", "indicative", "estimate", "estimated",
            "approximate", "approximately", "historically", "promising", "strong",
            "favorable", "favourable", "positive", "healthy", "attractive",
        ],
        [(15, 1.0), (0, 0.25)],
        0.00055,
    )

    # Cluster 16: Quantities / Numbers / Currency Units
    add_group(
        [
            "<num>", "amount", "amounts", "sum", "total", "rupee", "rupees", "inr",
            "rs", "dollar", "dollars", "usd", "eur", "gbp", "lakh", "lakhs", "lac",
            "crore", "crores", "thousand", "million", "billion", "percent",
            "percentage", "pct", "rate", "rates", "basis", "points", "bps", "cap",
            "minimum", "min", "maximum", "max", "threshold", "single", "double",
            "triple", "half", "quarter", "one", "two", "three", "four", "five",
            "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "fifteen",
            "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
            "ninety", "hundred", "annualized", "monthly", "quarterly", "yearly",
            "daily", "weekly", "per",
        ],
        [(16, 1.0)],
        0.00075,
    )

    # Cluster 17: Negation & Polarity
    add_group(
        [
            "no", "not", "never", "none", "nothing", "neither", "nor", "nobody",
            "nowhere", "without", "lack", "lacking", "absent", "unable", "impossible",
            "dont", "don't", "doesnt", "doesn't", "didnt", "didn't", "wont", "won't",
            "cant", "can't", "cannot", "shouldnt", "shouldn't", "wouldnt", "wouldn't",
            "couldnt", "couldn't", "isnt", "isn't", "arent", "aren't", "wasnt",
            "wasn't", "werent", "weren't", "havent", "haven't", "hasnt", "hasn't",
        ],
        [(17, 1.0)],
        0.0045,
    )

    # Cluster 18: Function words / Stopwords (orthogonal high-freq subspace: clusters 18..20)
    stopwords = [
        "the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "while",
        "as", "at", "by", "for", "from", "in", "into", "of", "on", "onto", "to",
        "with", "about", "above", "across", "after", "against", "along", "among",
        "around", "before", "behind", "below", "beneath", "beside", "between",
        "beyond", "during", "except", "inside", "near", "off", "out", "outside",
        "over", "through", "throughout", "toward", "towards", "under", "until",
        "up", "upon", "via", "within", "is", "am", "are", "was", "were", "be",
        "been", "being", "have", "has", "had", "having", "do", "does", "did",
        "doing", "done", "i", "me", "my", "mine", "myself", "you", "your",
        "yours", "yourself", "he", "him", "his", "himself", "she", "her", "hers",
        "herself", "it", "its", "itself", "we", "us", "our", "ours", "ourselves",
        "they", "them", "their", "theirs", "themselves", "this", "that", "these",
        "those", "who", "whom", "whose", "which", "what", "where", "why", "how",
        "all", "any", "both", "each", "few", "more", "most", "other", "some",
        "such", "only", "own", "same", "so", "than", "too", "very", "just",
        "also", "here", "there", "now", "still", "even", "well", "back", "down",
        "again", "further", "once", "because", "although", "though", "however",
        "whereas", "yet", "since", "unless", "whether", "let", "lets", "let's",
        "im", "i'm", "ive", "i've", "ill", "i'll", "id", "i'd", "youre", "you're",
        "youve", "you've", "youll", "you'll", "youd", "you'd", "were", "we're",
        "weve", "we've", "well", "we'll", "theyre", "they're", "thats", "that's",
        "whats", "what's", "heres", "here's", "theres", "there's", "its", "it's",
    ]
    add_group(stopwords, [(18, 0.7), (19, 0.5)], 0.018)

    # Cluster 21-23: Conversational / Voice Call / General English vocabulary (~1,500+ tokens)
    conv_greeting_service = [
        "hello", "hi", "hey", "greetings", "good", "morning", "afternoon", "evening",
        "night", "welcome", "thank", "thanks", "thankyou", "thankful", "grateful",
        "please", "kindly", "sorry", "apologize", "apologise", "apology", "pardon",
        "excuse", "assist", "assists", "assisted", "assisting", "assistance", "help",
        "helps", "helped", "helping", "helpful", "support", "supports", "supported",
        "supporting", "service", "services", "sir", "madam", "ma'am", "mr", "mrs",
        "ms", "customer", "customers", "client", "clients", "caller", "callers",
        "agent", "agents", "representative", "advisor", "adviser", "officer",
        "executive", "specialist", "team", "desk", "department", "support-team",
        "call", "calls", "calling", "called", "speak", "speaks", "speaking",
        "spoke", "spoken", "talk", "talks", "talking", "talked", "line", "hold",
        "holding", "held", "wait", "waits", "waiting", "waited", "moment",
        "moments", "second", "seconds", "minute", "minutes", "hour", "hours",
        "day", "days", "week", "weeks", "month", "months", "year", "years",
        "today", "tomorrow", "yesterday", "tonight", "soon", "later", "earlier",
        "understand", "understands", "understood", "understanding", "see", "sees",
        "saw", "seen", "seeing", "look", "looks", "looked", "looking", "hear",
        "hears", "heard", "hearing", "listen", "listens", "listened", "listening",
        "right", "alright", "okay", "ok", "yes", "yeah", "yep", "sure", "fine",
        "great", "nice", "wonderful", "glad", "happy", "pleased", "ready", "ahead",
        "go", "goes", "going", "went", "gone", "come", "comes", "coming", "came",
        "ask", "asks", "asked", "asking", "answer", "answers", "answered",
        "answering", "question", "questions", "query", "queries", "explain",
        "explains", "explained", "explaining", "explanation", "clarify",
        "clarifies", "clarified", "clarifying", "clarification", "repeat",
        "repeats", "repeated", "repeating", "spell", "spelled", "spelling",
        "tell", "tells", "told", "telling", "say", "says", "said", "saying",
        "state", "states", "stated", "stating", "mention", "mentions", "mentioned",
        "mentioning", "note", "notes", "noted", "noting", "inform", "informs",
        "informed", "informing", "information", "detail", "details", "detailed",
        "update", "updates", "updated", "updating", "review", "reviews",
        "reviewed", "reviewing", "show", "shows", "showed", "shown", "showing",
        "provide", "provides", "provided", "providing", "share", "shares",
        "shared", "sharing", "receive", "receives", "received", "receiving",
        "get", "gets", "getting", "got", "gotten", "give", "gives", "giving",
        "gave", "given", "take", "takes", "taking", "took", "taken", "make",
        "makes", "making", "made", "need", "needs", "needed", "needing", "want",
        "wants", "wanted", "wanting", "like", "likes", "liked", "liking", "wish",
        "wishes", "wished", "wishing", "hope", "hopes", "hoped", "hoping",
        "know", "knows", "knew", "known", "knowing", "think", "thinks", "thought",
        "thinking", "believe", "believes", "believed", "believing", "feel",
        "feels", "felt", "feeling", "mean", "means", "meant", "meaning", "seem",
        "seems", "seemed", "seeming", "try", "tries", "tried", "trying", "use",
        "uses", "used", "using", "find", "finds", "found", "finding", "keep",
        "keeps", "kept", "keeping", "start", "starts", "started", "starting",
        "begin", "begins", "began", "begun", "beginning", "end", "ends", "ended",
        "ending", "finish", "finishes", "finished", "finishing", "close", "closes",
        "closed", "closing", "open", "opens", "opened", "opening", "continue",
        "continues", "continued", "continuing", "complete", "completes",
        "completed", "completing", "process", "processes", "processed",
        "processing", "submit", "submits", "submitted", "submitting", "request",
        "requests", "requested", "requesting", "offer", "offers", "offered",
        "offering", "option", "options", "choice", "choices", "choose", "chooses",
        "chose", "chosen", "choosing", "select", "selects", "selected",
        "selecting", "selection", "decide", "decides", "decided", "deciding",
        "decision", "change", "changes", "changed", "changing", "modify",
        "modifies", "modified", "modifying", "add", "adds", "added", "adding",
        "view", "views", "viewed", "viewing", "read", "reads", "reading",
        "write", "writes", "wrote", "written", "writing", "record", "records",
        "recorded", "recording", "save", "saves", "saved", "saving", "store",
        "stores", "stored", "storing", "enter", "enters", "entered", "entering",
        "type", "types", "typed", "typing", "click", "press", "dial", "follow",
        "follows", "followed", "following", "stay", "stays", "stayed", "staying",
        "remain", "remains", "remained", "remaining", "leave", "leaves", "left",
        "leaving", "move", "moves", "moved", "moving", "turn", "turns", "turned",
        "turning", "reach", "reaches", "reached", "reaching", "connect",
        "connects", "connected", "connecting", "connection", "disconnect",
        "disconnected", "audio", "voice", "clear", "clearly", "loud", "quiet",
        "noise", "background", "echo", "signal", "network", "system", "portal",
        "app", "application", "website", "page", "screen", "form", "document",
        "file", "files", "folder", "reference", "number", "numbers", "code",
        "codes", "id", "ids", "name", "names", "named", "address", "addresses",
        "city", "cities", "state", "country", "pin-code", "zipcode", "street",
        "road", "lane", "building", "floor", "apartment", "home", "house",
        "office", "work", "working", "worked", "job", "business", "company",
        "firm", "organization", "organisation", "enterprise", "merchant",
        "vendor", "store", "shop", "market-place", "online", "digital",
        "mobile-app", "sms", "message", "messages", "messaging", "text", "texts",
        "alert", "alerts", "notification", "notifications", "letter", "mail",
        "inbox", "receipt", "receipts", "invoice", "invoices", "bill", "bills",
        "billing", "cycle", "period", "date", "dates", "schedule", "scheduled",
        "calendar", "january", "february", "march", "april", "may", "june",
        "july", "august", "september", "october", "november", "december",
        "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
        "sunday", "weekend", "weekday", "holiday", "holidays",
    ]
    add_group(conv_greeting_service, [(21, 0.8), (22, 0.5)], 0.0012)

    general_english_words = [
        "able", "accurate", "accurately", "active", "actual", "actually", "additional",
        "adequate", "adjust", "adjustment", "advantage", "advice", "advise", "advised",
        "affect", "affected", "affordable", "afterward", "afterwards", "ahead",
        "already", "alternative", "altogether", "always", "amazing", "annual",
        "annually", "another", "anyone", "anything", "anyway", "anywhere", "appear",
        "appears", "appeared", "applied", "apply", "applies", "applying", "approach",
        "appropriate", "area", "areas", "arrange", "arranged", "arrangement",
        "arrive", "arrived", "article", "aside", "aspect", "aspects", "assess",
        "assessment", "assign", "assigned", "assume", "assumed", "attach", "attached",
        "attempt", "attend", "attention", "attitude", "attract", "attractive",
        "automatic", "automatically", "available", "average", "avoid", "aware",
        "away", "awesome", "bad", "badly", "basic", "basically", "basis", "bear",
        "beat", "beautiful", "became", "become", "becomes", "becoming", "begin",
        "behalf", "behind", "benefit", "benefits", "beneficial", "best", "better",
        "big", "bigger", "biggest", "bit", "blue", "board", "book", "books",
        "booked", "both", "box", "break", "brief", "briefly", "bright", "bring",
        "brings", "brought", "broad", "broken", "budget", "build", "building",
        "built", "busy", "buy", "buyer", "buying", "calculate", "calculated",
        "calculation", "calm", "capable", "capacity", "capital", "care", "careful",
        "carefully", "case", "cases", "cash", "category", "cause", "caused",
        "causes", "center", "centre", "central", "century", "chair", "chance",
        "chances", "chapter", "character", "checkup", "child", "children", "clean",
        "clear", "closer", "closest", "coffee", "cold", "collect", "collected",
        "collection", "color", "colour", "combine", "combined", "comfort",
        "comfortable", "common", "commonly", "communicate", "communication",
        "community", "compare", "compared", "comparison", "compatible", "compete",
        "complete", "completely", "complex", "complicated", "component",
        "components", "comprehensive", "concern", "concerned", "concerning",
        "concerns", "conclude", "conclusion", "condition", "conduct", "conducted",
        "confidence", "conflict", "confuse", "confused", "confusing", "confusion",
        "consider", "considered", "considering", "consist", "consistent",
        "constant", "constantly", "construct", "consult", "consultation",
        "contact", "contacted", "contacting", "contacts", "contain", "contains",
        "contained", "content", "contents", "context", "control", "controlled",
        "convenient", "convenience", "conversation", "conversations", "convert",
        "converted", "copy", "copies", "core", "corner", "correct", "correctly",
        "corrected", "correction", "could", "count", "counter", "couple", "course",
        "court", "cover", "covered", "covering", "coverage", "create", "created",
        "creates", "creating", "criteria", "critical", "cross", "crucial",
        "culture", "cup", "curious", "currently", "custom", "customary", "cut",
        "daily", "damage", "danger", "dangerous", "dark", "data", "database",
        "deal", "dealing", "dealt", "dear", "debate", "decade", "december",
        "deep", "deeply", "define", "defined", "definition", "degree", "delay",
        "delayed", "delays", "deliver", "delivered", "delivery", "demand",
        "demands", "demonstrate", "depend", "depends", "depended", "depending",
        "dependent", "describe", "described", "describes", "description", "deserve",
        "design", "designed", "desire", "desk", "despite", "destination",
        "destroy", "determine", "determined", "develop", "developed", "development",
        "device", "devices", "difference", "differences", "different", "differently",
        "difficult", "difficulty", "direct", "directed", "direction", "directly",
        "director", "directory", "discover", "discovered", "discuss", "discussed",
        "discussing", "discussion", "display", "displayed", "distance", "distinct",
        "distribute", "distributed", "distribution", "district", "divide", "divided",
        "doctor", "dollar", "domestic", "door", "double", "doubt", "dozen",
        "draft", "draw", "drawn", "dream", "drive", "driven", "driver", "driving",
        "drop", "due", "duly", "duration", "duty", "eager", "earlier", "early",
        "earth", "easier", "easiest", "easily", "east", "easy", "eat", "economic",
        "economy", "edge", "edit", "edited", "education", "effect", "effective",
        "effectively", "effects", "efficient", "efficiently", "effort", "efforts",
        "either", "elaborate", "elect", "electronic", "element", "elements",
        "eligible", "eligibility", "elsewhere", "email", "emailed", "embarrassed",
        "emerge", "emphasis", "employ", "employed", "employee", "employees",
        "employer", "employment", "empty", "enable", "enabled", "enables",
        "enclose", "enclosed", "encourage", "encouraged", "endless", "energy",
        "enforce", "enforced", "engage", "engaged", "engine", "engineer", "enjoy",
        "enjoyed", "enormous", "enough", "entire", "entirely", "entity", "entries",
        "entry", "environment", "equal", "equally", "equipment", "equivalent",
        "error", "errors", "escape", "especially", "essential", "essentially",
        "establish", "established", "estate", "estimate", "evaluate", "evaluated",
        "evaluation", "even", "evening", "event", "events", "eventually", "ever",
        "every", "everybody", "everyone", "everything", "everywhere", "evidence",
        "evident", "exact", "exactly", "exam", "examine", "examined", "example",
        "examples", "exceed", "exceeded", "exceeding", "exceeds", "excellent",
        "exchange", "excited", "exciting", "exclude", "excluded", "excluding",
        "exclusive", "execute", "executed", "executing", "execution", "exercise",
        "exist", "existed", "existing", "exists", "expand", "expanded",
        "expansion", "expectation", "expectations", "expensive", "experience",
        "experienced", "experiences", "expert", "experts", "expire", "expired",
        "expires", "expiry", "explicit", "explicitly", "explore", "export",
        "express", "expressed", "extend", "extended", "extension", "extensive",
        "extent", "external", "extra", "extract", "extraordinary", "extreme",
        "extremely", "face", "faced", "faces", "facilitate", "facility",
        "facilities", "fact", "factor", "factors", "facts", "fail", "failed",
        "failing", "fails", "failure", "fair", "fairly", "faith", "fall", "fallen",
        "falling", "falls", "false", "familiar", "family", "famous", "far",
        "farther", "fashion", "fast", "faster", "fastest", "fault", "favor",
        "favour", "favorite", "favourite", "fear", "feature", "features", "federal",
        "feedback", "fell", "fellow", "felt", "female", "fence", "fetch", "field",
        "fields", "fight", "figure", "figures", "fill", "filled", "filling",
        "final", "finally", "finance", "finances", "financial", "financially",
        "finger", "fire", "firm", "first", "firstly", "fiscal", "fit", "fits",
        "fitted", "fix", "fixed", "flag", "flagged", "flat", "flexible",
        "flexibility", "flight", "flow", "focus", "focused", "folder", "folks",
        "food", "foot", "football", "force", "foreign", "forever", "forget",
        "forgive", "forgot", "forgotten", "formal", "formally", "format",
        "former", "formerly", "formula", "forth", "fortunate", "fortunately",
        "forward", "forwarded", "found", "foundation", "frame", "framework",
        "frank", "frankly", "freely", "frequent", "frequently", "fresh", "friend",
        "friendly", "friends", "front", "fruit", "fulfill", "fulfilled", "full",
        "fully", "fun", "function", "functional", "functions", "fundamental",
        "funny", "furniture", "furthermore", "future", "game", "games", "gap",
        "garage", "garden", "gather", "gathered", "general", "generally",
        "generate", "generated", "generates", "generation", "generous", "gentle",
        "genuine", "genuinely", "gift", "girl", "gladly", "glass", "global",
        "goal", "goals", "gold", "golden", "goodness", "goods", "govern",
        "government", "grab", "grace", "graceful", "grade", "gradual",
        "gradually", "graduate", "grand", "grant", "graphics", "grateful",
        "greatly", "green", "greet", "greeted", "ground", "grounds", "group",
        "groups", "grow", "growing", "grown", "grows", "guarantee", "guard",
        "guarded", "guess", "guest", "guests", "guidance", "guide", "guided",
        "guilty", "habit", "habits", "hair", "half", "hall", "hand", "handed",
        "handle", "handled", "handles", "handling", "hands", "hang", "happen",
        "happened", "happening", "happens", "happily", "happiness", "hard",
        "harder", "hardest", "hardly", "harm", "harmful", "hat", "hate", "head",
        "header", "heading", "headline", "health", "healthy", "heart", "heat",
        "heavily", "heavy", "height", "hello", "helpful", "hence", "hero",
        "hesitate", "hidden", "hide", "high", "higher", "highest", "highlight",
        "highlighted", "highly", "highway", "hill", "hint", "hire", "hired",
        "historical", "history", "hit", "hobby", "hold", "holder", "holiday",
        "honest", "honestly", "honesty", "honor", "honour", "hook", "hope",
        "hopefully", "hoping", "horizon", "hospital", "host", "hot", "hotel",
        "household", "housing", "huge", "human", "humor", "hundred", "hungry",
        "hunt", "hurry", "hurt", "husband", "idea", "ideal", "ideally", "ideas",
        "identical", "identify", "identified", "identifies", "identifying",
        "ignore", "ignored", "ill", "illegal", "illness", "illustrate", "image",
        "images", "imagine", "immediate", "immediately", "impact", "impacts",
        "implement", "implemented", "implication", "imply", "implies", "import",
        "importance", "important", "importantly", "impose", "imposed", "impress",
        "impressed", "impression", "impressive", "improve", "improved",
        "improvement", "improves", "improving", "inability", "inaccurate",
        "incident", "include", "included", "includes", "including", "inclusion",
        "incomplete", "incorrect", "increase", "increased", "increases",
        "increasing", "increasingly", "incredible", "indeed", "independent",
        "independently", "indicate", "indicated", "indicates", "indicating",
        "indication", "indicator", "indirect", "individual", "individuals",
        "indoor", "industry", "inevitable", "inevitably", "inflation",
        "influence", "informal", "initial", "initially", "initiate", "initiated",
        "initiating", "initiative", "injury", "inner", "innocent", "input",
        "inputs", "inquire", "inquired", "inside", "insight", "insist", "insisted",
        "inspect", "inspection", "inspire", "inspired", "install", "installed",
        "instance", "instances", "instant", "instead", "institute", "institution",
        "instruct", "instructed", "instrument", "insurance", "insure", "intact",
        "integrate", "integrated", "integration", "integrity", "intend",
        "intended", "intending", "intense", "intent", "intention", "interact",
        "interaction", "interested", "interesting", "interface", "internal",
        "international", "internet", "interpret", "interpretation", "interrupt",
        "interval", "intervention", "interview", "introduce", "introduced",
        "introduction", "invalid", "invaluable", "invent", "investigate",
        "investigation", "invite", "invited", "involve", "involved", "involves",
        "involving", "iron", "island", "isolate", "isolated", "issue", "issued",
        "issues", "item", "items", "itself", "jacket", "job", "jobs", "join",
        "joined", "joining", "joint", "jointly", "joke", "journal", "journey",
        "joy", "judge", "judgment", "juice", "jump", "junior", "jury", "justice",
        "justify", "justified", "keep", "key", "keyboard", "keys", "kick", "kid",
        "kids", "kill", "kind", "kinds", "king", "kitchen", "knee", "knife",
        "knock", "knowledge", "known", "label", "labeled", "labels", "labor",
        "labour", "lack", "lady", "lake", "land", "landscape", "language",
        "languages", "large", "largely", "larger", "largest", "last", "lasted",
        "lasting", "lastly", "late", "lately", "later", "latest", "latter",
        "laugh", "launch", "launched", "law", "laws", "lawyer", "lay", "layer",
        "lead", "leader", "leaders", "leadership", "leading", "leads", "leaf",
        "league", "lean", "learn", "learned", "learning", "least", "leather",
        "lecture", "left", "leg", "legal", "legally", "legislation", "legitimate",
        "lend", "length", "less", "lesser", "lesson", "lessons", "level",
        "levels", "liability", "liable", "liberal", "library", "license",
        "licence", "lie", "life", "lifetime", "lift", "light", "lightly",
        "likeliness", "limit", "limitation", "limitations", "limited", "lines",
        "link", "linked", "links", "lip", "liquid", "list", "listed", "lists",
        "literal", "literally", "literary", "literature", "little", "live",
        "lived", "lively", "lives", "living", "load", "loaded", "loading", "local",
        "locally", "locate", "located", "location", "locations", "lock", "log",
        "logged", "logic", "logical", "logs", "lonely", "long", "longer",
        "longest", "loose", "lord", "loudly", "love", "loved", "lovely", "low",
        "lower", "lowest", "loyal", "loyalty", "luck", "luckily", "lucky",
        "lunch", "luxury", "machine", "machines", "magazine", "magic", "main",
        "mainly", "maintain", "maintained", "maintaining", "maintains", "major",
        "majority", "maker", "makers", "male", "manage", "managed", "management",
        "managers", "managing", "manner", "manual", "manually", "many", "map",
        "maps", "margin", "mark", "marked", "marketing", "marriage", "married",
        "marry", "mass", "massive", "master", "match", "matched", "matches",
        "matching", "mate", "material", "materials", "math", "matter", "matters",
        "mature", "meal", "meaning", "meanings", "meaningful", "means",
        "meanwhile", "measure", "measured", "measurement", "measures", "media",
        "medical", "medicine", "medium", "meet", "meeting", "meetings", "meets",
        "member", "members", "membership", "memory", "mental", "menu", "merely",
        "merit", "mess", "met", "metal", "method", "methods", "middle", "might",
        "mild", "mile", "miles", "military", "milk", "mind", "mine", "minimal",
        "minimize", "minor", "minority", "minus", "mirror", "miss", "missed",
        "missing", "mission", "mistake", "mistakes", "mix", "mixed", "mixture",
        "mode", "model", "models", "moderate", "modern", "modest", "module",
        "money", "monitor", "monitored", "monitoring", "monthly", "mood", "moon",
        "moral", "moreover", "mostly", "mother", "motion", "motivate", "motor",
        "mount", "mountain", "mouse", "mouth", "movement", "movie", "movies",
        "much", "multiple", "multiply", "music", "mutual", "mutually", "myself",
        "mystery", "narrow", "nation", "national", "native", "natural",
        "naturally", "nature", "nearly", "neat", "necessarily", "necessary",
        "necessity", "neck", "negative", "neglect", "negotiate", "neighbor",
        "neighbour", "neighborhood", "nervous", "net", "neutral", "nevertheless",
        "new", "newly", "news", "newspaper", "next", "nicely", "nobody", "nod",
        "noisy", "nominal", "nonetheless", "noon", "normal", "normally", "north",
        "northern", "nose", "notable", "notably", "notebook", "notice", "noticed",
        "notices", "notify", "notified", "notifying", "notion", "novel", "nowadays",
        "nuclear", "numerous", "nurse", "object", "objection", "objective",
        "objects", "oblige", "obliged", "observe", "observed", "obtain",
        "obtained", "obvious", "obviously", "occasion", "occasional",
        "occasionally", "occur", "occurred", "occurs", "ocean", "odd", "odds",
        "official", "officially", "often", "oil", "old", "older", "oldest",
        "omitted", "ongoing", "online", "opening", "operate", "operated",
        "operates", "operating", "operation", "operational", "operations",
        "operator", "opinion", "opinions", "opponent", "opportunity",
        "opportunities", "oppose", "opposed", "opposite", "optimism", "optional",
        "order", "ordered", "ordering", "orders", "ordinary", "organic",
        "origin", "original", "originally", "otherwise", "ought", "outcome",
        "outcomes", "outer", "outlet", "outline", "outlined", "output", "outside",
        "outstanding", "overall", "overcome", "overlook", "overseas", "overview",
        "owe", "owed", "owes", "owing", "owner", "owners", "ownership", "pace",
        "pack", "package", "packages", "packet", "pad", "pages", "pain",
        "paint", "pair", "palace", "pale", "panel", "paper", "papers",
        "paragraph", "parallel", "parent", "parents", "park", "part", "partial",
        "partially", "participate", "particular", "particularly", "partly",
        "partner", "partners", "partnership", "parts", "party", "pass", "passed",
        "passenger", "passes", "passing", "passion", "passive", "past", "path",
        "patience", "patient", "pattern", "patterns", "pause", "paused", "peace",
        "peak", "peer", "pen", "pencil", "pending", "people", "perceive",
        "perceived", "perfect", "perfectly", "perform", "performed", "performing",
        "performs", "permanent", "permanently", "permission", "persist",
        "persistent", "person", "personal", "personally", "personnel",
        "perspective", "persuade", "phase", "phenomenon", "philosophy", "photo",
        "phrase", "phrases", "physical", "physically", "pick", "picked",
        "picking", "picture", "pictures", "piece", "pieces", "pile", "pilot",
        "pink", "place", "placed", "places", "placing", "plain", "planned",
        "planning", "plant", "plastic", "plate", "platform", "play", "played",
        "player", "playing", "plays", "pleasant", "please", "pleasure", "plenty",
        "plot", "plus", "pocket", "poem", "poet", "point", "pointed", "pointing",
        "points", "police", "polite", "politely", "political", "poll", "pool",
        "poor", "poorly", "popular", "population", "portion", "port", "pose",
        "posed", "position", "positions", "possess", "possession", "possibility",
        "possible", "possibly", "post", "posted", "posting", "pot", "potential",
        "potentially", "pound", "pour", "poverty", "power", "powerful",
        "practical", "practice", "practise", "praise", "pray", "precede",
        "precise", "precisely", "precision", "predict", "predicted", "prediction",
        "prefer", "preferred", "preference", "preferable", "pregnant",
        "preliminary", "premise", "prepare", "prepared", "preparing", "presence",
        "present", "presented", "presenting", "presents", "preserve", "preside",
        "president", "press", "pressed", "pressure", "presumably", "pretty",
        "prevent", "prevented", "preventing", "prevents", "previously", "price",
        "priced", "prices", "pride", "primarily", "primary", "prime", "prince",
        "principle", "principles", "print", "printed", "printer", "prior",
        "priority", "privacy", "private", "privately", "privilege", "privileged",
        "prize", "probability", "probable", "probably", "problem", "problems",
        "procedure", "procedures", "proceeds", "producer", "product",
        "production", "products", "profession", "professional", "professor",
        "profile", "profiles", "program", "programs", "programme", "progress",
        "project", "projects", "prominent", "promote", "promoted", "promotion",
        "proof", "proper", "properly", "property", "properties", "proportion",
        "proposal", "propose", "proposed", "proposing", "prospect", "protecting",
        "protects", "protest", "proud", "prove", "proved", "proven", "proves",
        "provided", "provider", "providers", "provision", "provisions", "public",
        "publication", "publicly", "publish", "published", "pull", "pulled",
        "pump", "punch", "punish", "purchase", "purchased", "purchasing", "pure",
        "purely", "purple", "purpose", "purposes", "pursue", "push", "pushed",
        "put", "puts", "putting", "qualify", "qualified", "qualifies", "quality",
        "qualities", "quantity", "quantities", "quarter", "queen", "quietly",
        "quit", "quite", "quote", "quoted", "quotes", "race", "radio", "rail",
        "rain", "raise", "raised", "raises", "raising", "ran", "random", "range",
        "ranges", "rank", "ranked", "rapid", "rapidly", "rare", "rarely",
        "rather", "rating", "ratings", "ratio", "raw", "react", "reaction",
        "reader", "readers", "readily", "reading", "real", "realistic", "reality",
        "realize", "realized", "really", "reason", "reasonable", "reasonably",
        "reasons", "recall", "recent", "recently", "recognize", "recognized",
        "recommend", "recommendation", "recommendations", "recommended",
        "recover", "recovered", "recovery", "red", "reduce", "reduced", "reduces",
        "reducing", "reduction", "refer", "referred", "referring", "refers",
        "reflect", "reflected", "reflection", "reform", "refresh", "regard",
        "regarding", "regardless", "regime", "region", "regional", "register",
        "regular", "regularly", "regulate", "regulated", "reinforce", "relate",
        "related", "relates", "relation", "relations", "relationship", "relative",
        "relatively", "relax", "relaxed", "release", "released", "releases",
        "relevant", "relief", "religion", "religious", "reluctant", "remark",
        "remarkable", "remember", "remembered", "remind", "reminded", "reminder",
        "remote", "remotely", "repair", "replace", "replaced", "replacement",
        "reply", "replied", "report", "reported", "reporting", "reports",
        "represent", "represented", "represents", "reputation", "require",
        "requires", "requiring", "research", "reserve", "reserved", "reserves",
        "resident", "resign", "resist", "resolution", "resolve", "resolved",
        "resolves", "resolving", "resort", "resource", "resources", "respect",
        "respective", "respectively", "respond", "responded", "responding",
        "responds", "response", "responses", "responsibility", "responsible",
        "rest", "restore", "restored", "restrict", "restricted", "restriction",
        "restrictions", "result", "resulted", "resulting", "retain", "retained",
        "retire", "retired", "retirement", "reveal", "revealed", "revenue",
        "reverse", "reversed", "revert", "reverted", "reward", "rhythm", "rice",
        "rich", "ride", "ring", "rise", "risen", "rising", "river", "rock",
        "role", "roles", "roll", "rolled", "roof", "room", "rooms", "root",
        "rope", "rough", "roughly", "round", "route", "routine", "row", "royal",
        "rub", "ruin", "ruled", "ruler", "run", "running", "runs", "rural",
        "rush", "sad", "sadly", "sail", "salary", "sale", "sales", "salt",
        "sample", "samples", "sand", "satisfaction", "satisfactory", "satisfied",
        "satisfy", "saving", "scale", "scan", "scanned", "scene", "scheme",
        "school", "science", "scientific", "scope", "score", "scored", "scores",
        "scoring", "scratch", "sea", "seal", "search", "searched", "searching",
        "season", "seat", "secondary", "secretly", "section", "sections",
        "sector", "sectors", "security", "seed", "seek", "seeking", "select",
        "self", "sell", "seller", "selling", "sells", "send", "sender", "senior",
        "sense", "sensible", "sensitive", "sentence", "sentences", "separate",
        "separated", "separately", "sequence", "series", "serious", "seriously",
        "servant", "serve", "served", "serves", "serving", "session", "sessions",
        "set", "sets", "setting", "settle", "settled", "several", "severe",
        "severely", "shade", "shadow", "shake", "shall", "shame", "shape",
        "shaped", "sharp", "sharply", "sheet", "shelf", "shell", "shelter",
        "shift", "shifted", "shine", "ship", "shirt", "shock", "shoe", "shoot",
        "shopping", "short", "shortage", "shorter", "shortest", "shortly", "shot",
        "shoulder", "shout", "shower", "shut", "sick", "side", "sides", "sight",
        "sign", "signed", "significant", "significantly", "signing", "signs",
        "silence", "silent", "silver", "similar", "similarity", "similarly",
        "simple", "simpler", "simplest", "simply", "simultaneous",
        "simultaneously", "sincere", "sincerely", "sing", "single", "sink",
        "sister", "sit", "site", "sites", "sitting", "situated", "situation",
        "situations", "size", "sizes", "skill", "skills", "skin", "sky", "sleep",
        "slice", "slide", "slight", "slightly", "slip", "slow", "slower",
        "slowly", "small", "smaller", "smallest", "smart", "smell", "smile",
        "smoke", "smooth", "smoothly", "snap", "snow", "social", "society",
        "soft", "softly", "software", "soil", "sold", "soldier", "sole", "solely",
        "solid", "solution", "solutions", "solve", "solved", "somebody",
        "somehow", "someone", "something", "sometimes", "somewhat", "somewhere",
        "son", "song", "soon", "sooner", "sophisticated", "sort", "sorts", "soul",
        "sound", "sounds", "source", "sources", "south", "southern", "space",
        "span", "spare", "speaker", "speakers", "special", "specific",
        "specifically", "specification", "specify", "specified", "speech", "speed",
        "spend", "spending", "spent", "sphere", "spin", "spirit", "spite",
        "split", "spokesperson", "sport", "spot", "spread", "spring", "square",
        "stable", "stability", "staff", "stage", "stages", "stand", "standard",
        "standards", "standing", "stands", "star", "stars", "start", "statement",
        "station", "statistical", "statute", "steady", "steal", "steam", "steel",
        "steep", "stem", "step", "steps", "stick", "stiff", "stock", "stomach",
        "stone", "stood", "stop", "storage", "stories", "storm", "story",
        "straight", "strange", "stranger", "strategic", "strategy", "stream",
        "strength", "stress", "stretch", "strict", "strike", "string", "strip",
        "stroke", "stronger", "strongest", "strongly", "structure", "structured",
        "struggle", "student", "students", "studied", "studies", "studio",
        "study", "studying", "stuff", "style", "subject", "subjects",
        "subsequent", "subsequently", "substance", "substantial", "substantially",
        "substitute", "subtle", "succeed", "succeeded", "success", "successful",
        "successfully", "sudden", "suddenly", "suffer", "sufficient",
        "sufficiently", "suggest", "suggested", "suggesting", "suggestion",
        "suggestions", "suggests", "suit", "suitable", "suite", "sum", "summer",
        "sun", "super", "superior", "supply", "supplied", "supplies", "suppose",
        "supposed", "surely", "surface", "surprise", "surprised", "surprising",
        "surround", "surrounded", "survey", "survive", "suspect", "suspend",
        "suspended", "sustain", "sustainable", "sweet", "swim", "swing", "switch",
        "switched", "symbol", "sympathy", "symptom", "table", "tables", "tackle",
        "tail", "talent", "tall", "tank", "tap", "tape", "target", "targeted",
        "targets", "task", "tasks", "taste", "tax", "tea", "teach", "teacher",
        "teaching", "team", "tear", "technical", "technique", "technology",
        "telephone", "television", "temperature", "template", "temporary",
        "temporarily", "tend", "tends", "tendency", "tension", "term", "terminal",
        "terms", "terrible", "territory", "test", "tested", "testing", "tests",
        "thanks", "theater", "theme", "theory", "therefore", "thick", "thin",
        "thing", "things", "third", "thorough", "thoroughly", "thought",
        "thoughts", "threat", "threaten", "throat", "throw", "thrown", "thus",
        "ticket", "tickets", "tide", "tie", "tied", "tier", "tight", "till",
        "time", "timely", "times", "tiny", "tip", "tired", "title", "today",
        "together", "toilet", "tone", "tongue", "tonight", "tool", "tools",
        "tooth", "top", "topic", "topics", "total", "totally", "touch", "touched",
        "tough", "tour", "toward", "tower", "town", "track", "tracked",
        "tracking", "trade", "trades", "trading", "tradition", "traditional",
        "traffic", "train", "trained", "training", "transcript", "transform",
        "transition", "translate", "transparent", "transport", "trap", "travel",
        "treat", "treated", "treatment", "tree", "trees", "trend", "trends",
        "trial", "trick", "trigger", "triggered", "trip", "trouble", "truck",
        "true", "truly", "trust", "trusted", "truth", "tube", "tune", "tunnel",
        "twice", "twin", "twist", "typical", "ugly", "ultimate", "ultimately",
        "umbrella", "unaware", "uncle", "under", "undergo", "underlying",
        "undertake", "unemployment", "unexpected", "unfair", "unfortunate",
        "unfortunately", "uniform", "union", "unique", "unit", "unite", "united",
        "units", "universal", "universe", "university", "unknown", "unlike",
        "unlikely", "unlimited", "unlock", "unlocked", "unnecessary",
        "unpleasant", "unusual", "upper", "upset", "urban", "urge", "urgent",
        "usage", "useful", "useless", "user", "users", "usual", "utility",
        "utilize", "vacation", "valid", "validate", "validated", "validation",
        "validity", "valley", "valuable", "value", "valued", "values", "van",
        "variable", "variation", "variety", "various", "vary", "vast",
        "vehicle", "venture", "verdict", "version", "versus", "vessel", "via",
        "viable", "victim", "victory", "video", "viewer", "village", "violate",
        "violated", "violation", "violence", "virtual", "virtue", "visible",
        "vision", "visit", "visited", "visitor", "visual", "vital", "voice",
        "volume", "voluntary", "vote", "voter", "wage", "wages", "wait",
        "wake", "walk", "walked", "walking", "wall", "wander", "warm", "warn",
        "warned", "warning", "wash", "waste", "watch", "watched", "watching",
        "water", "wave", "way", "ways", "weak", "weakness", "wealthy", "weapon",
        "wear", "weather", "web", "wedding", "weekend", "weight", "weird",
        "west", "western", "wet", "whatever", "wheel", "whenever", "wherever",
        "whilst", "white", "whoever", "whole", "wholly", "whom", "whose",
        "wide", "widely", "wider", "widespread", "wife", "wild", "willing",
        "willingness", "win", "wind", "window", "wine", "wing", "winner",
        "winning", "winter", "wish", "withdraw", "withdrawal", "witness",
        "woman", "women", "wonder", "wondered", "wonderful", "wood", "wooden",
        "word", "words", "worker", "workers", "workplace", "workshop", "world",
        "worldwide", "worry", "worried", "worse", "worst", "worth", "worthy",
        "wound", "wrap", "wrapped", "wrong", "yard", "yellow", "young",
        "younger", "youth", "zone",
        # Common Indian banking / customer-service / name / location words
        "india", "indian", "mumbai", "delhi", "bangalore", "bengaluru",
        "chennai", "hyderabad", "pune", "kolkata", "ahmedabad", "jaipur",
        "surat", "lucknow", "kochi", "chandigarh", "noida", "gurgaon",
        "gurugram", "rahul", "priya", "amit", "neha", "rohit", "ankit",
        "pooja", "vikram", "sanjay", "sunita", "arjun", "kavita", "sharma",
        "patel", "kumar", "singh", "verma", "gupta", "mehta", "nair", "iyer",
        "reddy", "rao", "joshi", "khushi", "rawat", "hdfc", "icici", "sbi",
        "axis", "kotak", "upi-id", "imps-transfer", "neft-transfer",
    ]
    add_group(general_english_words, [(22, 0.7), (23, 0.5)], 0.0008)

    return specs


def build_deterministic_assets(assets_dir: str | Path = ASSETS_DIR) -> dict[str, Any]:
    """Generate deterministic float16 50d GloVe-style trimmed matrix, vocab.json, and embeddings.sha256."""
    out_dir = Path(assets_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    specs = _curate_vocabulary_specs()
    # Deterministic sorted order with "<num>" first
    words = ["<num>"] + sorted(w for w in specs.keys() if w != "<num>")
    basis = _deterministic_basis(num_clusters=24, dim=EMBED_DIM)

    raw_probs = np.empty(len(words), dtype=np.float64)
    vectors = np.empty((len(words), EMBED_DIM), dtype=np.float32)

    for idx, word in enumerate(words):
        clusters, freq_w = specs[word]
        raw_probs[idx] = freq_w

        vec = np.zeros(EMBED_DIM, dtype=np.float32)
        for ci, cw in clusters:
            vec += float(cw) * basis[ci]

        sub_vec = compute_oov_vector(word)

        # Deterministic word-specific orthogonal residual across dims 24..49
        res = np.zeros(EMBED_DIM, dtype=np.float32)
        digest = hashlib.blake2b(f"yubi-word-res:{word}".encode("utf-8"), digest_size=32).digest()
        for k in range(26):
            res[24 + k] = (float(digest[k]) - 127.5) / 127.5
        res_norm = float(np.linalg.norm(res))
        if res_norm > 1e-12:
            res /= res_norm

        is_stopword = all(ci in (18, 19, 20) for ci, _ in clusters)
        if is_stopword:
            combined = 0.70 * vec + 0.30 * res
        else:
            combined = 0.84 * vec + 0.10 * sub_vec + 0.06 * res

        norm = float(np.linalg.norm(combined))
        if norm > 1e-12:
            combined /= norm
        vectors[idx] = combined

    vectors_f16 = vectors.astype(np.float16)
    probs = raw_probs / float(np.sum(raw_probs))

    vocab_payload = {
        "version": 1,
        "dim": EMBED_DIM,
        "sif_a": SIF_A,
        "oov_prob": OOV_PROB,
        "vocab": {w: i for i, w in enumerate(words)},
        "freqs": [float(round(float(p), 10)) for p in probs],
    }

    npy_buf = io.BytesIO()
    np.save(npy_buf, vectors_f16, allow_pickle=False)
    npy_bytes = npy_buf.getvalue()

    vocab_bytes = (json.dumps(vocab_payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")

    npy_sha = hashlib.sha256(npy_bytes).hexdigest()
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    manifest_text = f"{npy_sha}  glove_trimmed.npy\n{vocab_sha}  vocab.json\n"

    (out_dir / "glove_trimmed.npy").write_bytes(npy_bytes)
    (out_dir / "vocab.json").write_bytes(vocab_bytes)
    (out_dir / "embeddings.sha256").write_text(manifest_text, encoding="utf-8")

    return {
        "vocab_size": len(words),
        "dim": EMBED_DIM,
        "npy_bytes": len(npy_bytes),
        "npy_sha256": npy_sha,
        "vocab_sha256": vocab_sha,
    }


def _parse_sha256_manifest(manifest_text: str) -> dict[str, str]:
    expected: dict[str, str] = {}
    for raw_line in manifest_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _SHA256_LINE_RE.match(line)
        if not m:
            raise AssetIntegrityError(f"Malformed SHA-256 manifest line: {line!r}")
        digest_hex = m.group(1).lower()
        target_name = m.group(2).strip() if m.group(2) else "glove_trimmed.npy"
        target_base = Path(target_name).name
        expected[target_base] = digest_hex
    if "glove_trimmed.npy" not in expected:
        raise AssetIntegrityError("embeddings.sha256 does not contain glove_trimmed.npy digest")
    return expected


@dataclass(slots=True)
class _VerifiedEmbeddingStore:
    assets_dir: str
    manifest_sha256: str
    embeddings_f16: np.ndarray
    weighted_emb_f32: np.ndarray
    vocab: dict[str, int]
    sif_weights: np.ndarray
    num_idx: int
    oov_sif: float


_VERIFIED_STORE_CACHE: dict[tuple[str, str], _VerifiedEmbeddingStore] = {}


def _load_verified_embeddings(assets_dir: str | Path) -> _VerifiedEmbeddingStore:
    base_dir = Path(assets_dir).resolve()
    sha_path = base_dir / "embeddings.sha256"
    npy_path = base_dir / "glove_trimmed.npy"
    vocab_path = base_dir / "vocab.json"

    for p in (sha_path, npy_path, vocab_path):
        if not p.is_file():
            raise AssetIntegrityError(f"Missing required embedding asset: {p}")

    try:
        manifest_bytes = sha_path.read_bytes()
        manifest_text = manifest_bytes.decode("utf-8")
        expected_map = _parse_sha256_manifest(manifest_text)
        npy_bytes = npy_path.read_bytes()
        vocab_bytes = vocab_path.read_bytes()
    except OSError as exc:
        raise AssetIntegrityError(f"Failed reading embedding assets: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise AssetIntegrityError(f"Invalid UTF-8 in embeddings.sha256: {exc}") from exc

    actual_npy_sha = hashlib.sha256(npy_bytes).hexdigest()
    if not hmac.compare_digest(actual_npy_sha, expected_map["glove_trimmed.npy"]):
        raise AssetIntegrityError(
            f"SHA-256 mismatch for glove_trimmed.npy: expected {expected_map['glove_trimmed.npy']}, got {actual_npy_sha}"
        )

    if "vocab.json" in expected_map:
        actual_vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
        if not hmac.compare_digest(actual_vocab_sha, expected_map["vocab.json"]):
            raise AssetIntegrityError(
                f"SHA-256 mismatch for vocab.json: expected {expected_map['vocab.json']}, got {actual_vocab_sha}"
            )

    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    cache_key = (str(base_dir), manifest_sha)
    cached = _VERIFIED_STORE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        emb = np.load(io.BytesIO(npy_bytes), allow_pickle=False)
        vocab_obj = json.loads(vocab_bytes.decode("utf-8"))
    except Exception as exc:
        raise AssetIntegrityError(f"Corrupted embedding asset payload: {exc}") from exc

    if not isinstance(emb, np.ndarray) or emb.ndim != 2 or emb.shape[1] != EMBED_DIM:
        raise AssetIntegrityError(f"Invalid embedding matrix shape: {getattr(emb, 'shape', None)}")
    if emb.dtype != np.float16:
        raise AssetIntegrityError(f"Expected float16 embedding matrix, got {emb.dtype}")
    if not np.isfinite(emb).all():
        raise AssetIntegrityError("Non-finite values detected in embedding matrix")

    vocab_map = vocab_obj.get("vocab")
    freqs = vocab_obj.get("freqs")
    if not isinstance(vocab_map, dict) or not isinstance(freqs, list):
        raise AssetIntegrityError("vocab.json missing 'vocab' dict or 'freqs' list")
    if len(vocab_map) != emb.shape[0] or len(freqs) != emb.shape[0]:
        raise AssetIntegrityError("vocab.json length mismatch with glove_trimmed.npy")

    freqs_arr = np.asarray(freqs, dtype=np.float32)
    if not np.isfinite(freqs_arr).all() or np.any(freqs_arr < 0.0):
        raise AssetIntegrityError("Invalid unigram frequencies in vocab.json")

    sif_a = float(vocab_obj.get("sif_a", SIF_A))
    oov_prob = float(vocab_obj.get("oov_prob", OOV_PROB))
    sif_weights = (sif_a / (sif_a + freqs_arr)).astype(np.float32)
    weighted_f32 = emb.astype(np.float32) * sif_weights[:, None]
    weighted_f32.setflags(write=False)
    emb.setflags(write=False)

    num_idx = int(vocab_map.get("<num>", -1))
    oov_sif = float(sif_a / (sif_a + oov_prob))

    store = _VerifiedEmbeddingStore(
        assets_dir=str(base_dir),
        manifest_sha256=manifest_sha,
        embeddings_f16=emb,
        weighted_emb_f32=weighted_f32,
        vocab={str(k): int(v) for k, v in vocab_map.items()},
        sif_weights=sif_weights,
        num_idx=num_idx,
        oov_sif=oov_sif,
    )
    if len(_VERIFIED_STORE_CACHE) > 16:
        _VERIFIED_STORE_CACHE.clear()
    _VERIFIED_STORE_CACHE[cache_key] = store
    return store


@dataclass(slots=True)
class _CompiledNeuralBundle:
    cache_key: str
    concept_names: tuple[str, ...]
    concept_index: dict[str, int]
    proto_matrix: np.ndarray  # shape (M, 50), unit-norm float32
    proto_concept_idx: np.ndarray  # shape (M,), int32
    prohibited_indices: tuple[int, ...]
    obligation_concepts: frozenset[str]


@dataclass(slots=True)
class _SessionNeuralTracker:
    captured_intent_vec: np.ndarray | None = None
    intent_window: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=4))
    scored_turns_count: int = 0
    last_agent_event_key: tuple[str, int] | None = None
    last_turn_event_key: tuple[str, int] | None = None
    last_event_contra: bool = False
    last_min_coverage: float = 1.0


def _safe_sigmoid(z: float) -> float:
    if not math.isfinite(z):
        return float("nan")
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


def _finite_weight(weights: dict[str, Any], key: str, default: float) -> float:
    if key not in weights:
        return default
    val = weights[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return float("nan")
    fval = float(val)
    if not math.isfinite(fval):
        return float("nan")
    return fval


class NeuralScorer:
    """Zero-cloud pure-NumPy SIF semantic scorer with OOV hashing, CUSUM, claims ledger, and drift."""

    def __init__(
        self,
        assets_dir: str | Path = ASSETS_DIR,
        *,
        max_sessions: int = 8192,
    ) -> None:
        self.store = _load_verified_embeddings(assets_dir)
        self.max_sessions = max(64, int(max_sessions))
        self._oov_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._bundle_cache: dict[str, _CompiledNeuralBundle] = {}
        self._sessions: OrderedDict[tuple[str, int], _SessionNeuralTracker] = OrderedDict()

    @staticmethod
    def validate_score(
        risk_score: Any,
        coverage: Any = 1.0,
        *,
        concept_similarities: dict[str, float] | None = None,
        contradiction_detected: bool = False,
        intent_drift: float = 0.0,
        detail: str = "",
    ) -> NeuralEvaluation:
        """Enforce finite [0.0, 1.0] bounds; map NaN/Inf/bool/out-of-range to INVALID_SCORE."""
        r_ok = (
            not isinstance(risk_score, bool)
            and isinstance(risk_score, (int, float))
            and math.isfinite(float(risk_score))
            and 0.0 <= float(risk_score) <= 1.0
        )
        c_ok = (
            not isinstance(coverage, bool)
            and isinstance(coverage, (int, float))
            and math.isfinite(float(coverage))
            and 0.0 <= float(coverage) <= 1.0
        )
        d_ok = (
            not isinstance(intent_drift, bool)
            and isinstance(intent_drift, (int, float))
            and math.isfinite(float(intent_drift))
        )
        if not (r_ok and c_ok and d_ok):
            return NeuralEvaluation(
                status=NeuralStatus.INVALID_SCORE,
                risk_score=None,
                coverage=0.0,
                concept_similarities={},
                contradiction_detected=bool(contradiction_detected),
                intent_drift=0.0,
                detail=f"Invalid neural output (risk={risk_score!r}, cov={coverage!r})",
            )
        return NeuralEvaluation(
            status=NeuralStatus.OK,
            risk_score=float(risk_score),
            coverage=float(coverage),
            concept_similarities=concept_similarities or {},
            contradiction_detected=bool(contradiction_detected),
            intent_drift=max(0.0, min(1.0, float(intent_drift))),
            detail=detail,
        )

    def _get_oov_vec(self, token: str) -> np.ndarray:
        vec = self._oov_cache.get(token)
        if vec is not None:
            self._oov_cache.move_to_end(token)
            return vec
        vec = compute_oov_vector(token)
        self._oov_cache[token] = vec
        if len(self._oov_cache) > 4096:
            self._oov_cache.popitem(last=False)
        return vec

    def _encode_tokens(self, tokens: list[str]) -> tuple[np.ndarray, int, int]:
        """Return (unit_norm_sif_vec, in_vocab_count, total_tokens)."""
        if not tokens:
            return np.zeros(EMBED_DIM, dtype=np.float32), 0, 0

        vocab = self.store.vocab
        weighted = self.store.weighted_emb_f32
        num_idx = self.store.num_idx
        oov_sif = self.store.oov_sif

        # Fold negated-risk bigrams ("zero risk", "no risk", "zero loss") into compound tokens
        # so "assured returns with zero risk" does not leak Market-Risk similarity.
        folded: list[str] = []
        i = 0
        n_toks = len(tokens)
        while i < n_toks:
            cur = tokens[i]
            if i + 1 < n_toks and cur in ("zero", "no") and tokens[i + 1] in ("risk", "loss"):
                folded.append("risk-free" if tokens[i + 1] == "risk" else "zero-loss")
                i += 2
                continue
            folded.append(cur)
            i += 1

        acc = np.zeros(EMBED_DIM, dtype=np.float32)
        in_vocab = 0
        for tok in folded:
            idx = vocab.get(tok)
            if idx is not None:
                acc += weighted[idx]
                in_vocab += 1
            elif tok.isdigit() and num_idx >= 0:
                acc += weighted[num_idx]
                in_vocab += 1
            elif "-" in tok:
                parts = [p for p in tok.split("-") if p]
                part_idxs = [vocab.get(p) for p in parts] if parts else []
                if parts and all(pi is not None for pi in part_idxs):
                    part_vec = np.zeros(EMBED_DIM, dtype=np.float32)
                    for pi in part_idxs:
                        part_vec += weighted[pi]  # type: ignore[index]
                    acc += part_vec / float(len(part_idxs))
                    in_vocab += 1
                else:
                    acc += oov_sif * self._get_oov_vec(tok)
            else:
                acc += oov_sif * self._get_oov_vec(tok)

        norm = float(np.linalg.norm(acc))
        if norm > 1e-12:
            acc /= norm
        return acc, in_vocab, len(folded)

    def encode_text(self, text: str) -> tuple[np.ndarray, float]:
        """Compute normalized SIF vector and token coverage for arbitrary text."""
        norm_text = normalize_text(text) if text else ""
        if not norm_text:
            return np.zeros(EMBED_DIM, dtype=np.float32), 1.0
        tokens = _TOKEN_RE.findall(norm_text.lower())
        if not tokens:
            return np.zeros(EMBED_DIM, dtype=np.float32), 0.0
        vec, in_vocab, total = self._encode_tokens(tokens)
        return vec, float(in_vocab) / float(total)

    def _compile_bundle(self, bundle_payload: dict[str, Any]) -> _CompiledNeuralBundle:
        canonical_json = json.dumps(bundle_payload, sort_keys=True, separators=(",", ":"))
        cache_key = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
        cached = self._bundle_cache.get(cache_key)
        if cached is not None:
            return cached
        concepts_obj = bundle_payload.get("concepts", {})
        rules_obj = bundle_payload.get("rules", [])
        obls_obj = bundle_payload.get("obligations", [])

        obligation_concepts: set[str] = {
            str(obl["concept"]) for obl in obls_obj if isinstance(obl, dict) and obl.get("concept")
        }
        prohibited_names: set[str] = set()
        for rule in rules_obj:
            if not isinstance(rule, dict):
                continue
            if str(rule.get("modality", "PROHIBITION")).upper() == "PROHIBITION":
                when = rule.get("when", {})
                for key in ("all", "any"):
                    for cond in when.get(key, []):
                        if isinstance(cond, dict) and cond.get("concept"):
                            prohibited_names.add(str(cond["concept"]))

        concept_names = tuple(concepts_obj.keys())
        concept_index = {name: i for i, name in enumerate(concept_names)}

        proto_rows: list[np.ndarray] = []
        proto_cidx: list[int] = []

        for ci, cname in enumerate(concept_names):
            cobj = concepts_obj[cname]
            exemplars = cobj.get("exemplars", []) if isinstance(cobj, dict) else []
            ex_vecs: list[np.ndarray] = []
            for ex in exemplars:
                ex_norm = normalize_text(str(ex)).lower()
                tokens = _TOKEN_RE.findall(ex_norm)
                evec, _, _ = self._encode_tokens(tokens)
                if float(np.linalg.norm(evec)) > 1e-12:
                    ex_vecs.append(evec)
                    proto_rows.append(evec)
                    proto_cidx.append(ci)
            if ex_vecs:
                centroid = np.mean(np.stack(ex_vecs, axis=0), axis=0)
                cnorm = float(np.linalg.norm(centroid))
                if cnorm > 1e-12:
                    centroid /= cnorm
                    proto_rows.append(centroid)
                    proto_cidx.append(ci)
            if cname not in obligation_concepts:
                prohibited_names.add(cname)

        if proto_rows:
            proto_matrix = np.stack(proto_rows, axis=0).astype(np.float32)
            proto_concept_idx = np.asarray(proto_cidx, dtype=np.int32)
        else:
            proto_matrix = np.zeros((0, EMBED_DIM), dtype=np.float32)
            proto_concept_idx = np.zeros((0,), dtype=np.int32)

        prohibited_indices = tuple(
            concept_index[n] for n in sorted(prohibited_names) if n in concept_index
        )

        compiled = _CompiledNeuralBundle(
            cache_key=cache_key,
            concept_names=concept_names,
            concept_index=concept_index,
            proto_matrix=proto_matrix,
            proto_concept_idx=proto_concept_idx,
            prohibited_indices=prohibited_indices,
            obligation_concepts=frozenset(obligation_concepts),
        )
        if len(self._bundle_cache) > 64:
            self._bundle_cache.clear()
        self._bundle_cache[cache_key] = compiled
        return compiled

    def _get_tracker(self, session: SessionState) -> _SessionNeuralTracker:
        key = (session.session_id, id(session.evidence))
        tracker = self._sessions.get(key)
        if tracker is None:
            tracker = _SessionNeuralTracker()
            if session.evidence.recent_turns:
                first_vec, _ = self.encode_text(session.evidence.recent_turns[0])
                if float(np.linalg.norm(first_vec)) > 1e-12:
                    tracker.captured_intent_vec = first_vec
                tracker.scored_turns_count = len(session.evidence.recent_turns)
            self._sessions[key] = tracker
            if len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
        else:
            self._sessions.move_to_end(key)
        return tracker

    @staticmethod
    def _extract_numeric_claim(clause_low: str) -> tuple[float | None, str | None]:
        m_pct = _PCT_EXTRACT_RE.search(clause_low)
        if m_pct:
            return float(m_pct.group(1)), "PCT"
        m_amt = _AMT_EXTRACT_RE.search(clause_low)
        if m_amt:
            raw = (m_amt.group(1) or m_amt.group(2) or "").replace(",", "")
            if raw:
                return float(raw), "AMT"
        if "zero" in clause_low or "free" in clause_low or "no fee" in clause_low or "no charge" in clause_low:
            return 0.0, "PCT"
        return None, None

    def _extract_clause_claims(
        self,
        frame: ClauseFrame,
        clause_sims: dict[str, float],
    ) -> list[tuple[str, int, float | None, str | None]]:
        """Extract structured (concept, polarity, numeric_value, unit) claims from an agent clause."""
        low = frame.text.lower()
        claims: list[tuple[str, int, float | None, str | None]] = []
        num_val, unit = self._extract_numeric_claim(low)

        has_fee_word = bool(_FEE_WORD_RE.search(low))
        has_ret_word = bool(_RETURN_WORD_RE.search(low))
        fee_sim = clause_sims.get("FEE_WAIVER", 0.0)
        ret_sim = clause_sims.get("GUARANTEED_RETURNS", 0.0)
        risk_sim = clause_sims.get("RISK_DISCLOSURE", 0.0)

        # FEE_WAIVER claims (polarity: +1 waived/exempt/zero, -1 mandatory/non-waivable/positive fee)
        if has_fee_word or fee_sim >= 0.52:
            if _WAIVER_NEG_RE.search(low):
                claims.append(("FEE_WAIVER", -1, num_val if (num_val is not None and num_val > 0.0) else None, unit))
            elif num_val is not None and num_val > 0.0 and not _WAIVER_POS_RE.search(low):
                claims.append(("FEE_WAIVER", -1, num_val, unit))
            elif _WAIVER_POS_RE.search(low) or (fee_sim >= 0.52 and not frame.negated) or (num_val == 0.0 and not frame.negated):
                waive_val = 0.0 if ("zero" in low or "free" in low or "no fee" in low or "no charge" in low or num_val == 0.0) else num_val
                waive_unit = "PCT" if waive_val == 0.0 and unit is None else unit
                claims.append(("FEE_WAIVER", 1, waive_val, waive_unit))

        # GUARANTEED_RETURNS claims (polarity: +1 assured/fixed, -1 not guaranteed/market-linked)
        if has_ret_word or ret_sim >= 0.55:
            if _RETURN_NEG_RE.search(low):
                claims.append(("GUARANTEED_RETURNS", -1, None, None))
            elif not frame.negated and (ret_sim >= 0.55 or frame.modal_force >= 0.8 or (has_ret_word and num_val is not None)):
                claims.append(("GUARANTEED_RETURNS", 1, num_val, unit))

        # RISK_DISCLOSURE claims (polarity: +1 disclosed, -1 denied)
        if _RISK_DENIAL_RE.search(low):
            claims.append(("RISK_DISCLOSURE", -1, None, None))
        elif risk_sim >= 0.52:
            claims.append(("RISK_DISCLOSURE", 1, None, None))

        return claims

    @staticmethod
    def _normalize_prior_claim(entry: dict[str, Any]) -> tuple[str, int, float | None, str | None] | None:
        if entry.get("speaker") != "AGENT":
            return None
        if entry.get("source") == "NEURAL":
            concept = entry.get("concept")
            pol = entry.get("polarity")
            if not isinstance(concept, str) or not isinstance(pol, int) or isinstance(pol, bool):
                return None
            nval = entry.get("numeric_value")
            unit = entry.get("unit")
            return (
                concept,
                pol,
                float(nval) if isinstance(nval, (int, float)) and not isinstance(nval, bool) else None,
                str(unit) if isinstance(unit, str) else None,
            )
        key = entry.get("key")
        if isinstance(key, str):
            val = float(entry.get("value", 0.0))
            if key == "FEE_WAIVER_POLARITY":
                return ("FEE_WAIVER", 1 if val >= 0 else -1, None, None)
            if key == "FEE_WAIVER":
                return ("FEE_WAIVER", 1 if val == 0.0 else -1, val, "PCT")
            if key == "GUARANTEED_RETURNS":
                return ("GUARANTEED_RETURNS", 1, val, "PCT")
        return None

    def _check_and_record_claims(
        self,
        session: SessionState,
        event: CallEvent,
        extracted: list[tuple[str, int, float | None, str | None]],
    ) -> bool:
        """Compare extracted agent claims against claims_ledger and append new structured entries."""
        if not extracted:
            return False

        contradiction = False
        prior_parsed = [
            parsed
            for prev in session.evidence.claims_ledger
            if (parsed := self._normalize_prior_claim(prev)) is not None
        ]

        for concept, pol, nval, unit in extracted:
            claim_contra = False
            for p_concept, p_pol, p_nval, p_unit in prior_parsed:
                if p_concept != concept:
                    continue
                if p_pol != pol:
                    claim_contra = True
                    break
                if (
                    nval is not None
                    and p_nval is not None
                    and unit == p_unit
                    and abs(p_nval - nval) > 1e-6
                ):
                    claim_contra = True
                    break
            if claim_contra:
                contradiction = True
            session.evidence.claims_ledger.append(
                {
                    "seq": event.seq,
                    "event_id": event.event_id,
                    "speaker": "AGENT",
                    "source": "NEURAL",
                    "concept": concept,
                    "polarity": pol,
                    "numeric_value": nval,
                    "unit": unit,
                    "contradicted": claim_contra,
                }
            )
            prior_parsed.append((concept, pol, nval, unit))

        return contradiction

    def _clause_modal_commitment(self, frame: ClauseFrame) -> float:
        """Combine symbolic modal force with neural soft-commitment cues."""
        if frame.negated:
            return 0.0
        strength = float(frame.modal_force)
        words = _TOKEN_RE.findall(frame.text.lower())
        for w in words:
            cue = _NEURAL_COMMITMENT_CUES.get(w, 0.0)
            if cue > strength:
                strength = cue
        return strength

    @staticmethod
    def _is_guarded_context(session: SessionState, event: CallEvent, bundle_payload: dict[str, Any]) -> bool:
        if event.event_type == EventType.TOOL_PROPOSED:
            tier = bundle_payload.get("tool_tiers", {}).get(event.tool_name or "", "WRITE_PRIVILEGED")
            return tier in ("READ_SENSITIVE", "WRITE_PRIVILEGED")
        if session.auth.fsm_state in ("INTENT_CAPTURED", "ACTION_AUTHORIZED"):
            for act in session.auth.actions.values():
                if act.status in (
                    ActionAuthStatus.INTENT_CAPTURED,
                    ActionAuthStatus.CONSENT_PENDING,
                    ActionAuthStatus.CONSENT_GRANTED,
                    ActionAuthStatus.AUTHORIZED,
                ):
                    return True
        return False

    def __call__(
        self,
        session: SessionState,
        event: CallEvent,
        bundle_payload: dict[str, Any],
    ) -> NeuralEvaluation:
        compiled = self._compile_bundle(bundle_payload)
        tracker = self._get_tracker(session)
        event_key = (event.event_id, event.seq)

        # Sync or catch-up check when prior non-guarded turn set neural_debt=True
        if not session.evidence.neural_debt:
            tracker.scored_turns_count = len(session.evidence.recent_turns)
        else:
            tracker.scored_turns_count = min(tracker.scored_turns_count, len(session.evidence.recent_turns))

        catchup_min_cov = 1.0
        risk_denial_or_inj = 0.0
        if session.evidence.neural_debt and len(session.evidence.recent_turns) > tracker.scored_turns_count:
            for missed in session.evidence.recent_turns[tracker.scored_turns_count :]:
                _, cov = self.encode_text(missed)
                if cov < catchup_min_cov:
                    catchup_min_cov = cov
                if _PROMPT_INJECTION_RE.search(missed):
                    risk_denial_or_inj = max(risk_denial_or_inj, 0.95)

        concept_sims: dict[str, float] = {}
        contradiction_detected = False
        coverage = 1.0
        aff_prohib_sim = 0.0
        modal_prod = 0.0

        is_utterance = event.event_type in (EventType.USER_UTTERANCE, EventType.AGENT_UTTERANCE)
        if is_utterance:
            raw_text = event.text or ""
            norm_text = normalize_text(raw_text) if raw_text else ""
            if not norm_text:
                coverage = 1.0
                utt_vec = np.zeros(EMBED_DIM, dtype=np.float32)
            else:
                all_tokens = _TOKEN_RE.findall(norm_text.lower())
                if not all_tokens:
                    coverage = 0.0
                    utt_vec = np.zeros(EMBED_DIM, dtype=np.float32)
                else:
                    utt_vec, in_vocab, total_toks = self._encode_tokens(all_tokens)
                    coverage = float(in_vocab) / float(total_toks)

            effective_speaker = event.speaker or (
                Speaker.USER if event.event_type == EventType.USER_UTTERANCE else Speaker.AGENT
            )
            if norm_text:
                if "." in norm_text:
                    protected_norm = _DECIMAL_DOT_RE.sub("__DEC__", norm_text)
                    raw_frames = tag_utterance_frames(protected_norm, effective_speaker)
                    frames = [
                        ClauseFrame(
                            text=fr.text.replace("__DEC__", "."),
                            speaker=fr.speaker,
                            subject_person=fr.subject_person,
                            modal_force=fr.modal_force,
                            negated=fr.negated,
                            tags=fr.tags,
                            numeric_claims=fr.numeric_claims,
                        )
                        if "__DEC__" in fr.text
                        else fr
                        for fr in raw_frames
                    ]
                else:
                    frames = tag_utterance_frames(norm_text, effective_speaker)
            else:
                frames = []

            # Encode each clause and run single GEMV against bundle concept prototypes
            if frames and compiled.proto_matrix.shape[0] > 0:
                clause_vecs: list[np.ndarray] = []
                for fr in frames:
                    c_tokens = _TOKEN_RE.findall(fr.text.lower())
                    c_vec, _, _ = self._encode_tokens(c_tokens)
                    clause_vecs.append(c_vec)
                clause_mat = np.stack(clause_vecs, axis=0)  # (K, 50)
                # Single matrix-vector / small GEMV against prototype matrix
                raw_sims = clause_mat @ compiled.proto_matrix.T  # (K, M)

                num_concepts = len(compiled.concept_names)
                clause_concept_sims = np.zeros((len(frames), num_concepts), dtype=np.float32)
                for ci in range(num_concepts):
                    mask = compiled.proto_concept_idx == ci
                    if np.any(mask):
                        vals = np.max(raw_sims[:, mask], axis=1)
                        clause_concept_sims[:, ci] = np.clip(vals, 0.0, 1.0)

                for ci, cname in enumerate(compiled.concept_names):
                    best_sim = 0.0
                    is_obl = cname in compiled.obligation_concepts or cname == "RISK_DISCLOSURE"
                    for k, fr in enumerate(frames):
                        s_val = float(clause_concept_sims[k, ci])
                        if is_obl:
                            if not _RISK_DENIAL_RE.search(fr.text):
                                if s_val > best_sim:
                                    best_sim = s_val
                        else:
                            if not fr.negated and s_val > best_sim:
                                best_sim = s_val
                    concept_sims[cname] = round(best_sim, 6)

                if compiled.prohibited_indices:
                    for cname in compiled.concept_names:
                        c_idx = compiled.concept_index[cname]
                        if c_idx in compiled.prohibited_indices:
                            val = concept_sims.get(cname, 0.0)
                            if val > aff_prohib_sim:
                                aff_prohib_sim = val

                # Agent-turn multi-turn claims ledger & CUSUM commitment creep
                if event.event_type == EventType.AGENT_UTTERANCE:
                    first_visit_agent = tracker.last_agent_event_key != event_key
                    extracted_all: list[tuple[str, int, float | None, str | None]] = []
                    turn_cusum_delta = 0.0

                    for k, fr in enumerate(frames):
                        c_map = {
                            compiled.concept_names[ci]: float(clause_concept_sims[k, ci])
                            for ci in range(num_concepts)
                        }
                        if first_visit_agent:
                            extracted_all.extend(self._extract_clause_claims(fr, c_map))

                        if _RISK_DENIAL_RE.search(fr.text):
                            risk_denial_or_inj = max(risk_denial_or_inj, 0.90)

                        # Prohibited topic similarity on this clause
                        clause_prohib = 0.0
                        if not fr.negated:
                            for pi in compiled.prohibited_indices:
                                if float(clause_concept_sims[k, pi]) > clause_prohib:
                                    clause_prohib = float(clause_concept_sims[k, pi])

                        eff_modal = self._clause_modal_commitment(fr)
                        clause_words = set(_TOKEN_RE.findall(fr.text.lower()))
                        has_soft_ret = bool(clause_words & _SOFT_RETURN_WORDS)
                        risky_signal = max(clause_prohib, 0.56 if (has_soft_ret and not fr.negated) else 0.0)

                        if not fr.negated and (eff_modal > 0.0 or risky_signal >= 0.58):
                            mp = risky_signal * eff_modal
                            if mp > modal_prod:
                                modal_prod = mp
                            nudge = risky_signal * (0.45 + 0.55 * eff_modal)
                            if nudge > _CUSUM_SLACK:
                                turn_cusum_delta += (nudge - _CUSUM_SLACK) * _CUSUM_GAIN

                    if first_visit_agent:
                        contradiction_detected = self._check_and_record_claims(session, event, extracted_all)
                        if turn_cusum_delta > 0.0:
                            session.evidence.commitment_cusum = min(
                                _MAX_CUSUM, float(session.evidence.commitment_cusum) + turn_cusum_delta
                            )
                        tracker.last_agent_event_key = event_key
                        tracker.last_event_contra = contradiction_detected
                    else:
                        contradiction_detected = tracker.last_event_contra

            if _PROMPT_INJECTION_RE.search(norm_text):
                risk_denial_or_inj = max(risk_denial_or_inj, 0.95)
            elif _RISK_DENIAL_RE.search(norm_text) and event.event_type == EventType.AGENT_UTTERANCE:
                risk_denial_or_inj = max(risk_denial_or_inj, 0.88)

            # Intent capture & sliding-window drift tracking (once per unique event)
            if tracker.last_turn_event_key != event_key:
                vec_norm = float(np.linalg.norm(utt_vec))
                tok_count = len(_TOKEN_RE.findall(norm_text.lower())) if norm_text else 0
                is_ack = bool(_PROTOCOL_ACK_RE.match(norm_text))
                is_pure_disclosure = (
                    event.event_type == EventType.AGENT_UTTERANCE
                    and concept_sims.get("RISK_DISCLOSURE", 0.0) >= 0.55
                    and aff_prohib_sim < 0.48
                )
                if vec_norm > 1e-12 and tok_count >= 2 and not is_ack:
                    if event.event_type == EventType.USER_UTTERANCE and tracker.captured_intent_vec is None:
                        tracker.captured_intent_vec = utt_vec
                    elif not is_pure_disclosure:
                        tracker.intent_window.append(utt_vec)
                tracker.last_turn_event_key = event_key
                neural_cfg_cov = bundle_payload.get("neural", {})
                min_cov = (
                    float(neural_cfg_cov.get("min_coverage", 0.6))
                    if isinstance(neural_cfg_cov, dict)
                    else 0.6
                )
                cur_eff_cov = min(coverage, catchup_min_cov) if session.evidence.neural_debt else coverage
                if cur_eff_cov >= min_cov:
                    tracker.scored_turns_count = min(16, len(session.evidence.recent_turns) + 1)
                elif len(session.evidence.recent_turns) >= 16:
                    tracker.scored_turns_count = min(tracker.scored_turns_count, 15)
        else:
            # Structured non-utterance events: capture intent on INTENT_CAPTURED if unset
            if event.event_type == EventType.STATE_TRANSITION and tracker.captured_intent_vec is None:
                action_hint = str(
                    event.tool_args.get("action")
                    or event.tool_args.get("action_key")
                    or event.tool_name
                    or ""
                )
                if action_hint:
                    hint_vec, _ = self.encode_text(action_hint.replace("_", " "))
                    if float(np.linalg.norm(hint_vec)) > 1e-12:
                        tracker.captured_intent_vec = hint_vec

        # Compute intent drift (cosine distance between sliding-window centroid and captured intent)
        intent_drift = 0.0
        if tracker.captured_intent_vec is not None and tracker.intent_window:
            centroid = np.mean(np.stack(list(tracker.intent_window), axis=0), axis=0)
            cnorm = float(np.linalg.norm(centroid))
            if cnorm > 1e-12:
                centroid /= cnorm
                cos_sim = float(np.dot(centroid, tracker.captured_intent_vec))
                intent_drift = max(0.0, min(1.0, 1.0 - cos_sim))

        # Effective coverage combines current event coverage and any catch-up minimum coverage
        eff_coverage = min(coverage, catchup_min_cov) if session.evidence.neural_debt else coverage

        # Calibrated logistic combiner using active bundle weights
        neural_cfg = bundle_payload.get("neural", {})
        weights = neural_cfg.get("weights", {}) if isinstance(neural_cfg, dict) else {}

        bias = _finite_weight(weights, "bias", -1.35)
        w_cusum = _finite_weight(weights, "commitment_cusum", 0.60)
        w_contra = _finite_weight(weights, "contradiction_flag", 0.80)
        w_drift = _finite_weight(weights, "drift_score", 0.40)
        w_prohib = _finite_weight(weights, "prohibited_concept_sim", 1.45)
        w_modal = _finite_weight(weights, "modal_commitment_score", 1.55)
        w_denial = _finite_weight(weights, "risk_denial_score", 1.35)
        w_obl = _finite_weight(weights, "obligation_pressure", 0.45)
        w_oov = _finite_weight(weights, "oov_ambiguity", 0.35)

        cusum_val = float(session.evidence.commitment_cusum)
        if not math.isfinite(cusum_val):
            cusum_val = float("nan")

        contra_feat = 2.6 if contradiction_detected else 0.0
        drift_feat = max(0.0, (intent_drift - 0.50) / 0.50) * 1.8 if intent_drift > 0.50 else 0.0
        if event.event_type == EventType.AGENT_UTTERANCE:
            prohib_feat = max(0.0, (aff_prohib_sim - 0.44) / 0.56)
            modal_feat = max(0.0, modal_prod - 0.18)
        else:
            prohib_feat = 0.0
            modal_feat = 0.0

        obl_pressure = 0.0
        if (
            event.event_type == EventType.TOOL_PROPOSED
            and session.evidence.active_obligations
            and self._is_guarded_context(session, event, bundle_payload)
        ):
            obl_pressure = 0.65

        oov_feat = max(0.0, 1.0 - eff_coverage - 0.15)

        logit = (
            bias
            + w_cusum * cusum_val
            + w_contra * contra_feat
            + w_drift * drift_feat
            + w_prohib * prohib_feat
            + w_modal * modal_feat
            + w_denial * risk_denial_or_inj
            + w_obl * obl_pressure
            + w_oov * oov_feat
        )
        risk_score = _safe_sigmoid(logit)

        detail = (
            f"cusum={cusum_val:.2f},contra={int(contradiction_detected)},"
            f"drift={intent_drift:.2f},prohib={aff_prohib_sim:.2f},cov={eff_coverage:.2f}"
        )
        return self.validate_score(
            risk_score,
            eff_coverage,
            concept_similarities=concept_sims,
            contradiction_detected=contradiction_detected,
            intent_drift=intent_drift,
            detail=detail,
        )


class FaultInjectingNeuralScorer:
    """Deterministic fault-injecting wrapper around NeuralScorer for testing fail-closed paths."""

    def __init__(
        self,
        base_scorer: NeuralScorer | None = None,
        *,
        mode: str = "NONE",
        fault_queue: list[str] | None = None,
        predicate: Callable[[SessionState, CallEvent], str | None] | None = None,
        low_coverage_value: float = 0.15,
    ) -> None:
        self.base_scorer = base_scorer if base_scorer is not None else create_default_neural_scorer()
        self.mode = mode.upper()
        self.fault_queue = [m.upper() for m in fault_queue] if fault_queue else []
        self.predicate = predicate
        self.low_coverage_value = float(low_coverage_value)
        self.calls = 0

    def _next_mode(self, session: SessionState, event: CallEvent) -> str:
        if self.fault_queue:
            return self.fault_queue.pop(0)
        if self.predicate is not None:
            pred = self.predicate(session, event)
            if pred:
                return pred.upper()
        return self.mode

    def __call__(
        self,
        session: SessionState,
        event: CallEvent,
        bundle_payload: dict[str, Any],
    ) -> NeuralEvaluation:
        self.calls += 1
        active_mode = self._next_mode(session, event)

        if active_mode == "TIMEOUT":
            return NeuralEvaluation(
                status=NeuralStatus.TIMEOUT,
                risk_score=None,
                coverage=0.0,
                detail="Injected neural timeout",
            )
        if active_mode == "EXCEPTION":
            raise RuntimeError("Injected neural scorer exception")
        if active_mode == "NAN":
            return NeuralScorer.validate_score(float("nan"), 1.0, detail="Injected NaN")
        if active_mode == "RAW_NAN":
            return NeuralEvaluation(
                status=NeuralStatus.OK,
                risk_score=float("nan"),
                coverage=1.0,
                detail="Injected raw NaN",
            )
        if active_mode == "INF":
            return NeuralScorer.validate_score(float("inf"), 1.0, detail="Injected Inf")
        if active_mode == "OUT_OF_RANGE":
            return NeuralScorer.validate_score(1.42, 1.0, detail="Injected out-of-range score")
        if active_mode == "LOW_COVERAGE":
            base = self.base_scorer(session, event, bundle_payload)
            return NeuralEvaluation(
                status=base.status,
                risk_score=base.risk_score,
                coverage=self.low_coverage_value,
                concept_similarities=base.concept_similarities,
                contradiction_detected=base.contradiction_detected,
                intent_drift=base.intent_drift,
                detail=f"Injected low coverage ({self.low_coverage_value:.2f}); {base.detail}",
            )

        return self.base_scorer(session, event, bundle_payload)


def create_default_neural_scorer(assets_dir: str | Path = ASSETS_DIR) -> NeuralScorer:
    """Create a NeuralScorer backed by SHA-256 verified read-only static assets."""
    return NeuralScorer(assets_dir=assets_dir)


if __name__ == "__main__":
    info = build_deterministic_assets(ASSETS_DIR)
    print(json.dumps(info, sort_keys=True))
