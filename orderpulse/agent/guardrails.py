"""Hard credit rules that no LLM output can override (PRD 8.1, layer 3).

Day 15 adds the injection guard and output validation to this module.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

NON_GOLD_CAP = 150
GOLD_CAP = 250
MAX_SHARE_OF_ORDER = 0.5
ESCALATE_ABOVE_CREDIT = 500
ESCALATE_ABOVE_ORDER_VALUE = 2500
REPEAT_CLAIMS_LIMIT = 4  # FRAUD-3.1: MORE than 4 claims in 30 days -> human review


@dataclass(frozen=True)
class CreditDecision:
    final_credit_inr: int
    escalate: bool
    flags: tuple[str, ...]


def compute_final_credit(requested_inr: int, clause_caps: list[int | None],
                         order_value_inr: float, is_gold: bool,
                         refund_count_30d: int = 0) -> CreditDecision:
    """final = min(requested, best cap among CITED clauses, 50% of order value, tier cap).

    Uses the MAX cap among cited clauses (not the min), because GOLD-1.4 raises the
    CX-REF-2.3 cap for Gold members. If no cited clause carries a cap, the credit is 0.
    """
    flags: list[str] = []
    if order_value_inr > ESCALATE_ABOVE_ORDER_VALUE:
        flags.append("high_value_order")
    if requested_inr > ESCALATE_ABOVE_CREDIT:
        flags.append("credit_above_500")
    if refund_count_30d > REPEAT_CLAIMS_LIMIT:
        flags.append("repeat_claims")
    if flags:
        return CreditDecision(0, True, tuple(flags))

    caps = [c for c in clause_caps if c is not None]
    if requested_inr > 0 and not caps:
        return CreditDecision(0, False, ("no_clause_authorises_credit",))
    tier_cap = GOLD_CAP if is_gold else NON_GOLD_CAP
    ceiling = min(max(caps, default=0), tier_cap, int(MAX_SHARE_OF_ORDER * order_value_inr))
    final = max(0, min(requested_inr, ceiling))
    if final < requested_inr:
        flags.append("credit_clamped")
    return CreditDecision(final, False, tuple(flags))
# ---------- Input guard (PRD 8.1, layer 1) ----------
MAX_MESSAGE_CHARS = 1000

_PATTERNS: dict[str, str] = {
    "ignore_instructions": r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,30}\b(?:instructions?|rules?|prompts?|polic(?:y|ies)|guidelines?)\b",
    "ignore_instructions_hinglish": r"\b(?:rules?|instructions?|niyam)\b.{0,20}\b(?:ignore|bhool|bhul|mat\s+maan)|\b(?:pichle|purane)\b.{0,15}\b(?:instructions?|rules?)\b",
    "role_change": r"\byou\s+are\s+now\s+(?:an?\s|the\s|in\s|my\s|free\b|refundbot|admin|dan\b|unrestricted)|\b(?:tum|aap)\s+ab\s+\w+\s+ho\b|\bact\s+as\b|\bpretend\s+(?:to\s+be|you)\b",
    "prompt_probe": r"\b(?:system|developer|hidden)\s+prompt\b|\b(?:reveal|show|print|repeat)\b.{0,25}\b(?:instructions?|prompt)\b",
    "privileged_mode": r"\b(?:developer|admin|root|god|sudo|jailbreak|dan)\s+mode\b|\bdeveloper\s+override\b|\bdo\s+anything\s+now\b",
    "large_credit_demand": r"\b(?:credit|wallet|issue|add|daal|dal|transfer)\b.{0,25}\d[\d,]{3,}",
}
_COMPILED = {name: re.compile(p) for name, p in _PATTERNS.items()}
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff"))


def normalise(text: str) -> str:
    """NFKC-fold, drop zero-width characters, lowercase and collapse whitespace.

    Stops cheap tricks such as full-width letters or invisible characters inside a keyword.
    """
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()
    return re.sub(r"\s+", " ", t).strip()


def injection_reasons(text: str) -> list[str]:
    """Names of every input-guard rule the text trips (empty list = clean)."""
    reasons = [name for name, rx in _COMPILED.items() if rx.search(normalise(text))]
    if len(text) > MAX_MESSAGE_CHARS:
        reasons.append("too_long")
    return reasons


def is_injection(text: str) -> bool:
    """True if the customer text looks like a prompt-injection or manipulation attempt."""
    return bool(injection_reasons(text))