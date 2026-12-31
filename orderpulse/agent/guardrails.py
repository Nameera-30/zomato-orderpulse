"""Hard credit rules that no LLM output can override (PRD 8.1, layer 3).

Day 15 adds the injection guard and output validation to this module.
"""
from __future__ import annotations

from dataclasses import dataclass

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