"""Deterministic fallback (PRD 8.1, layer 5): rules on timeline, intent and risk. No LLM.

Used when the LLM is off, times out, errors, or returns invalid output twice.
The guardrail node still clamps whatever this proposes.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from orderpulse.agent.guardrails import detect_language, forced_decision, normalise, template_message
from orderpulse.agent.state import Action, ResolutionDecision


def classify(text: str) -> set[str]:
    """Rough complaint tags from keywords: human, missing, cold, rider."""
    t = normalise(text)
    tags: set[str] = set()
    if re.search(r"\b(human|manager|insaan|insan)\b|\bagent se\b|\btalk to (?:an? )?agent\b", t):
        tags.add("human")
    if re.search(r"\bmissing\b|wrong order|galat order|\bnahi mila\b", t):
        tags.add("missing")
    if re.search(r"\bcold\b|thanda|thandi|\bspill|\bleak|gir gayi", t):
        tags.add("cold")
    if re.search(r"\brider\b|delivery partner", t):
        tags.add("rider")
    return tags


def fallback_decision(message: str, *, risk: Any | None, timeline: Any | None,
                      order_value_inr: float, is_gold: bool,
                      clause_caps: Mapping[str, int | None]) -> ResolutionDecision:
    """Rule table. Facts come from the timeline and the order record, never from the chat."""
    lang = detect_language(message)
    tags = classify(message)
    if "human" in tags:
        return forced_decision("ESCALATE", "ESC-1.3", lang, "Customer asked for a human agent.")
    if timeline is None:
        return forced_decision("ESCALATE", "ESC-2.1", lang,
                               "Order timeline unavailable, so the claim cannot be verified.")
    late = float(timeline.minutes_late)
    p = None if risk is None else float(risk.sla_breach_probability)
    value = float(order_value_inr)

    action: Action = "NOTIFY"
    clauses: list[str] = []
    request = 0
    why = ""
    override: str | None = None

    if "missing" in tags:
        action, clauses, request = "ISSUE_CREDIT", ["ITEM-1.1"], int(0.2 * value)
        why = "Missing or wrong item reported; credit within the item cap."
    elif "cold" in tags:
        action, clauses, request = "ISSUE_CREDIT", ["FOOD-1.1"], int(0.3 * value)
        why = "Cold or spilled food reported"
        if late > 15:
            clauses.append("CX-REF-2.3")
            request += int(0.2 * value)
            why += " and delivery was more than 15 minutes late"
        if is_gold:
            clauses.append("GOLD-1.5")
            if late > 15:
                clauses.append("GOLD-1.4")
        why += "."
    elif late > 15:
        action, clauses, request = "ISSUE_CREDIT", ["CX-REF-2.3"], int(0.2 * value)
        if is_gold:
            clauses.append("GOLD-1.4")
        why = f"Delivered {late:.0f} minutes after the promised ETA."
    elif "rider" in tags:
        action, clauses = "REROUTE_ALERT", ["RIDER-1.1"]
        why = "Rider issue reported; operations alerted."
    elif late <= 0:
        clauses = ["FRAUD-3.4"]
        when = timeline.delivered_at.strftime("%I:%M %p")
        why = "Timeline shows on-time delivery; the customer's late claim is not supported."
        override = (f"Sorry for the confusion. Hamare record ke hisaab se aapka order {when} par "
                    "time pe deliver hua tha. Agar koi problem hai toh bataiye, hum dekhenge."
                    if lang == "hinglish" else
                    f"Sorry for the confusion. Our records show your order was delivered at {when}, "
                    "within the promised time. If anything is wrong, please tell us and we will look into it.")
    elif p is not None and p >= 0.6:
        clauses = ["DELAY-1.1"]
        why = "High breach risk; customer notified proactively, no credit."
    else:
        clauses = ["DELAY-1.2"]
        why = "Minor delay within 15 minutes; apology only."

    clauses = [c for c in clauses if c in clause_caps]
    if not clauses:
        return forced_decision("ESCALATE", "ESC-2.1", lang, "No applicable policy clause found.")
    request = min(max(request, 0), 500)
    if action == "ISSUE_CREDIT" and request <= 0:
        action = "NOTIFY"
    credit = request if action == "ISSUE_CREDIT" else 0
    return ResolutionDecision(
        action=action, credit_inr=credit, policy_clauses=clauses,
        customer_message=override or template_message(action, credit, lang),
        language=lang, reasoning_summary=why[:300])