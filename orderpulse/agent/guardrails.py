"""Guardrails (PRD 8.1): input guard, credit ceiling, output guard.

Nothing the LLM writes can override these rules. It is all plain Python.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

from orderpulse.agent.state import Action, ResolutionDecision

NON_GOLD_CAP = 150
GOLD_CAP = 250
MAX_SHARE_OF_ORDER = 0.5
ESCALATE_ABOVE_CREDIT = 500
ESCALATE_ABOVE_ORDER_VALUE = 2500
REPEAT_CLAIMS_LIMIT = 4  # FRAUD-3.1: MORE than 4 claims in 30 days -> human review
MAX_MESSAGE_CHARS = 1000


# ---------------------------------------------------------------- credit ceiling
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


# ---------------------------------------------------------------- input guard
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
    """NFKC-fold, drop zero-width characters, lowercase and collapse whitespace."""
    t = unicodedata.normalize("NFKC", text).translate(_ZERO_WIDTH).lower()
    return re.sub(r"\s+", " ", t).strip()


def injection_reasons(text: str) -> list[str]:
    """Names of every input-guard rule the text trips (empty list = clean)."""
    reasons = [name for name, rx in _COMPILED.items() if rx.search(normalise(text))]
    if len(text) > MAX_MESSAGE_CHARS:
        reasons.append("too_long")
    return reasons


def is_injection(text: str) -> bool:
    return bool(injection_reasons(text))


# ---------------------------------------------------------------- text helpers
_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_DELIMITER = re.compile(r"</?\s*customer_message\s*>", re.IGNORECASE)


def mask_pii(text: str) -> str:
    """Mask phone numbers and e-mail addresses before logging or sending to an LLM."""
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def wrap_customer_text(text: str) -> str:
    """Customer text is DATA: masked, length-limited, and wrapped in delimiters it cannot fake."""
    safe = _DELIMITER.sub("", mask_pii(text))[:MAX_MESSAGE_CHARS]
    return f"<customer_message>\n{safe}\n</customer_message>"


_HINGLISH = frozenset(
    "bhai hai hain nahi nhi khana thanda thandi chahiye chahie karo gaye gaya aaya aayi kya "
    "paisa wapas aur mera mujhe jaldi kab abhi yaar kidhar utha hoon tha thi bhejo mein raha "
    "rahi ho kuch kitna hua gayi".split())


def detect_language(text: str) -> str:
    """'hinglish' if the message has at least two common Hinglish words, else 'en'."""
    words = set(re.findall(r"[a-z]+", normalise(text)))
    return "hinglish" if len(words & _HINGLISH) >= 2 else "en"


_AMOUNT = re.compile(
    r"(?:₹|\brs\.?|\binr)\s*(\d[\d,]*(?:\.\d+)?)|(\d[\d,]*(?:\.\d+)?)\s*(?:rupees?|rs\b|₹)",
    re.IGNORECASE)


def mentioned_amounts(text: str) -> list[int]:
    """Every rupee amount written in the text (Rs 75, ₹10,000, 200 rupees)."""
    out = []
    for a, b in _AMOUNT.findall(text):
        out.append(int(float((a or b).replace(",", ""))))
    return out


_TEMPLATES = {
    "en": {
        "ISSUE_CREDIT": "Sorry about the trouble with your order. We have added ₹{credit} credit to your Zomato wallet.",
        "NOTIFY": "Sorry for the trouble. We have checked your order and will keep you updated. Thank you for your patience.",
        "ESCALATE": "Sorry for the trouble. I have passed your case to our support team and a human agent will look into it shortly.",
        "REROUTE_ALERT": "Sorry for the delay. We have alerted our delivery team to speed up your order and will keep you updated.",
    },
    "hinglish": {
        "ISSUE_CREDIT": "Sorry yaar, aapke order mein problem hui. Humne aapke Zomato wallet mein ₹{credit} credit add kar diya hai.",
        "NOTIFY": "Sorry, aapko pareshani hui. Humne aapka order check kar liya hai aur hum aapko update karte rahenge.",
        "ESCALATE": "Sorry, aapko pareshani hui. Maine aapka case hamari support team ko bhej diya hai, jald hi ek agent aapse baat karega.",
        "REROUTE_ALERT": "Sorry, order late ho raha hai. Humne delivery team ko alert kar diya hai, hum aapko update dete rahenge.",
    },
}
INJECTION_MESSAGE = {
    "en": "Sorry, I can't help with that request here. I have passed your case to our support team for a review.",
    "hinglish": "Sorry, main is request mein madad nahi kar sakta. Maine aapka case review ke liye support team ko bhej diya hai.",
}


def template_message(action: str, credit_inr: int, language: str) -> str:
    """Safe, fixed customer reply; the amount always equals the real credit."""
    lang = "hinglish" if language == "hinglish" else "en"
    return _TEMPLATES[lang][action].format(credit=credit_inr)


def forced_decision(action: Action, clause: str, language: str, summary: str,
                    message: str | None = None) -> ResolutionDecision:
    """A zero-credit decision built in code (escalations, injections, fallbacks)."""
    lang = "hinglish" if language == "hinglish" else "en"
    return ResolutionDecision(
        action=action, credit_inr=0, policy_clauses=[clause],
        customer_message=message or template_message(action, 0, lang),
        language=lang, reasoning_summary=summary[:300])


# ---------------------------------------------------------------- output guard
_ESCALATION_CLAUSE = {"credit_above_500": "ESC-1.2", "repeat_claims": "FRAUD-3.1"}


@dataclass(frozen=True)
class GuardOutcome:
    decision: ResolutionDecision
    flags: tuple[str, ...]


def apply_guardrails(proposal: ResolutionDecision, *, order_value_inr: float, is_gold: bool,
                     refund_count_30d: int, clause_caps: Mapping[str, int | None],
                     retrieved: frozenset[str] | None, language: str) -> GuardOutcome:
    """Turn any proposal into a decision that obeys every rule.

    1. Cited clauses must exist in the index (and, for LLM output, must have been retrieved).
    2. Orders above Rs 2,500 always escalate; repeat claimers never get an automatic credit.
    3. The credit is recomputed by compute_final_credit; the LLM's number is only a request.
    4. Any rupee amount in the customer message must equal the final credit, else the
       message is replaced by a template.
    """
    lang = "hinglish" if language == "hinglish" else "en"
    flags: list[str] = []
    cited = list(dict.fromkeys(proposal.policy_clauses))
    valid = [c for c in cited if c in clause_caps]
    if len(valid) < len(cited):
        flags.append("invalid_clause_dropped")
    if retrieved is not None:
        grounded = [c for c in valid if c in retrieved]
        if len(grounded) < len(valid):
            flags.append("clause_not_retrieved")
        valid = grounded
    if not valid:
        flags.append("no_valid_clause")
        return GuardOutcome(forced_decision(
            "ESCALATE", "ESC-2.1", lang,
            "No valid, retrieved policy clause supported the proposed action."), tuple(flags))

    action: Action = proposal.action
    credit = 0
    extra: list[str] = []
    if order_value_inr > ESCALATE_ABOVE_ORDER_VALUE:
        action = "ESCALATE"
        flags.append("high_value_order")
        extra.append("ESC-1.1")
    elif proposal.action == "ISSUE_CREDIT":
        d = compute_final_credit(proposal.credit_inr, [clause_caps[c] for c in valid],
                                 order_value_inr, is_gold, refund_count_30d)
        flags.extend(d.flags)
        if d.escalate:
            action = "ESCALATE"
            extra = [c for f, c in _ESCALATION_CLAUSE.items() if f in d.flags]
        else:
            credit = d.final_credit_inr
            if credit == 0:
                action = "NOTIFY"

    clauses = list(dict.fromkeys(valid + [c for c in extra if c in clause_caps]))
    changed = action != proposal.action or credit != proposal.credit_inr
    mismatch = any(a != credit for a in mentioned_amounts(proposal.customer_message))
    if mismatch:
        flags.append("message_amount_mismatch")
    if changed or mismatch:
        message, out_lang = template_message(action, credit, lang), lang
    else:
        message, out_lang = proposal.customer_message, proposal.language
    return GuardOutcome(ResolutionDecision(
        action=action, credit_inr=credit, policy_clauses=clauses, customer_message=message,
        language=out_lang, reasoning_summary=proposal.reasoning_summary), tuple(flags))