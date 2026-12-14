"""Deterministic escalation: risk keywords, takeover/billing gold rules, confidence floor."""
from __future__ import annotations

from dataclasses import dataclass

import config
from src.intents import RISK_KEYWORDS
from src.weak_label import escalate_gold


@dataclass
class EscalationDecision:
    escalate: bool
    reason: str
    policy: str  # auto_handle | escalate


def decide(intent: str, confidence: float, customer_text: str) -> EscalationDecision:
    gold_esc, gold_reason = escalate_gold(customer_text)
    if gold_esc:
        return EscalationDecision(
            True, f"policy flag: {gold_reason}", "escalate"
        )

    low = customer_text.lower()
    matched = [kw for kw in RISK_KEYWORDS if kw in low]
    if matched:
        return EscalationDecision(
            True, f"risk keyword(s): {', '.join(matched[:3])}", "escalate"
        )

    if confidence < config.CONFIDENCE_THRESHOLD:
        return EscalationDecision(
            True,
            f"classifier confidence {confidence:.2f} < {config.CONFIDENCE_THRESHOLD:.2f} ({intent})",
            "escalate",
        )

    return EscalationDecision(
        False,
        f"confidence {confidence:.2f} on {intent}; no risk flags",
        "auto_handle",
    )
