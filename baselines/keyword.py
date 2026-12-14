"""Simple keyword baseline — second of the two required baselines."""
from __future__ import annotations

from src.escalate import decide
from src.generate import extractive_reply
from src.weak_label import lf_vote


class KeywordBaseline:
    name = "keyword"

    def predict(self, text: str, retrieved: list[dict] | None = None) -> dict:
        label, conf, _ = lf_vote(text)
        if label == "ABSTAIN":
            label, conf = "other_feedback", 0.35
        decision = decide(label, conf, text)
        draft = extractive_reply(retrieved or [])
        return {
            "intent": label,
            "confidence": conf,
            "escalate": decision.escalate,
            "draft": draft,
        }
