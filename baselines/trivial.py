"""Trivial baseline: majority intent + canned reply + never escalate."""
from __future__ import annotations

CANNED = "Sorry to hear that. Please try restarting the app and write back if it continues."


class TrivialBaseline:
    name = "trivial"
    majority = "other_feedback"

    def predict(self, text: str, retrieved: list[dict] | None = None) -> dict:
        return {
            "intent": self.majority,
            "confidence": 1.0,
            "escalate": False,
            "draft": CANNED,
        }
