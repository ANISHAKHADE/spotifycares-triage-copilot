"""Offline wiring test — no Kaggle, no API key."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.escalate import decide
from src.weak_label import escalate_gold, lf_vote


def test_lf():
    intent, conf, _ = lf_vote("someone hacked my account and changed the password")
    assert intent == "account_access", intent
    esc, reason = escalate_gold("someone hacked my account")
    assert esc and reason == "account_takeover"
    d = decide(intent, 0.9, "someone hacked my account")
    assert d.escalate
    intent2, _, _ = lf_vote("Spotify keeps buffering every 10 seconds")
    assert intent2 == "playback_bug", intent2
    d2 = decide("playback_bug", 0.9, "keeps buffering on wifi")
    assert not d2.escalate
    print("smoke_test ok")


if __name__ == "__main__":
    test_lf()
