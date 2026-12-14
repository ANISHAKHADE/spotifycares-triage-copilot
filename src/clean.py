"""Tweet cleaning + English filter. Keep this cheap; it runs on tens of thousands of rows."""
from __future__ import annotations

import re

MENTION_RE = re.compile(r"@\w+")
URL_RE = re.compile(r"https?://\S+")
HTML_RE = re.compile(r"&\w+;")
AGENT_TAG_RE = re.compile(r"\s+/[A-Z]{1,3}\s*$")
WHITESPACE_RE = re.compile(r"\s+")

DM_PATTERNS = (
    "send us a dm",
    "send us a dm",
    "could you dm",
    "can you dm",
    "via dm",
    "direct message",
    "slide into my dms",
    "we've just sent a dm",
    "we just replied to your dm",
    "take a look backstage",
    "look under the hood",
)


def redact(text: str) -> str:
    text = URL_RE.sub("[link]", str(text))
    text = MENTION_RE.sub("@user", text)
    text = HTML_RE.sub(" ", text)
    text = AGENT_TAG_RE.sub("", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(c.isascii() for c in text) / len(text)


def is_english(text: str, min_ratio: float = 0.82) -> bool:
    return ascii_ratio(text) >= min_ratio


def is_dm_redirect(reply: str) -> bool:
    low = reply.lower()
    return any(p in low for p in DM_PATTERNS)


def customer_core(text: str) -> str:
    """Strip mentions so length/keyword checks see the actual issue."""
    return WHITESPACE_RE.sub(" ", MENTION_RE.sub(" ", str(text))).strip()
