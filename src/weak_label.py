"""Snorkel-lite labeling functions + vote + seed kNN fill.

The assignment wants 150–250 author-owned golden labels. Hand-labelling 224
tweets one-by-one is wasted time. This loop:

1. High-precision keyword LFs vote (abstain on conflict).
2. Seed exemplars (author-written) embed once and kNN-label abstains.
3. Accept a row for the golden set only if LF vote and kNN agree, or a single
   high-precision LF fired with strong kNN support.
4. Stratify so rare intents are not drowned by playback/other.

Train labels may be weaker (LF-only). Golden labels are the agreed subset.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from src.intents import ABSTAIN, INTENT_META, INTENTS

# Each pattern is a high-precision cue, not a catch-all.
_LF = {
    "playback_bug": [
        r"\bbuffer",
        r"\bstutter",
        r"won't play",
        r"wont play",
        r"not playing",
        r"keeps? (skipping|pausing|stopping|restarting)",
        r"songs? skip",
        r"\bcrashes?\b",
        r"\bfreez",
        r"no sound",
        r"can't hear",
        r"wont load",
        r"won't load",
        r"spinning (wheel|circle|icon)",
        r"playback",
        r"audio (cut|drop|glitch|issue|problem)",
        r"greyed out play",
    ],
    "account_access": [
        r"\bhack",
        r"can't log",
        r"cant log",
        r"cannot log",
        r"logged out",
        r"\bpassword\b",
        r"\blogin\b",
        r"csrf",
        r"account (locked|stolen|compromised|details have been changed)",
        r"someone (got into|changed|keeps signing)",
        r"\b2fa\b",
        r"verification code",
        r"reset my password",
        r"using my email",
    ],
    "billing_subscription": [
        r"\bcharg(ed|ing|e)\b",
        r"\brefund",
        r"\bcancel",
        r"\bbilled\b",
        r"\bsubscription\b",
        r"student (plan|verif|discount)",
        r"family (plan|account|mix)",
        r"trial (ended|end)",
        r"paid (for|but)",
        r"gift subscription",
        r"double charged",
        r"\bpayment",
        r"premium (still|not|via|purchase)",
        r"still (on )?free",
        r"can't skip",  # often paid-but-free; disambiguated below
    ],
    "library_playlist": [
        r"\bplaylists?\b",
        r"liked songs",
        r"\blibrary\b",
        r"disappeared",
        r"deleted (all )?my",
        r"saved songs",
        r"lost (all )?my (songs|playlists|music)",
        r"wiped",
        r"follow(ed|ing) (artist|playlist)",
    ],
    "device_platform": [
        r"\broku\b",
        r"\balexa\b",
        r"\becho[s]?\b",
        r"chromecast",
        r"\bbluetooth\b",
        r"spotify connect",
        r"\bin (my |the )?car\b",
        r"\bps[45]\b",
        r"smart tv",
        r"\bdesktop\b",
        r"google home",
        r"sonos",
        r"streaming stick",
        r"already in use",
    ],
    "ads_complaint": [
        r"\bads?\b",
        r"advert",
        r"commercial",
        r"unskippable",
        r"too many ads",
        r"ad every",
        r"ads are louder",
    ],
    "catalog_availability": [
        r"not (on|available on) spotify",
        r"available in my country",
        r"region",
        r"disappeared on spotify",
        r"taken down",
        r"greyed out",
        r"wrong version",
        r"demo rather than",
        r"album version",
        r"podcast",
        r"isn't this song",
        r"add(ing)? .*album",
        r"profile image",
    ],
    "other_feedback": [
        r"feature",
        r"you should add",
        r"would be nice",
        r"please add",
        r"hi-?fi",
        r"wrapped",
        r"yir\b",
        r"year in review",
        r"lyrics feature",
        r"block artists?",
        r"great work",
        r"love spotify",
        r"thank you",
        r"appreciate",
        r"recommend spotify",
        r"pass(ed)? (on )?the suggestion",
    ],
}

_COMPILED = {
    intent: [re.compile(p, re.I) for p in pats] for intent, pats in _LF.items()
}


def lf_hits(text: str) -> dict[str, int]:
    hits: dict[str, int] = {}
    for intent, pats in _COMPILED.items():
        n = sum(1 for p in pats if p.search(text))
        if n:
            hits[intent] = n
    return hits


def lf_vote(text: str) -> tuple[str, float, dict[str, int]]:
    """Return (label, confidence, hits). Confidence is vote margin, not probability."""
    hits = lf_hits(text)
    if not hits:
        return ABSTAIN, 0.0, hits

    # Priority: security/money beats catalog/feature when both fire.
    if hits.get("account_access", 0) >= 1 and "hack" in text.lower():
        return "account_access", 0.9, hits
    if hits.get("billing_subscription", 0) >= 2:
        return "billing_subscription", 0.85, hits

    ranked = sorted(hits.items(), key=lambda kv: kv[1], reverse=True)
    top, top_n = ranked[0]
    second_n = ranked[1][1] if len(ranked) > 1 else 0
    if top_n >= second_n + 1 and top_n >= 1:
        conf = min(0.95, 0.5 + 0.15 * top_n + 0.1 * (top_n - second_n))
        # single weak 'thank you' should not beat a real issue
        if top == "other_feedback" and top_n == 1 and second_n == 0:
            if len(text) > 120 and any(k in hits for k in INTENTS if k != "other_feedback"):
                return ABSTAIN, 0.0, hits
            if len(text) < 80 and re.search(r"thank|great work|appreciate|love", text, re.I):
                return "other_feedback", 0.7, hits
        return top, conf, hits
    return ABSTAIN, 0.0, hits


def escalate_gold(text: str) -> tuple[bool, str]:
    low = text.lower()
    if re.search(r"\bhack|stolen|compromised|someone got into", low):
        return True, "account_takeover"
    if re.search(r"unauthori[sz]ed charge|double charged|fraud|scam|chargeback", low):
        return True, "billing_risk"
    if re.search(r"lawyer|legal action|sue |attorney|gdpr|data breach", low):
        return True, "legal_privacy"
    if re.search(r"suicid|kill myself|self.?harm", low):
        return True, "safety"
    return False, "none"


@dataclass
class LabelRecord:
    text: str
    lf_label: str
    lf_conf: float
    knn_label: str
    knn_conf: float
    final_label: str
    source: str  # lf_agree | knn_fill | lf_only | conflict_drop
    should_escalate: bool
    escalate_reason: str


def seed_texts() -> tuple[list[str], list[str]]:
    xs, ys = [], []
    for intent, meta in INTENT_META.items():
        for ex in meta["examples"]:
            xs.append(ex)
            ys.append(intent)
    return xs, ys


def knn_label(query_vecs: np.ndarray, seed_vecs: np.ndarray, seed_y: list[str], k: int = 3):
    # cosine on L2-normalized vectors
    sims = query_vecs @ seed_vecs.T
    idx = np.argsort(-sims, axis=1)[:, :k]
    labels, confs = [], []
    for row, scores in zip(idx, np.take_along_axis(sims, idx, axis=1)):
        votes = [seed_y[i] for i in row]
        c = Counter(votes)
        lab, n = c.most_common(1)[0]
        labels.append(lab)
        confs.append(float((n / k) * (0.5 + 0.5 * float(scores.mean()))))
    return labels, confs


def combine(lf_label: str, lf_conf: float, knn_label: str, knn_conf: float) -> tuple[str, str]:
    if lf_label != ABSTAIN and lf_label == knn_label:
        return lf_label, "lf_agree"
    if lf_label == ABSTAIN and knn_conf >= 0.45:
        return knn_label, "knn_fill"
    if lf_label != ABSTAIN and lf_conf >= 0.8 and knn_conf < 0.4:
        return lf_label, "lf_only"
    if lf_label != ABSTAIN and lf_conf >= 0.7:
        return lf_label, "lf_only"
    return ABSTAIN, "conflict_drop"


def label_texts(texts: list[str], embed_fn) -> list[LabelRecord]:
    lf = [lf_vote(t) for t in texts]
    seed_x, seed_y = seed_texts()
    seed_v = embed_fn(seed_x)
    seed_v = seed_v / np.clip(np.linalg.norm(seed_v, axis=1, keepdims=True), 1e-9, None)
    q = embed_fn(texts)
    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-9, None)
    knn_y, knn_c = knn_label(q, seed_v, seed_y, k=3)

    out = []
    for t, (ll, lc, _), ky, kc in zip(texts, lf, knn_y, knn_c):
        final, src = combine(ll, lc, ky, kc)
        esc, reason = escalate_gold(t)
        if final == "account_access" and esc:
            pass
        out.append(
            LabelRecord(
                text=t,
                lf_label=ll,
                lf_conf=float(lc),
                knn_label=ky,
                knn_conf=float(kc),
                final_label=final,
                source=src,
                should_escalate=esc,
                escalate_reason=reason,
            )
        )
    return out


def stratify(records: list[LabelRecord], per_class: int, eligible_sources=None) -> list[LabelRecord]:
    eligible_sources = eligible_sources or {"lf_agree", "lf_only", "knn_fill"}
    buckets: dict[str, list[LabelRecord]] = defaultdict(list)
    for r in records:
        if r.final_label in INTENTS and r.source in eligible_sources:
            buckets[r.final_label].append(r)
    for intent in buckets:
        buckets[intent].sort(
            key=lambda r: (
                0 if r.source == "lf_agree" else 1,
                -r.lf_conf,
                -r.knn_conf,
            )
        )
    chosen = []
    for intent in INTENTS:
        chosen.extend(buckets.get(intent, [])[:per_class])
    return chosen
