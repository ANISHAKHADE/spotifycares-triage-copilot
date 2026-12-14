"""Cheap local metrics so headline numbers don't depend on an LLM judge."""
from __future__ import annotations

import re

import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support


def token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", str(text).lower()))


def overlap(a: str, b: str) -> float:
    sa, sb = token_set(a), token_set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def faithfulness(answer: str, contexts: list[str]) -> float:
    return max((overlap(answer, c) for c in contexts), default=0.0)


def relevancy(answer: str, question: str) -> float:
    return overlap(answer, question)


def context_precision_at_k(retrieved_intents: list[str], gold_intent: str) -> float:
    if not retrieved_intents:
        return 0.0
    hits = [1.0 if i == gold_intent else 0.0 for i in retrieved_intents]
    # average precision
    acc = 0.0
    seen = 0.0
    for k, h in enumerate(hits, 1):
        seen += h
        if h:
            acc += seen / k
    denom = sum(hits) or 1.0
    return acc / denom


def classification_scores(y_true, y_pred, labels) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": {lab: float(v) for lab, v in zip(labels, f)},
    }
