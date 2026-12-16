"""Brute-force cosine over ~1–2k MiniLM vectors. A vector DB is overhead at this scale."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.embeddings import embed
from src.clean import scrub_names


@dataclass
class RetrievalIndex:
    vectors: np.ndarray
    customer_texts: list[str]
    agent_replies: list[str]
    intents: list[str]
    is_dm: np.ndarray

    def query(self, text: str, top_k: int = 5, prefer_non_dm: bool = True) -> list[dict]:
        q = embed([text])[0]
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        scores = self.vectors @ q
        if prefer_non_dm:
            scores = scores - 0.03 * self.is_dm  # tiny penalty, not a hard filter
        top = np.argsort(-scores)[:top_k]
        return [
            {
                "customer_text": self.customer_texts[i],
                "agent_reply": scrub_names(self.agent_replies[i]),
                "intent": self.intents[i],
                "score": float(scores[i]),
                "is_dm": bool(self.is_dm[i]),
            }
            for i in top
        ]


def build_index(customer_texts, agent_replies, intents, is_dm) -> RetrievalIndex:
    vectors = embed(list(customer_texts))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return RetrievalIndex(
        vectors=vectors / norms,
        customer_texts=list(customer_texts),
        agent_replies=list(agent_replies),
        intents=list(intents),
        is_dm=np.asarray(is_dm, dtype=np.float32),
    )


def save_index(index: RetrievalIndex, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        vectors=index.vectors,
        is_dm=index.is_dm,
        customer_texts=np.asarray(index.customer_texts, dtype=object),
        agent_replies=np.asarray(index.agent_replies, dtype=object),
        intents=np.asarray(index.intents, dtype=object),
    )


def load_index(path: Path) -> RetrievalIndex:
    z = np.load(path, allow_pickle=True)
    return RetrievalIndex(
        vectors=z["vectors"],
        customer_texts=z["customer_texts"].tolist(),
        agent_replies=z["agent_replies"].tolist(),
        intents=z["intents"].tolist(),
        is_dm=z["is_dm"],
    )
