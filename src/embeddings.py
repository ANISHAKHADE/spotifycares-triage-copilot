"""Local MiniLM embeddings with a TF-IDF fallback so the pipeline never hard-fails."""
from __future__ import annotations

import numpy as np

import config

_MODEL = None
_BACKEND = None


class _TfidfFallback:
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(max_features=768, ngram_range=(1, 2))
        self._fitted = False

    def encode(self, texts, **kwargs):
        texts = list(texts)
        if not self._fitted:
            matrix = self.vectorizer.fit_transform(texts)
            self._fitted = True
        else:
            matrix = self.vectorizer.transform(texts)
        return matrix.toarray().astype("float32")


def get_embedder():
    global _MODEL, _BACKEND
    if _MODEL is not None:
        return _MODEL
    try:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(config.EMBED_MODEL)
        _BACKEND = f"sentence-transformers ({config.EMBED_MODEL})"
    except Exception as exc:  # pragma: no cover
        print(f"[embeddings] MiniLM unavailable ({exc!r}); TF-IDF fallback")
        _MODEL = _TfidfFallback()
        _BACKEND = "tfidf-fallback"
    return _MODEL


def backend_name() -> str:
    get_embedder()
    return _BACKEND


def embed(texts) -> np.ndarray:
    model = get_embedder()
    texts = list(texts)
    if hasattr(model, "encode"):
        vecs = model.encode(
            texts,
            show_progress_bar=len(texts) > 64,
            batch_size=64,
            convert_to_numpy=True,
        )
    else:
        vecs = model.encode(texts)
    return np.asarray(vecs, dtype="float32")
