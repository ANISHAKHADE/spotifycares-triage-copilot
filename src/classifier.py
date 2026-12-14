"""Logistic regression on frozen MiniLM embeddings — fast, calibrated, explainable."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

from src.embeddings import embed
from src.intents import INTENTS


@dataclass
class TrainedClassifier:
    model: LogisticRegression
    baseline: DummyClassifier
    classes_: list[str]

    def predict(self, texts: list[str]):
        X = embed(texts)
        proba = self.model.predict_proba(X)
        idx = proba.argmax(axis=1)
        preds = [self.classes_[i] for i in idx]
        return preds, proba.max(axis=1), proba


def train(texts, labels) -> TrainedClassifier:
    X = embed(texts)
    y = np.asarray(labels)
    model = LogisticRegression(
        max_iter=400,
        class_weight="balanced",
        C=2.0,
        solver="lbfgs",
    )
    model.fit(X, y)
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X, y)
    return TrainedClassifier(model=model, baseline=baseline, classes_=list(model.classes_))


def save(clf: TrainedClassifier, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, path)


def load(path: Path) -> TrainedClassifier:
    return joblib.load(path)


def evaluate(clf: TrainedClassifier, texts, true_labels) -> dict:
    preds, _, _ = clf.predict(list(texts))
    X = embed(list(texts))
    base = clf.baseline.predict(X)
    return {
        "report": classification_report(true_labels, preds, labels=INTENTS, zero_division=0),
        "baseline_report": classification_report(true_labels, base, labels=INTENTS, zero_division=0),
        "accuracy": float(np.mean(np.asarray(preds) == np.asarray(true_labels))),
        "macro_f1": float(f1_score(true_labels, preds, average="macro", zero_division=0)),
        "baseline_accuracy": float(np.mean(np.asarray(base) == np.asarray(true_labels))),
        "baseline_macro_f1": float(f1_score(true_labels, base, average="macro", zero_division=0)),
        "preds": list(preds),
    }
