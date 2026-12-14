"""Evaluate trivial + keyword + hybrid agent on the golden set. No LLM required."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from baselines.keyword import KeywordBaseline
from baselines.trivial import TrivialBaseline
from eval.judge import judge_batch
from eval.metrics import classification_scores, context_precision_at_k, faithfulness
from src.agent import SupportAgent
from src.intents import INTENTS


def _safe_div(a, b) -> float:
    return float(a / b) if b else 0.0


def eval_system(name: str, predict_fn, gold: pd.DataFrame) -> dict:
    y_true = gold["intent"].tolist()
    y_pred, esc_pred, esc_true = [], [], gold["should_escalate"].astype(bool).tolist()
    faiths, ctxps = [], []
    rows_for_judge = []
    for _, row in gold.iterrows():
        out = predict_fn(row["customer_text"])
        y_pred.append(out["intent"])
        esc_pred.append(bool(out["escalate"]))
        retrieved = out.get("retrieved") or []
        ctxps.append(
            context_precision_at_k([r.get("intent", "") for r in retrieved], row["intent"])
        )
        faiths.append(
            faithfulness(out.get("draft", ""), [r.get("agent_reply", "") for r in retrieved])
        )
        rows_for_judge.append(
            {
                "message": row["customer_text"],
                "draft": out.get("draft", ""),
                "retrieved": retrieved,
            }
        )

    tp = sum(t and p for t, p in zip(esc_true, esc_pred))
    fp = sum((not t) and p for t, p in zip(esc_true, esc_pred))
    fn = sum(t and (not p) for t, p in zip(esc_true, esc_pred))
    scores = classification_scores(y_true, y_pred, INTENTS)
    judge = judge_batch(rows_for_judge[:30], use_llm=False)
    return {
        "name": name,
        **scores,
        "escalation_precision": _safe_div(tp, tp + fp),
        "escalation_recall": _safe_div(tp, tp + fn),
        "escalation_f1": _safe_div(2 * tp, 2 * tp + fp + fn) if (tp + fp + fn) else 0.0,
        "context_precision": float(sum(ctxps) / len(ctxps)) if ctxps else 0.0,
        "faithfulness": float(sum(faiths) / len(faiths)) if faiths else 0.0,
        "reply_quality_local": judge["mean_local_quality"],
    }


def main():
    gold = pd.read_csv(config.GOLDEN_PATH)
    agent = SupportAgent(mock_llm=True)
    trivial = TrivialBaseline()
    keyword = KeywordBaseline()

    def agent_pred(text: str):
        r = agent.handle(text)
        return {
            "intent": r.intent,
            "escalate": r.escalate,
            "draft": r.draft_reply,
            "retrieved": r.retrieved,
        }

    def kw_pred(text: str):
        retrieved = agent.index.query(text, top_k=3)
        out = keyword.predict(text, retrieved)
        out["retrieved"] = retrieved
        return out

    def triv_pred(text: str):
        out = trivial.predict(text)
        out["retrieved"] = []
        return out

    results = [
        eval_system("trivial", triv_pred, gold),
        eval_system("keyword", kw_pred, gold),
        eval_system("hybrid_minilm_logreg_rag", agent_pred, gold),
    ]
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out = config.EVAL_DIR / "headline.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
