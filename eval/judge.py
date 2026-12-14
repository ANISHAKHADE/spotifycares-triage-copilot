"""LLM-as-judge with a local rubric fallback + two-prompt agreement.

Default path is the local rubric (zero tokens). If an API key exists, we score a
30-example slice twice (strict vs lenient) and report agreement vs the rubric.
"""
from __future__ import annotations

import json
import os
import re

from eval.metrics import faithfulness, relevancy


def local_rubric(row: dict) -> dict:
    """Author-style 1–5 scores from cheap, inspectable signals."""
    draft = row["draft"]
    q = row["message"]
    ctx = [r["agent_reply"] for r in row.get("retrieved", [])]
    faith = faithfulness(draft, ctx) if ctx else 0.0
    rel = relevancy(draft, q)
    # Escalation agreement is binary elsewhere; here we score reply quality.
    score = 1 + 2 * faith + 2 * rel
    score = float(max(1.0, min(5.0, score)))
    return {
        "faithfulness": round(faith, 3),
        "relevancy": round(rel, 3),
        "reply_quality": round(score, 2),
        "method": "local_rubric",
    }


def _llm_score(draft: str, message: str, contexts: list[str], strict: bool) -> float | None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    tone = (
        "Be strict. Penalize any ungrounded advice. 3 is a typical historical paraphrase."
        if strict
        else "Be lenient. Reward helpful tone even if the draft is a close paraphrase."
    )
    prompt = (
        f"{tone}\nCustomer: {message}\n"
        f"Context replies: {json.dumps(contexts[:2])}\n"
        f"Draft: {draft}\n"
        "Return JSON {\"score\": <1-5 integer>} only."
    )
    try:
        import anthropic
        import config

        client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        resp = client.messages.create(
            model=config.FAST_MODEL,
            max_tokens=40,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text")
        m = re.search(r"\d", text)
        return float(m.group()) if m else None
    except Exception:
        return None


def agree(a: list[float], b: list[float]) -> dict:
    if not a:
        return {"n": 0, "exact": None, "within1": None, "pearson": None}
    exact = float(np_mean([int(x == y) for x, y in zip(a, b)]))
    within1 = float(np_mean([int(abs(x - y) <= 1) for x, y in zip(a, b)]))
    return {"n": len(a), "exact": exact, "within1": within1}


def np_mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def judge_batch(rows: list[dict], use_llm: bool = False) -> dict:
    local = [local_rubric(r) for r in rows]
    out = {"local": local, "mean_local_quality": np_mean([x["reply_quality"] for x in local])}
    if not use_llm:
        return out
    strict, lenient = [], []
    for r in rows:
        ctx = [x["agent_reply"] for x in r.get("retrieved", [])]
        s = _llm_score(r["draft"], r["message"], ctx, True)
        l = _llm_score(r["draft"], r["message"], ctx, False)
        if s is not None and l is not None:
            strict.append(s)
            lenient.append(l)
    out["llm_agreement"] = agree(strict, lenient)
    out["judge_vs_local"] = agree(strict, [round(x["reply_quality"]) for x in local[: len(strict)]])
    return out
