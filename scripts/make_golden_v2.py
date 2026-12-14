"""Step 1 of golden v2: SAMPLE ONLY (no labels).

Why: v1 golden rows were picked where keyword rules and seed-kNN agreed, so the keyword baseline scores
100% on it by construction. v2 samples rows WITHOUT looking at agreement; labels come later from an
independent labeller (scripts/llm_batch.py), never from the keyword LFs.

Slices (so every claim in the report can say which population it is about):
  A_random  natural distribution (production-like; includes the ~66% of tweets no keyword rule fires on)
  B_strat   per-intent coverage, chosen by a cheap keyword HINT (hint is never used as a label)
  C_risk    messages containing risk words, so escalation has real positives and near-miss negatives
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.intents import INTENTS, RISK_KEYWORDS
from src.weak_label import escalate_gold, lf_vote


def _ids(path: Path) -> set[str]:
    if not Path(path).exists():
        return set()
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path, dtype={"tweet_id": str})
    return set(df["tweet_id"].astype(str))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-random", type=int, default=90)
    ap.add_argument("--per-intent", type=int, default=14)
    ap.add_argument("--n-risk", type=int, default=40)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--force", action="store_true", help="re-sample (INVALIDATES any labels you already made)")
    a = ap.parse_args(argv)
    if Path(config.GOLDEN_V2_UNLABELED).exists() and not a.force:
        sys.exit(f"{config.GOLDEN_V2_UNLABELED.name} already exists. Re-sampling would orphan your labels. Use --force only if you mean it "
                 "(then also delete data/golden/label_batches/ and golden_v2.csv).")

    pairs = pd.read_parquet(config.PAIRS_PATH)
    pairs["tweet_id"] = pairs["tweet_id"].astype(str)
    # Never reuse anything the classifier trained on or the old circular golden set.
    # (Pool overlap is handled by rebuild_pool.py, which excludes golden, and re-checked by harness_v2's leakage guard.)
    seen = _ids(config.TRAIN_PATH) | _ids(config.GOLDEN_PATH)
    elig = pairs[~pairs["tweet_id"].isin(seen)].drop_duplicates("customer_text").reset_index(drop=True)
    elig["lf_hint"] = [lf_vote(t)[0] for t in elig["customer_text"]]
    elig["risk_hint"] = [
        bool(escalate_gold(t)[0] or any(k in t.lower() for k in RISK_KEYWORDS)) for t in elig["customer_text"]
    ]
    print(f"eligible pairs: {len(elig)} (excluded {len(seen)} seen ids)")

    rng = np.random.RandomState(a.seed)
    chosen: dict[str, str] = {}

    def take(df: pd.DataFrame, n: int, name: str):
        df = df[~df["tweet_id"].isin(chosen)]
        if len(df) == 0:
            return
        idx = rng.choice(len(df), size=min(n, len(df)), replace=False)
        for tid in df.iloc[idx]["tweet_id"]:
            chosen[tid] = name

    take(elig, a.n_random, "A_random")
    for intent in INTENTS:
        take(elig[elig["lf_hint"] == intent], a.per_intent, "B_strat")
    take(elig[elig["risk_hint"]], a.n_risk, "C_risk")

    out = elig[elig["tweet_id"].isin(chosen)].copy()
    out["slice"] = out["tweet_id"].map(chosen)
    out = out.sample(frac=1.0, random_state=a.seed).reset_index(drop=True)  # shuffle so batches mix slices
    out.insert(0, "gid", np.arange(1, len(out) + 1))
    cols = ["gid", "tweet_id", "slice", "customer_text", "agent_reply", "is_dm", "lf_hint", "risk_hint"]
    config.GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    out[cols].to_csv(config.GOLDEN_V2_UNLABELED, index=False)
    print(out["slice"].value_counts().to_dict(), "| lf_hint fired:", int((out["lf_hint"] != "ABSTAIN").sum()))
    print(f"wrote {len(out)} rows -> {config.GOLDEN_V2_UNLABELED}")


if __name__ == "__main__":
    main()
