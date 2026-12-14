"""Rebuild the retrieval index from EVERY eligible resolved pair (no retraining of the classifier).

v1 problem: the 1,800-row pool was the earliest-by-tweet_id slice of a keyword-selected subset, which left only
88 playback precedents and 59 catalog precedents. Brute-force cosine over ~20k vectors is still instant, so index it all.
Golden rows (v1 and v2) are always excluded so retrieval can never 'find' the test question.
Pool 'intent' is only a weak keyword hint (for the proxy retrieval metric), never used for retrieval itself.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.retrieval import build_index, save_index
from src.weak_label import lf_vote


def main(argv=None):
    pairs = pd.read_parquet(config.PAIRS_PATH)
    pairs["tweet_id"] = pairs["tweet_id"].astype(str)
    excl = set()
    for p in (config.GOLDEN_V2_UNLABELED, config.GOLDEN_V2_PATH, config.GOLDEN_PATH):
        if Path(p).exists():
            excl |= set(pd.read_csv(p, dtype={"tweet_id": str})["tweet_id"])
    if not Path(config.GOLDEN_V2_UNLABELED).exists():
        print("WARNING: golden v2 not sampled yet. Run scripts/make_golden_v2.py FIRST, then rebuild the pool.")
    pool = pairs[~pairs["tweet_id"].isin(excl)].drop_duplicates("customer_text").reset_index(drop=True)
    pool["intent"] = [lf_vote(t)[0].replace("ABSTAIN", "unlabeled") for t in pool["customer_text"]]
    print(f"pool: {len(pool)} pairs (excluded {len(excl)} golden ids) | non-DM {(~pool['is_dm']).mean():.0%}")
    index = build_index(pool["customer_text"], pool["agent_reply"], pool["intent"], pool["is_dm"].astype(float))
    save_index(index, config.INDEX_PATH)
    pool[["tweet_id", "customer_text", "agent_reply", "intent", "is_dm"]].to_parquet(config.INDEX_POOL_PATH, index=False)
    print(f"index -> {config.INDEX_PATH}")


if __name__ == "__main__":
    main()
