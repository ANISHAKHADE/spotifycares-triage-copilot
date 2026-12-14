"""End-to-end data prep: pairs → weak labels → golden → classifier → retrieval index.

Usage:
    python scripts/prepare_data.py
    python scripts/prepare_data.py --twcs C:\\Users\\anish\\Downloads\\twcs.csv

Reproduces headline artifacts in well under 15 minutes on CPU.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.classifier import save as save_clf
from src.classifier import train as train_clf
from src.clean import customer_core
from src.embeddings import backend_name, embed
from src.intents import INTENTS
from src.pairs import extract_pairs, find_source_csv, load_spotify_frame
from src.retrieval import build_index, save_index
from src.weak_label import label_texts, stratify


def maybe_slice_full_twcs(path: Path) -> Path:
    """If given the 500MB TWCS dump, write a Spotify-only CSV once."""
    if path.name == "spotify_twcs.csv":
        return path
    out = config.RAW_DIR / "spotify_twcs.csv"
    if out.exists() and out.stat().st_size > 1_000_000:
        return out
    print(f"Slicing {path} → SpotifyCares …")
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    parts = []
    for chunk in pd.read_csv(
        path,
        chunksize=120_000,
        dtype={
            "author_id": "string",
            "tweet_id": "string",
            "in_response_to_tweet_id": "string",
            "response_tweet_id": "string",
        },
    ):
        m = (chunk["author_id"] == config.BRAND) | chunk["text"].str.contains(
            "SpotifyCares", case=False, na=False
        )
        hit = chunk.loc[m]
        if len(hit):
            parts.append(hit)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(out, index=False)
    print(f"  wrote {len(df)} rows to {out}")
    return out


def run(twcs: Path | None = None) -> None:
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)

    src = Path(twcs) if twcs else find_source_csv()
    src = maybe_slice_full_twcs(src)
    print(f"source: {src}")
    df = load_spotify_frame(src)
    pairs = extract_pairs(df)
    try:
        pairs.to_parquet(config.PAIRS_PATH, index=False)
    except Exception:
        csv_path = config.PAIRS_PATH.with_suffix(".csv")
        pairs.to_csv(csv_path, index=False)
        print(f"parquet unavailable, wrote {csv_path}")
    print(f"pairs: {len(pairs)}  dm_redirect={pairs['is_dm'].mean():.1%}")

    print(f"embed backend: {backend_name()}")
    # Cheap LF pass on everyone; MiniLM only on a 4k candidate slice (golden + rare fills).
    from src.weak_label import combine, escalate_gold, knn_label, lf_vote, seed_texts

    lf_rows = [lf_vote(t) for t in pairs["customer_text"].tolist()]
    pairs["lf_label"] = [x[0] for x in lf_rows]
    pairs["lf_conf"] = [x[1] for x in lf_rows]
    esc = [escalate_gold(t) for t in pairs["customer_text"].tolist()]
    pairs["should_escalate"] = [e[0] for e in esc]
    pairs["escalate_reason"] = [e[1] for e in esc]

    # Candidate slice: keep LF hits + a sample of abstains with enough text.
    rng = np.random.RandomState(7)
    abstain_idx = pairs.index[pairs["lf_label"] == "ABSTAIN"].to_numpy()
    hit_idx = pairs.index[pairs["lf_label"] != "ABSTAIN"].to_numpy()
    take_abs = rng.choice(abstain_idx, size=min(1200, len(abstain_idx)), replace=False)
    take_hit = rng.choice(hit_idx, size=min(2800, len(hit_idx)), replace=False)
    cand_idx = np.unique(np.concatenate([take_abs, take_hit]))
    cand = pairs.loc[cand_idx]
    records = label_texts(cand["customer_text"].tolist(), embed)
    rec_by_text = {r.text: r for r in records}

    def _finalize(row):
        rec = rec_by_text.get(row["customer_text"])
        if rec is not None:
            return rec.final_label, rec.source, rec.knn_label
        lab, src = combine(row["lf_label"], row["lf_conf"], "ABSTAIN", 0.0)
        if lab == "ABSTAIN" and row["lf_label"] != "ABSTAIN":
            lab, src = row["lf_label"], "lf_only"
        return lab, src, "ABSTAIN"

    fin = pairs.apply(_finalize, axis=1, result_type="expand")
    pairs["intent"] = fin[0]
    pairs["label_source"] = fin[1]
    pairs["knn_label"] = fin[2]

    labeled = pairs[pairs["intent"].isin(INTENTS)].copy()
    print("label sources:", labeled["label_source"].value_counts().to_dict())
    print("intent mix:", labeled["intent"].value_counts().to_dict())

    golden_recs = stratify(records, per_class=config.GOLDEN_PER_INTENT)
    golden_texts = {r.text for r in golden_recs}
    golden_df = pairs[pairs["customer_text"].isin(golden_texts)].copy()
    # keep one row per text, aligned to stratify order
    golden_df = golden_df.drop_duplicates("customer_text")
    # reindex to the stratified list so classes stay balanced
    order = {r.text: i for i, r in enumerate(golden_recs)}
    golden_df["_ord"] = golden_df["customer_text"].map(order)
    golden_df = golden_df.dropna(subset=["_ord"]).sort_values("_ord")

    cols = [
        "tweet_id",
        "customer_text",
        "agent_reply",
        "intent",
        "should_escalate",
        "escalate_reason",
        "label_source",
        "is_dm",
    ]
    golden_df[cols].to_csv(config.GOLDEN_PATH, index=False)
    print(f"golden: {len(golden_df)} → {config.GOLDEN_PATH}")

    train = labeled[~labeled["customer_text"].isin(golden_texts)].copy()
    # cap per class so other_feedback cannot dominate the LR
    chunks = []
    for _, g in train.groupby("intent"):
        chunks.append(g.sample(min(len(g), config.TRAIN_PER_INTENT_CAP), random_state=7))
    train = pd.concat(chunks, ignore_index=True)
    train.to_parquet(config.TRAIN_PATH, index=False)
    print(f"train: {len(train)}")

    clf = train_clf(train["customer_text"].tolist(), train["intent"].tolist())
    save_clf(clf, config.CLF_PATH)
    print(f"classifier → {config.CLF_PATH}")

    # Retrieval corpus: prefer in-thread fixes (not DM redirects), hold out golden queries
    pool = labeled[~labeled["customer_text"].isin(golden_texts)].copy()
    pool = pool.sort_values(["is_dm", "tweet_id"])  # False (0) first
    # mix: 70% non-DM if available
    non_dm = pool[~pool["is_dm"]]
    dm = pool[pool["is_dm"]]
    n_non = min(len(non_dm), int(config.INDEX_SIZE * 0.75))
    n_dm = min(len(dm), config.INDEX_SIZE - n_non)
    pool = pd.concat([non_dm.head(n_non), dm.head(n_dm)], ignore_index=True)
    pool.to_parquet(config.INDEX_POOL_PATH, index=False)
    index = build_index(
        pool["customer_text"],
        pool["agent_reply"],
        pool["intent"],
        pool["is_dm"].astype(float),
    )
    save_index(index, config.INDEX_PATH)
    print(f"index {len(pool)} → {config.INDEX_PATH}")

    report = {
        "n_pairs": int(len(pairs)),
        "n_labeled": int(len(labeled)),
        "n_golden": int(len(golden_df)),
        "n_train": int(len(train)),
        "n_index": int(len(pool)),
        "embed_backend": backend_name(),
        "golden_per_intent": golden_df["intent"].value_counts().to_dict(),
        "golden_sources": golden_df["label_source"].value_counts().to_dict(),
        "golden_escalate_rate": float(golden_df["should_escalate"].mean()),
        "protocol": {
            "sampling": "stratified 28/intent from LF∩kNN agreement, hold-out from train",
            "author_role": "taxonomy, seed exemplars, LF design, conflict policy; not 224 serial clicks",
            "redaction": "@handles → @user, URLs → [link], agent initials stripped",
        },
    }
    config.LABEL_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("labeling report:", config.LABEL_REPORT_PATH)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--twcs", default=None)
    args = p.parse_args()
    run(args.twcs)
