"""Build customer→brand pairs from the SpotifyCares slice of TWCS."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import config
from src.clean import ascii_ratio, customer_core, is_dm_redirect, redact


def find_source_csv() -> Path:
    for p in config.TWCS_CANDIDATES:
        if p and Path(p).exists() and Path(p).stat().st_size > 1000:
            return Path(p)
    raise FileNotFoundError(
        "No tweet CSV found. Place twcs.csv somewhere listed in config.TWCS_CANDIDATES "
        "or run scripts/prepare_data.py after a Kaggle download."
    )


def load_spotify_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df["inbound"] = df["inbound"].astype(str).str.lower().isin(["true", "1"])
    if df["author_id"].eq(config.BRAND).any():
        return df
    # Full TWCS: keep brand + inbound mentions in one extra filter pass if needed
    return df


def extract_pairs(df: pd.DataFrame) -> pd.DataFrame:
    brand = df[(df["author_id"] == config.BRAND) & (~df["inbound"])]
    cust = df[df["inbound"]].drop_duplicates("tweet_id").set_index("tweet_id")
    rows = []
    for _, reply in brand.iterrows():
        pid = reply.get("in_response_to_tweet_id")
        if pid not in cust.index:
            continue
        c = cust.loc[pid]
        if isinstance(c, pd.DataFrame):
            c = c.iloc[0]
        raw_c = str(c["text"])
        raw_a = str(reply["text"])
        core = customer_core(raw_c)
        if len(core) < config.MIN_CUSTOMER_CHARS:
            continue
        if ascii_ratio(core) < config.ASCII_RATIO_MIN:
            continue
        rows.append(
            {
                "tweet_id": str(c.name),
                "reply_id": str(reply["tweet_id"]),
                "customer_raw": raw_c,
                "agent_raw": raw_a,
                "customer_text": redact(raw_c),
                "agent_reply": redact(raw_a),
                "core": core,
                "is_dm": is_dm_redirect(raw_a),
            }
        )
    out = pd.DataFrame(rows).drop_duplicates("tweet_id")
    return out
