"""Central configuration. Paths, brand, thresholds, and model names live here.
v2 changes: removed hard-coded personal path, added golden-v2 paths, model ids overridable via env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

BRAND = "SpotifyCares"
DATASET_SLUG = "thoughtvector/customer-support-on-twitter"

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
GOLDEN_DIR = DATA_DIR / "golden"
MODELS_DIR = DATA_DIR / "models"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = ROOT / "eval" / "results"

_env_path = os.environ.get("TWCS_PATH", "").strip()
TWCS_CANDIDATES = [
    RAW_DIR / "spotify_twcs.csv",
    Path(_env_path) if _env_path else None,
    RAW_DIR / "twcs.csv",
]

PAIRS_PATH = PROCESSED_DIR / "spotify_pairs.parquet"
INDEX_POOL_PATH = PROCESSED_DIR / "retrieval_pool.parquet"
TRAIN_PATH = PROCESSED_DIR / "train_weak.parquet"
GOLDEN_PATH = GOLDEN_DIR / "golden_set.csv"          # v1: LF-derived, circular (kept only as a cautionary baseline)
LABEL_REPORT_PATH = GOLDEN_DIR / "labeling_report.json"
GOLDEN_V2_UNLABELED = GOLDEN_DIR / "golden_v2_unlabeled.csv"
GOLDEN_V2_PATH = GOLDEN_DIR / "golden_v2.csv"        # v2: independently labelled
HUMAN_AUDIT_PATH = GOLDEN_DIR / "human_audit.csv"    # your own labels on ~50 rows
CLF_PATH = MODELS_DIR / "intent_logreg.joblib"
INDEX_PATH = INDEX_DIR / "retrieval.npz"

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "anthropic")  # anthropic | openai | mock
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

TOP_K = 5
CONFIDENCE_THRESHOLD = 0.55
ASCII_RATIO_MIN = 0.82
MIN_CUSTOMER_CHARS = 40
INDEX_SIZE = 1800            # v1 only; rebuild_pool.py indexes every eligible pair
GOLDEN_PER_INTENT = 28
TRAIN_PER_INTENT_CAP = 220

# If an API call 404s, set these in .env to a model id your key can use.
FAST_MODEL = os.getenv("FAST_MODEL", "claude-haiku-5-5")
QUALITY_MODEL = os.getenv("QUALITY_MODEL", "claude-sonnet-5-5")
MAX_REPLY_TOKENS = 180
