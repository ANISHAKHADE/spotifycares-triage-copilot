"""Human-audit helper (draft + diff).

  python scripts/audit_draft.py apply
      reads data/golden/human_audit_template.csv, writes data/golden/human_audit_DRAFT.csv:
        * first 15 rows: my_intent / my_escalate BLANK -> you label them BLIND (this is the real human-vs-LLM check)
        * other 35 rows: pre-filled with an LLM draft -> you REVIEW and overwrite wherever you disagree
        * llm_doubt = Y marks rows the draft-labeller was unsure about (look at these first)
      Edit in VS Code or Excel (save as CSV UTF-8), then Save As  data/golden/human_audit.csv  (keep the extra columns).

  python scripts/audit_draft.py diff
      compares your finished human_audit.csv with the draft, writes reports/audit_overrides.md (a paste-ready honest sentence).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.intents import INTENTS

TEMPLATE = config.GOLDEN_DIR / "human_audit_template.csv"
DRAFT_CSV = config.GOLDEN_DIR / "human_audit_DRAFT.csv"
BLIND_N = 15
B, P, L, D, A, C, O = ("billing_subscription", "playback_bug", "library_playlist", "device_platform",
                       "account_access", "catalog_availability", "other_feedback")
ADS = "ads_complaint"
# gid: (intent, should_escalate, doubt)
DRAFT = {
    84: (B, False, "Y"), 224: (P, False, ""), 144: (B, False, ""), 117: (O, False, ""), 121: (B, False, ""),
    125: (B, False, ""), 78: (D, False, "Y"), 199: (O, False, "Y"), 218: (L, False, ""), 140: (A, True, ""),
    176: (ADS, False, "Y"), 34: (D, False, ""), 228: (B, True, "Y"), 134: (O, False, ""), 100: (B, False, ""),
    15: (O, False, ""), 83: (A, False, ""), 109: (O, False, "Y"), 147: (B, False, ""), 72: (A, False, "Y"),
    124: (B, False, ""), 2: (A, False, ""), 19: (B, False, ""), 219: (ADS, False, ""), 111: (D, False, ""),
    113: (O, False, ""), 217: (O, False, ""), 12: (B, True, ""), 44: (O, False, "Y"), 212: (O, False, ""),
    151: (D, False, "Y"), 82: (O, False, ""), 77: (C, False, ""), 148: (B, False, ""), 40: (P, False, ""),
    221: (D, False, ""), 208: (B, False, ""), 93: (D, False, ""), 89: (A, False, ""), 188: (L, False, ""),
    214: (D, False, "Y"), 158: (D, False, "Y"), 35: (O, False, ""), 48: (B, False, "Y"), 46: (O, False, ""),
    155: (O, False, "Y"), 49: (D, False, "Y"), 216: (A, True, "Y"), 193: (O, False, ""), 7: (O, False, ""),
}


def read_any(p: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, encoding="utf-8", encoding_errors="replace")


def tf(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper().eq("TRUE")


def cmd_apply():
    assert all(v[0] in INTENTS for v in DRAFT.values()), "draft contains a label that is not in INTENTS"
    t = read_any(TEMPLATE)
    if set(t["gid"]) != set(DRAFT):
        sys.exit(f"template gids do not match the draft: only in template {sorted(set(t['gid']) - set(DRAFT))[:8]}, "
                 f"only in draft {sorted(set(DRAFT) - set(t['gid']))[:8]}. Was the audit template regenerated? Tell the assistant.")
    t = t[["gid", "customer_text"]].copy()
    t["llm_draft_intent"] = [DRAFT[g][0] for g in t["gid"]]
    t["llm_draft_escalate"] = [DRAFT[g][1] for g in t["gid"]]
    t["llm_doubt"] = [DRAFT[g][2] for g in t["gid"]]
    t["blind"] = ["Y" if i < BLIND_N else "" for i in range(len(t))]
    t["my_intent"] = [("" if b else d) for b, d in zip(t["blind"], t["llm_draft_intent"])]
    t["my_escalate"] = [("" if b else str(d).upper()) for b, d in zip(t["blind"], t["llm_draft_escalate"])]
    cols = ["gid", "customer_text", "my_intent", "my_escalate", "llm_draft_intent", "llm_draft_escalate", "llm_doubt", "blind"]
    t[cols].to_csv(DRAFT_CSV, index=False, encoding="utf-8-sig")
    print(f"wrote {DRAFT_CSV}\n1) rows with blind=Y (first {BLIND_N}): fill my_intent + my_escalate YOURSELF, do NOT look at llm_draft_* columns yet.\n"
          f"2) other rows: review the pre-filled my_intent/my_escalate, overwrite where you disagree (start with llm_doubt=Y).\n"
          f"3) Save a copy as data/golden/human_audit.csv (CSV UTF-8), then:  python scripts/audit_draft.py diff")


def cmd_diff():
    d, h = read_any(DRAFT_CSV), read_any(config.HUMAN_AUDIT_PATH)
    m = d[["gid", "llm_draft_intent", "llm_draft_escalate", "blind"]].merge(h[["gid", "my_intent", "my_escalate"]], on="gid", how="left")
    m["my_intent"] = m["my_intent"].astype(str).str.strip().str.lower()
    blank = m[~m["my_intent"].isin(INTENTS)]
    if len(blank):
        sys.exit(f"{len(blank)} rows have a blank/mistyped my_intent: gids {blank['gid'].tolist()[:15]}")
    m["ch_i"] = m["my_intent"] != m["llm_draft_intent"]
    m["ch_e"] = tf(m["my_escalate"]) != tf(m["llm_draft_escalate"])
    bl, rv = m[m["blind"].astype(str).eq("Y")], m[~m["blind"].astype(str).eq("Y")]
    lines = [
        "# Audit provenance (paste into README / report)",
        f"- Blind rows (n={len(bl)}): I labelled these before seeing any model/LLM label. Intent agreement with the LLM draft: "
        f"{1 - bl['ch_i'].mean():.0%} ({int((~bl['ch_i']).sum())}/{len(bl)}); escalate flag agreement: {1 - bl['ch_e'].mean():.0%}.",
        f"- Reviewed rows (n={len(rv)}): pre-filled by an LLM, reviewed by me. I changed the intent on {int(rv['ch_i'].sum())} and the escalate flag on "
        f"{int(rv['ch_e'].sum())}. Anchoring can make this look better than a blind pass would, so the blind-row figure is the one to trust.",
        f"- Changed gids (intent): {rv.loc[rv['ch_i'], 'gid'].tolist()}; blind disagreements: {bl.loc[bl['ch_i'], 'gid'].tolist()}",
    ]
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "audit_overrides.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"apply": cmd_apply, "diff": cmd_diff}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
