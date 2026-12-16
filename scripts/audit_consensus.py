"""FAST AUDIT: three independent LLM labelers, the human only where it matters.

Labelers: A = the pipeline agent's labels (golden_v2.csv) | B = the draft in audit_draft.py | C = a FRESH chat you paste a prompt into.
The human labels BLIND (no labels shown) only the rows the three labelers dispute, plus a 10-row spot-check of rows all three agree on.
The spot-check is what estimates errors the labelers SHARE. Provenance is recorded per row; nothing is passed off as a full human audit.

  python scripts/audit_consensus.py export-c   -> data/golden/audit_c_prompt.txt  (paste into a fresh chat; save reply as data/golden/audit_c.out.json)
  python scripts/audit_consensus.py plan       -> data/golden/human_audit_TODO.csv  (~20 rows, labels hidden)
  python scripts/audit_consensus.py finish     -> data/golden/human_audit.csv + reports/audit_provenance.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import scripts.audit_draft as ad
import scripts.llm_batch as lb
from src.intents import INTENTS

GD = config.GOLDEN_DIR
TEMPLATE, C_PROMPT, PLAN, TODO = GD / "human_audit_template.csv", GD / "audit_c_prompt.txt", GD / "human_audit_plan.csv", GD / "human_audit_TODO.csv"
SPOT_N = 10


def template() -> pd.DataFrame:
    if not TEMPLATE.exists():
        sys.exit("human_audit_template.csv not found: run `python scripts/pipeline.py` once first (it creates it).")
    return ad.read_any(TEMPLATE)[["gid", "customer_text"]]


def cmd_export_c():
    t = template()
    C_PROMPT.write_text(lb.label_prompt(t), encoding="utf-8")
    print(f"wrote {C_PROMPT}\nPaste its ENTIRE contents into a FRESH chat (a different account or model is even better; no other context).\n"
          f"Save the reply as {GD / 'audit_c.out.json'} then run: python scripts/audit_consensus.py plan")


def load_c(gids: set[int]) -> pd.DataFrame:
    files = sorted(GD.glob("audit_c.out.*"))
    if not files:
        sys.exit(f"{GD / 'audit_c.out.json'} not found. Do `export-c` first, paste the prompt into a fresh chat, save its reply there.")
    rows = {}
    for o in lb.parse_objects(lb.read_text_any(files[0])):
        try:
            g, i = int(o["id"]), str(o["intent"]).strip().lower()
        except (KeyError, ValueError, TypeError):
            continue
        if g in gids and i in INTENTS:
            rows[g] = (i, lb.as_bool(o.get("escalate", False)))
    miss = sorted(gids - set(rows))
    if miss:
        sys.exit(f"labeler C answered {len(rows)}/{len(gids)}; missing/invalid gids {miss[:15]}. Re-paste and ask it to keep the numbers.")
    return pd.DataFrame([{"gid": g, "C_i": v[0], "C_e": v[1]} for g, v in rows.items()])


def cmd_plan():
    t = template()
    gids = set(t["gid"])
    if gids != set(ad.DRAFT):
        sys.exit("audit template gids differ from the draft (template regenerated?). Tell the assistant.")
    a = ad.read_any(config.GOLDEN_V2_PATH)[["gid", "intent", "should_escalate"]].rename(columns={"intent": "A_i", "should_escalate": "A_e"})
    b = pd.DataFrame([{"gid": g, "B_i": v[0], "B_e": v[1]} for g, v in ad.DRAFT.items()])
    m = t.merge(a, on="gid").merge(b, on="gid").merge(load_c(gids), on="gid")
    m["A_e"] = ad.tf(m["A_e"])
    m["unanimous"] = (m.A_i == m.B_i) & (m.B_i == m.C_i) & (m.A_e == m.B_e) & (m.B_e == m.C_e)
    spot = m[m.unanimous].sample(n=min(SPOT_N, int(m.unanimous.sum())), random_state=4)["gid"]
    m["why"] = np.where(~m.unanimous, "dispute", np.where(m.gid.isin(spot), "spotcheck", "unanimous"))
    m["consensus_i"], m["consensus_e"] = m["A_i"], m["A_e"]
    m.to_csv(PLAN, index=False)
    todo = m[m.why != "unanimous"].sample(frac=1.0, random_state=9)[["gid", "customer_text"]].copy()
    todo["my_intent"], todo["my_escalate"] = "", ""
    todo.to_csv(TODO, index=False, encoding="utf-8-sig")
    print(f"labelers: {int(m.unanimous.sum())}/{len(m)} rows unanimous (intent AND escalate); {int((m.why == 'dispute').sum())} disputed; "
          f"{len(spot)} unanimous rows added as a spot-check.")
    print(f"agreement A-B {(m.A_i == m.B_i).mean():.0%} | A-C {(m.A_i == m.C_i).mean():.0%} | B-C {(m.B_i == m.C_i).mean():.0%}")
    print(f"\nYOUR JOB: open {TODO} ({len(todo)} rows, NO labels shown). Fill my_intent (one of {', '.join(INTENTS)}) and my_escalate "
          "(TRUE only for account takeover / unauthorized or duplicate charges or fraud / legal-privacy-breach / self-harm-safety, else FALSE). "
          "Label from the tweet text alone, save the same file (CSV UTF-8), then: python scripts/audit_consensus.py finish")


def cmd_finish():
    m = ad.read_any(PLAN)
    h = ad.read_any(TODO)
    h["my_intent"] = h["my_intent"].astype(str).str.strip().str.lower()
    bad = h[~h["my_intent"].isin(INTENTS) | ~h["my_escalate"].astype(str).str.strip().str.upper().isin(["TRUE", "FALSE"])]
    if len(bad):
        sys.exit(f"{len(bad)} rows blank/mistyped (exact lowercase labels; TRUE/FALSE): gids {bad['gid'].tolist()[:15]}")
    h = h.rename(columns={"my_intent": "H_i"}).assign(H_e=lambda d: ad.tf(d["my_escalate"]))[["gid", "H_i", "H_e"]]
    m = m.merge(h, on="gid", how="left")
    if m[(m.why != "unanimous") & m.H_i.isna()].shape[0]:
        sys.exit("some TODO rows are missing from the file you saved (did the row count change?).")
    hum = m.H_i.notna()
    m["my_intent"] = np.where(hum, m.H_i, m.consensus_i)
    m["my_escalate"] = np.where(hum, m.H_e, m.consensus_e).astype(bool)
    m["source"] = np.where(m.why == "dispute", "human_dispute", np.where(m.why == "spotcheck", "human_spotcheck", "llm_unanimous"))
    out = m[["gid", "customer_text", "my_intent", "my_escalate", "source"]].copy()
    out["my_escalate"] = out["my_escalate"].map({True: "TRUE", False: "FALSE"})
    out.to_csv(config.HUMAN_AUDIT_PATH, index=False, encoding="utf-8-sig")

    d, s = m[m.why == "dispute"], m[m.why == "spotcheck"]
    side = lambda col: int((d.H_i == d[col]).sum())  # noqa: E731
    none = int((~((d.H_i == d.A_i) | (d.H_i == d.B_i) | (d.H_i == d.C_i))).sum())
    acc = {k: float((m[f"{k}_i"] == m.my_intent).mean()) for k in "ABC"}
    lines = [
        "# Audit provenance (paste into README / report)",
        f"- Reference set: {len(m)} rows. Three independent LLM labelers (A = pipeline agent, B = second pass, C = fresh chat). "
        f"{int((m.why != 'dispute').sum())} rows were unanimous; {len(d)} were disputed and I labelled those BLIND (no labels shown).",
        f"- On the {len(d)} disputed rows my label matched A on {side('A_i')}, B on {side('B_i')}, C on {side('C_i')}, and none of them on {none}.",
        f"- Spot-check: I labelled {len(s)} unanimous rows blind and matched the LLM consensus on {int((s.H_i == s.consensus_i).sum())}/{len(s)} (intent), "
        f"{int((s.H_e == s.consensus_e).sum())}/{len(s)} (escalate). That is the estimate of errors the labelers share (n is small).",
        f"- Agreement with the reference set: pipeline labels (A) {acc['A']:.0%}, B {acc['B']:.0%}, C {acc['C']:.0%}.",
        "- Limit: on unanimous rows not in the spot-check the reference is LLM consensus, not a human judgement.",
    ]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "audit_provenance.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines) + f"\n\nwrote {config.HUMAN_AUDIT_PATH}. Now re-run: python scripts/pipeline.py")


if __name__ == "__main__":
    {"export-c": cmd_export_c, "plan": cmd_plan, "finish": cmd_finish}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
