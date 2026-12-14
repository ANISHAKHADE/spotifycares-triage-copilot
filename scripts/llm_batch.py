"""Batch IO for independent LLM labelling and judging, with zero glue code and zero API key required.

NO KEY (default):  export -> paste each batch .txt into a FRESH chat -> save the reply as <same name>.out.json -> import
HAVE A KEY:        add --api to export-* and it does the paste for you (uses FAST_MODEL from .env / config.py)

Commands
  export-label   golden_v2_unlabeled.csv  -> data/golden/label_batches/label_NN.txt
  import-label   label_NN.out.json        -> data/golden/golden_v2.csv   (+ prints how good the keyword LFs really are)
  audit-sample   writes human_audit_template.csv: 50 rows for YOU to label blind (15 min)
  export-judge   eval/results/judge_items.csv -> eval/results/judge_batches/judge_NN.txt
  import-judge   judge_NN.out.json        -> eval/results/judge_scores.csv
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.intents import INTENT_META, INTENTS

LABEL_DIR = config.GOLDEN_DIR / "label_batches"
JUDGE_DIR = config.EVAL_DIR / "judge_batches"
JUDGE_ITEMS = config.EVAL_DIR / "judge_items.csv"
JUDGE_SCORES = config.EVAL_DIR / "judge_scores.csv"
AUDIT_TEMPLATE = config.GOLDEN_DIR / "human_audit_template.csv"


def one_line(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def parse_objects(text: str) -> list[dict]:
    """Pull every {...} object out of an LLM reply, tolerating ``` fences and chatter."""
    text = re.sub(r"```(?:json)?", "", text)
    dec, i, out = json.JSONDecoder(), 0, []
    while True:
        j = text.find("{", i)
        if j < 0:
            return out
        try:
            obj, end = dec.raw_decode(text, j)
            out.append(obj)
            i = end
        except json.JSONDecodeError:
            i = j + 1


def read_text_any(p: Path) -> str:
    """Windows editors save UTF-8 with BOM, UTF-16 (PowerShell >) or cp1252; accept all."""
    raw = Path(p).read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def out_files(folder: Path) -> list[Path]:
    """label_01.out.json, label_01.out.txt AND label_01.out.json.txt (Windows hides the extra .txt)."""
    return sorted(folder.glob("*.out.*"))


def batch_ids(out_file: Path) -> set[int] | None:
    """ids the matching batch prompt actually contained; a reply with other ids is a renumbered/wrong paste."""
    txt = out_file.parent / (out_file.name.split(".out")[0] + ".txt")
    if not txt.exists():
        return None
    return {int(x) for x in re.findall(r"^(\d+)\.\s", read_text_any(txt), re.M)}


def as_bool(v) -> bool:
    return v.strip().lower() == "true" if isinstance(v, str) else bool(v)


def call_api(prompt: str) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    r = client.messages.create(
        model=config.FAST_MODEL, max_tokens=4096, messages=[{"role": "user", "content": prompt}]
    )
    return "".join(b.text for b in r.content if b.type == "text")


def write_batches(df: pd.DataFrame, builder, folder: Path, tag: str, size: int, api: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    n = 0
    for n, start in enumerate(range(0, len(df), size), 1):
        f = folder / f"{tag}_{n:02d}.txt"
        prompt = builder(df.iloc[start : start + size])
        f.write_text(prompt, encoding="utf-8")
        if api:
            f.with_suffix(".out.json").write_text(call_api(prompt), encoding="utf-8")
            print(f"  {f.name}: sent to API")
    print(f"wrote {n} batch file(s) in {folder}")
    if not api:
        print("NEXT: paste each .txt into a fresh chat (Haiku/Sonnet, no extended thinking), save the reply as "
              "<same name>.out.json (e.g. label_01.out.json) in that folder.")


# ---------------------------------------------------------------- labelling
def label_prompt(rows: pd.DataFrame) -> str:
    taxo = "\n".join(f"- {k}: {v['description']}" for k, v in INTENT_META.items())
    head = (
        "You are labelling customer tweets sent to Spotify's support account. For EACH numbered tweet return one JSON object.\n\n"
        f"intent - exactly one of:\n{taxo}\n\n"
        "Rules: (1) label the customer's MAIN problem. (2) Premium bought/paid but features or ads still wrong -> billing_subscription; "
        "ads or skip limits with no purchase mentioned -> ads_complaint. (3) Hacked/hijacked account, even if playlists vanished -> account_access. "
        "(4) Connect/car/speaker/TV/console problems -> device_platform even if audio cuts out. "
        "(5) Praise, thanks, feature requests, how-to, Wrapped, chatter -> other_feedback.\n"
        "escalate - true ONLY if a human must handle it instead of an automated reply: account takeover or unauthorized access; "
        "unauthorized/duplicate charges, fraud or scams; legal, privacy or data-breach threats; self-harm or safety. Otherwise false.\n"
        "ambiguous - true if the tweet cannot be classified without the earlier thread (e.g. a bare follow-up such as \"I'm on iOS 11\").\n\n"
        "Judge ONLY the tweet text. Output ONLY a JSON array, no commentary, one object per tweet:\n"
        '[{"id": 1, "intent": "playback_bug", "escalate": false, "ambiguous": false}]\n\nTWEETS:\n'
    )
    return head + "\n".join(f"{int(r.gid)}. {one_line(r.customer_text)}" for r in rows.itertuples()) + "\n"


def cmd_export_label(a):
    df = pd.read_csv(a.inp)
    if not a.only_missing and out_files(LABEL_DIR):
        sys.exit(f"{LABEL_DIR} already holds model outputs. Re-exporting could mix old answers with new rows. "
                 "Delete that folder if you really re-sampled, or use --only-missing to fill gaps.")
    if a.only_missing and Path(a.out).exists():
        df = df[~df["gid"].isin(set(pd.read_csv(a.out)["gid"]))]
        print(f"only missing: {len(df)} rows")
    write_batches(df, label_prompt, LABEL_DIR, a.tag, a.size, a.api)


def cmd_import_label(a):
    df = pd.read_csv(a.inp).set_index("gid", drop=False)
    got, bad, foreign = {}, 0, 0
    for f in out_files(LABEL_DIR):
        allowed = batch_ids(f)
        for o in parse_objects(read_text_any(f)):
            try:
                gid, intent = int(o["id"]), str(o["intent"]).strip().lower()
            except (KeyError, ValueError, TypeError):
                bad += 1
                continue
            if allowed is not None and gid not in allowed:
                foreign += 1
                continue
            if gid not in df.index or intent not in INTENTS:
                bad += 1
                continue
            got[gid] = (intent, as_bool(o.get("escalate", False)), as_bool(o.get("ambiguous", False)))
    lab = df.loc[sorted(got)].copy()
    lab["intent"] = [got[g][0] for g in lab["gid"]]
    lab["should_escalate"] = [got[g][1] for g in lab["gid"]]
    lab["ambiguous"] = [got[g][2] for g in lab["gid"]]
    lab["label_origin"] = "llm_independent"
    lab.to_csv(a.out, index=False)
    missing = sorted(set(df.index) - set(got))
    print(f"labelled {len(lab)}/{len(df)} | invalid entries skipped: {bad} | missing: {len(missing)} {missing[:15]}")
    if foreign:
        print(f"WARNING: {foreign} answers had ids that are NOT in their batch (the chat renumbered the tweets). "
              "Those were ignored; re-paste that batch and tell the chat to keep the given numbers.")
    if missing:
        print("  -> run: python scripts/llm_batch.py export-label --only-missing --tag fix1   (then label + import again)")
    print("intent mix:", lab["intent"].value_counts().to_dict())
    print(f"escalate positives: {int(lab['should_escalate'].sum())} | ambiguous: {int(lab['ambiguous'].sum())}")
    if "lf_hint" in lab:
        fired = lab[lab["lf_hint"] != "ABSTAIN"]
        if len(fired):
            print(f"KEYWORD-RULE PRECISION vs independent labels: {(fired['lf_hint'] == fired['intent']).mean():.1%} "
                  f"(n={len(fired)} where a rule fired; {int((lab['lf_hint'] == 'ABSTAIN').sum())} rows had no rule fire)")


def cmd_audit_sample(a):
    g = pd.read_csv(config.GOLDEN_V2_PATH)
    s = g.sample(n=min(a.n, len(g)), random_state=4)[["gid", "customer_text"]].copy()
    s["my_intent"] = ""
    s["my_escalate"] = ""
    s.to_csv(AUDIT_TEMPLATE, index=False)
    print(f"wrote {AUDIT_TEMPLATE}\nFill my_intent (one of {', '.join(INTENTS)}) and my_escalate (TRUE/FALSE) "
          f"WITHOUT looking at any model output, then save as {config.HUMAN_AUDIT_PATH.name} in the same folder.")


# ---------------------------------------------------------------- judging
def judge_prompt(rows: pd.DataFrame) -> str:
    head = (
        "You are a strict QA reviewer of drafted public replies from Spotify's support account. Rate each item twice, 1 to 5:\n"
        "fit - does the REPLY address THIS customer's actual problem? 1 = unrelated or wrong issue, 3 = generic or partly relevant, 5 = directly addresses it.\n"
        "grounded - is every concrete step or claim in the REPLY supported by the PRECEDENT (a real past agent reply to a similar case)? "
        "1 = invents steps or policy, 3 = partly supported, 5 = fully supported.\n"
        'Output ONLY a JSON array, no commentary: [{"id": 1, "fit": 3, "grounded": 4}]\n\nITEMS:\n'
    )
    body = "\n".join(
        f"{int(r.item_id)}. CUSTOMER: {one_line(r.customer_text)}\n   PRECEDENT: {one_line(r.precedent)}\n   REPLY: {one_line(r.draft)}"
        for r in rows.itertuples()
    )
    return head + body + "\n"


def cmd_export_judge(a):
    write_batches(pd.read_csv(JUDGE_ITEMS), judge_prompt, JUDGE_DIR, "judge", a.size, a.api)


def cmd_import_judge(a):
    rows = []
    for f in out_files(JUDGE_DIR):
        allowed = batch_ids(f)
        for o in parse_objects(read_text_any(f)):
            try:
                if allowed is not None and int(o["id"]) not in allowed:
                    continue
                fit, gr = int(o["fit"]), int(o["grounded"])
                rows.append({"item_id": int(o["id"]), "fit": fit, "grounded": gr})
            except (KeyError, ValueError, TypeError):
                continue
    sc = pd.DataFrame(rows).drop_duplicates("item_id", keep="last")
    sc = sc[sc["fit"].between(1, 5) & sc["grounded"].between(1, 5)]
    sc.to_csv(JUDGE_SCORES, index=False)
    n_items = len(pd.read_csv(JUDGE_ITEMS))
    print(f"judge scores: {len(sc)}/{n_items} -> {JUDGE_SCORES}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("export-label")
    p.add_argument("--in", dest="inp", default=str(config.GOLDEN_V2_UNLABELED))
    p.add_argument("--out", default=str(config.GOLDEN_V2_PATH))
    p.add_argument("--size", type=int, default=60)
    p.add_argument("--tag", default="label")
    p.add_argument("--only-missing", action="store_true")
    p.add_argument("--api", action="store_true")
    p.set_defaults(fn=cmd_export_label)
    p = sub.add_parser("import-label")
    p.add_argument("--in", dest="inp", default=str(config.GOLDEN_V2_UNLABELED))
    p.add_argument("--out", default=str(config.GOLDEN_V2_PATH))
    p.set_defaults(fn=cmd_import_label)
    p = sub.add_parser("audit-sample")
    p.add_argument("--n", type=int, default=50)
    p.set_defaults(fn=cmd_audit_sample)
    p = sub.add_parser("export-judge")
    p.add_argument("--size", type=int, default=30)
    p.add_argument("--api", action="store_true")
    p.set_defaults(fn=cmd_export_judge)
    p = sub.add_parser("import-judge")
    p.set_defaults(fn=cmd_import_judge)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
