"""Evaluation v2. Run:  python eval/harness_v2.py     (add --allow-fallback ONLY for plumbing tests)

What changed vs eval/harness.py and why (each line is a flaw in v1):
  * labels are independent (llm_batch.py) -- v1 labels came from the keyword rules, so the keyword baseline scored 100%
  * escalation labels are independent -- v1 used the SAME function at runtime and for labels (and had 1 positive)
  * baselines are trivial / TF-IDF+LR / keyword-LFs -- LFs are labelled as the label-source they are
  * confidence intervals, dev/test split for the threshold, risk-coverage table, accuracy split by 'did a keyword fire'
  * 'faithfulness' (token overlap with the reply that IS the draft) is gone -- it is ~1.0 by construction
  * reply quality = LLM judge (fit, grounded) + measured agreement with YOUR ratings on 30 items
  * hard stop if golden ids overlap training/index ids, or if the MiniLM backend silently fell back to TF-IDF
Outputs: eval/results/headline_v2.md (paste into README/REPORT), headline_v2.json, errors_*.csv, judge_items.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from src.clean import is_dm_redirect
from src.escalate import decide
from src.intents import INTENTS
from src.weak_label import lf_vote

warnings.filterwarnings("ignore")
CANNED = "Sorry to hear that. Please try restarting the app and write back if it continues."
GRID = [round(float(x), 2) for x in np.arange(0.30, 0.91, 0.05)]
SYSTEMS = ["trivial", "keyword_lf", "tfidf_lr", "hybrid"]


# ------------------------------------------------------------------ data
def read_csv_any(p, **kw):
    """Excel 'CSV (Comma delimited)' is cp1252, 'CSV UTF-8' has a BOM; accept both."""
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(p, encoding=enc, **kw)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(p, encoding="utf-8", encoding_errors="replace", **kw)



def load_golden(path: Path) -> pd.DataFrame:
    g = pd.read_csv(path, dtype={"tweet_id": str})
    g["should_escalate"] = g["should_escalate"].astype(bool)
    g["ambiguous"] = g["ambiguous"].astype(bool) if "ambiguous" in g else False
    g["split"] = np.where(np.random.RandomState(5).rand(len(g)) < 0.4, "dev", "test")
    g["lf_fired"] = [lf_vote(t)[0] != "ABSTAIN" for t in g["customer_text"]]
    return g


def leakage_check(g: pd.DataFrame) -> None:
    ids = set(g["tweet_id"].astype(str))
    for name, p in (("train", config.TRAIN_PATH), ("retrieval pool", config.INDEX_POOL_PATH)):
        if Path(p).exists():
            seen = set(pd.read_parquet(p)["tweet_id"].astype(str))
            if ids & seen:
                sys.exit(f"LEAKAGE: {len(ids & seen)} golden ids also in {name}. "
                         "Run scripts/make_golden_v2.py then scripts/rebuild_pool.py (in that order).")


# ------------------------------------------------------------------ systems
def _rule_esc(intents, texts):
    return [decide(i, 1.0, t).escalate for i, t in zip(intents, texts)]   # conf=1.0 -> only the risk rules can fire


def run_trivial(texts, majority):
    n = len(texts)
    return pd.DataFrame({"pred": [majority] * n, "conf": 1.0, "rule_esc": False, "draft": CANNED,
                         "precedent": "", "retr_intents": [[]] * n, "top1_dm": False})


def run_keyword(texts):
    preds, confs = [], []
    for t in texts:
        lab, c, _ = lf_vote(t)
        preds.append("other_feedback" if lab == "ABSTAIN" else lab)
        confs.append(0.35 if lab == "ABSTAIN" else c)
    n = len(texts)
    return pd.DataFrame({"pred": preds, "conf": confs, "rule_esc": _rule_esc(preds, texts), "draft": "",
                         "precedent": "", "retr_intents": [[]] * n, "top1_dm": False})


def fit_tfidf():
    tr = pd.read_parquet(config.TRAIN_PATH)
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(max_iter=1000, C=5, class_weight="balanced"))
    return pipe.fit(tr["customer_text"], tr["intent"])


def run_tfidf(pipe, texts):
    proba = pipe.predict_proba(list(texts))
    preds = pipe.classes_[proba.argmax(1)]
    n = len(texts)
    return pd.DataFrame({"pred": preds, "conf": proba.max(1), "rule_esc": _rule_esc(preds, texts), "draft": "",
                         "precedent": "", "retr_intents": [[]] * n, "top1_dm": False})


def run_hybrid(agent, texts):
    rows = []
    for t in texts:
        r = agent.handle(t)
        rows.append({"pred": r.intent, "conf": r.confidence, "rule_esc": decide(r.intent, 1.0, t).escalate,
                     "draft": r.draft_reply, "precedent": r.retrieved[0]["agent_reply"] if r.retrieved else "",
                     "retr_intents": [x["intent"] for x in r.retrieved], "top1_dm": bool(r.retrieved and r.retrieved[0]["is_dm"])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ metrics
def cls(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {"acc": float((y == p).mean()), "macro_f1": float(f1_score(y, p, average="macro", zero_division=0))}


def boot(y, p, n=500, seed=0):
    y, p, rs = np.asarray(y), np.asarray(p), np.random.RandomState(seed)
    a, f = [], []
    for _ in range(n):
        i = rs.randint(0, len(y), len(y))
        a.append((y[i] == p[i]).mean())
        f.append(f1_score(y[i], p[i], average="macro", zero_division=0))
    return np.percentile(a, [2.5, 97.5]).round(3).tolist(), np.percentile(f, [2.5, 97.5]).round(3).tolist()


def esc_prf(t, p):
    t, p = np.asarray(t, bool), np.asarray(p, bool)
    tp, fp, fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
    return (tp / (tp + fp) if tp + fp else None), (tp / (tp + fn) if tp + fn else None), int(t.sum())


def at_thr(df, thr):
    esc = df["rule_esc"] | (df["conf"] < thr)
    auto = ~esc
    P, R, npos = esc_prf(df["should_escalate"], esc)
    return {"thr": thr, "coverage": float(auto.mean()),
            "auto_acc": float((df["pred"][auto] == df["intent"][auto]).mean()) if auto.any() else None,
            "esc_precision": P, "esc_recall": R, "n_pos": npos,
            "missed_escalations": int((df["should_escalate"] & auto).sum())}


def tune(dev, target=0.90):
    rows = [at_thr(dev, t) for t in GRID]
    ok = [r for r in rows if r["auto_acc"] is not None and r["auto_acc"] >= target and r["coverage"] >= 0.2]
    best = min(ok, key=lambda r: r["thr"]) if ok else max(rows, key=lambda r: ((r["auto_acc"] or 0), r["coverage"]))
    return best["thr"], bool(ok)


def f(x, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.1%}" if pct else f"{x:.2f}"


def agreement(h, j):
    h, j = np.asarray(h, int), np.asarray(j, int)
    kap = cohen_kappa_score(h, j, weights="quadratic") if len(set(h)) > 1 and len(set(j)) > 1 else None
    sp = pd.Series(h).corr(pd.Series(j), method="spearman") if len(set(h)) > 1 and len(set(j)) > 1 else None
    return {"n": len(h), "exact": float((h == j).mean()), "within1": float((abs(h - j) <= 1).mean()),
            "kappa_quadratic": None if kap is None else float(kap), "spearman": None if sp is None else float(sp)}


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=str(config.GOLDEN_V2_PATH))
    ap.add_argument("--allow-fallback", action="store_true", help="test plumbing without MiniLM (numbers are NOT reportable)")
    a = ap.parse_args(argv)
    if not Path(a.golden).exists():
        sys.exit(f"{a.golden} not found. Follow RUNBOOK steps 2-4 (sample -> label -> import) first.")

    from src.agent import SupportAgent
    from src.embeddings import backend_name

    backend = backend_name()
    if not backend.startswith("sentence-transformers") and not a.allow_fallback:
        sys.exit(f"Embedding backend is '{backend}', not MiniLM -> trained models would be mismatched. "
                 "Fix the sentence-transformers install (see RUNBOOK 'Errors') or pass --allow-fallback for a plumbing test.")

    g = load_golden(Path(a.golden))
    leakage_check(g)
    texts = g["customer_text"].tolist()
    train = pd.read_parquet(config.TRAIN_PATH)
    majority = train["intent"].value_counts().idxmax()
    agent = SupportAgent(mock_llm=True)
    pipe = fit_tfidf()

    out = {"trivial": run_trivial(texts, majority), "keyword_lf": run_keyword(texts),
           "tfidf_lr": run_tfidf(pipe, texts), "hybrid": run_hybrid(agent, texts)}
    frames = {}
    for k, o in out.items():
        d = g[["gid", "tweet_id", "slice", "split", "lf_fired", "ambiguous", "customer_text", "intent", "should_escalate"]].copy()
        for c in o.columns:
            d[c] = o[c].values
        frames[k] = d

    res = {"backend": backend, "n_golden": len(g), "n_dev": int((g.split == "dev").sum()), "n_test": int((g.split == "test").sum()),
           "default_thr": config.CONFIDENCE_THRESHOLD, "systems": {}}
    md = []
    md.append(f"## Evaluation v2 ({backend})\n")
    md.append(f"Golden v2: **{len(g)}** rows, labels from an independent labeller (not the keyword rules). "
              f"Split: dev {res['n_dev']} (threshold tuning only) / test {res['n_test']} (all numbers below). "
              f"Slices: {g['slice'].value_counts().to_dict()}. Ambiguous (needs thread context): {int(g['ambiguous'].sum())}.\n")

    # ---- label quality vs the human audit
    if Path(config.HUMAN_AUDIT_PATH).exists():
        h_raw = read_csv_any(config.HUMAN_AUDIT_PATH)
        h_raw["my_intent"] = h_raw["my_intent"].astype(str).str.strip().str.lower()
        h = h_raw[h_raw["my_intent"].isin(INTENTS)].merge(g[["gid", "intent", "should_escalate"]], on="gid")
        if len(h) < len(h_raw):
            print(f"WARNING: {len(h_raw) - len(h)} audit rows skipped (blank or my_intent not one of the 8 exact labels).")
            md.append(f"_Note: {len(h_raw) - len(h)} of {len(h_raw)} audit rows were blank or mistyped and skipped._\n")
        if len(h):
            kap = cohen_kappa_score(h["my_intent"], h["intent"])
            res["label_audit"] = {"n": len(h), "intent_agreement": float((h["my_intent"] == h["intent"]).mean()), "kappa": float(kap)}
            dp = Path(config.HUMAN_AUDIT_PATH).with_name("human_audit_DRAFT.csv")
            if "source" in h_raw.columns:
                src = h_raw["source"].astype(str).value_counts().to_dict()
                res["label_audit"]["sources"] = src
                nh, nu = sum(v for k, v in src.items() if k.startswith("human")), src.get("llm_unanimous", 0)
                how = (f"three independent LLM labelers, with {nh} rows labelled blind by me (the disputed ones plus a spot-check) "
                       f"and {nu} unanimous LLM-consensus rows; see reports/audit_provenance.md")
            elif dp.exists():
                nb = int(read_csv_any(dp)["blind"].astype(str).eq("Y").sum())
                how = (f"audited myself ({nb} labelled blind, the rest reviewed against an LLM draft: anchoring can inflate agreement, "
                       "see reports/audit_overrides.md)")
            else:
                how = "labelled blind myself"
            md.append(f"**Label quality:** reference set of {len(h)} rows ({how}). The pipeline's independent labels agree with it "
                      f"{f(res['label_audit']['intent_agreement'])} (Cohen kappa {kap:.2f}). Treat that as the noise ceiling for every number below.\n")
            for k in ("hybrid", "tfidf_lr", "keyword_lf"):
                hh = h.merge(frames[k][["gid", "pred"]], on="gid")
                res["label_audit"][f"{k}_acc_vs_human"] = float((hh["my_intent"] == hh["pred"]).mean())
            md.append("Accuracy against MY labels on those rows: " + ", ".join(
                f"{k} {f(res['label_audit'][k + '_acc_vs_human'])}" for k in ("hybrid", "tfidf_lr", "keyword_lf")) + ".\n")
    else:
        md.append("_Label quality not measured yet: run `llm_batch.py audit-sample`, label 50 rows blind, save as human_audit.csv, re-run._\n")

    # ---- thresholds (tuned on dev, reported on test)
    tuned = {}
    for k in ("hybrid", "tfidf_lr"):
        dev = frames[k][frames[k]["split"] == "dev"]
        tuned[k] = tune(dev)
    res["tuned_thr"] = {k: v[0] for k, v in tuned.items()}
    thr_h = tuned["hybrid"][0]

    # ---- main table (test split)
    md.append("### Intent classification (test split, 95% bootstrap CI)\n")
    md.append("| system | accuracy | macro-F1 | acc: a keyword rule fires | acc: no rule fires | acc: slice A (production-like) |\n|---|---|---|---|---|---|")
    for k in SYSTEMS:
        d = frames[k][frames[k]["split"] == "test"]
        m, (ca, cf) = cls(d["intent"], d["pred"]), boot(d["intent"], d["pred"])
        fired, quiet, sa = d[d["lf_fired"]], d[~d["lf_fired"]], d[d["slice"] == "A_random"]
        r = {**m, "acc_ci": ca, "f1_ci": cf, "acc_lf_fired": cls(fired["intent"], fired["pred"])["acc"] if len(fired) else None,
             "acc_lf_quiet": cls(quiet["intent"], quiet["pred"])["acc"] if len(quiet) else None,
             "acc_sliceA": cls(sa["intent"], sa["pred"])["acc"] if len(sa) else None, "n_test": len(d), "n_sliceA": len(sa)}
        res["systems"][k] = r
        md.append(f"| {k} | {f(m['acc'])} [{ca[0]:.2f}-{ca[1]:.2f}] | {m['macro_f1']:.2f} [{cf[0]:.2f}-{cf[1]:.2f}] | "
                  f"{f(r['acc_lf_fired'])} (n={len(fired)}) | {f(r['acc_lf_quiet'])} (n={len(quiet)}) | {f(r['acc_sliceA'])} (n={len(sa)}) |")
    md.append("\n`keyword_lf` is the function that produced the training labels, so it is a ceiling-style baseline, not an independent competitor.\n")

    # ---- legacy v1 golden: the cautionary number
    if Path(config.GOLDEN_PATH).exists():
        v1 = pd.read_csv(config.GOLDEN_PATH, dtype={"tweet_id": str})
        t1 = v1["customer_text"].tolist()
        leg = {"keyword_lf": run_keyword(t1)["pred"], "tfidf_lr": run_tfidf(pipe, t1)["pred"], "hybrid": run_hybrid(agent, t1)["pred"]}
        res["legacy_v1"] = {k: cls(v1["intent"], v) for k, v in leg.items()}
        md.append("### The misleading number: legacy golden v1 (labels derived from the keyword rules)\n")
        md.append("| system | v1 accuracy | v1 macro-F1 | v2 test accuracy |\n|---|---|---|---|")
        for k in ("keyword_lf", "tfidf_lr", "hybrid"):
            md.append(f"| {k} | {f(res['legacy_v1'][k]['acc'])} | {res['legacy_v1'][k]['macro_f1']:.2f} | {f(res['systems'][k]['acc'])} |")
        md.append("\nSame systems, same brand. The gap between the columns is label circularity, not model quality.\n")

    # ---- escalation (independent labels)
    md.append(f"### Escalation (test split, default threshold {config.CONFIDENCE_THRESHOLD}; rule flags OR confidence below threshold)\n")
    md.append("| system | precision | recall | positives (n) | auto-handled | accuracy of auto-handled | escalations missed |\n|---|---|---|---|---|---|---|")
    for k in SYSTEMS:
        d = frames[k][frames[k]["split"] == "test"]
        r = at_thr(d if k != "trivial" else d.assign(rule_esc=False, conf=1.0), config.CONFIDENCE_THRESHOLD)
        res["systems"][k]["escalation_default"] = r
        md.append(f"| {k} | {f(r['esc_precision'])} | {f(r['esc_recall'])} | {r['n_pos']} | {f(r['coverage'])} | {f(r['auto_acc'])} | {r['missed_escalations']} |")
    sa = frames["hybrid"][(frames["hybrid"]["split"] == "test") & (frames["hybrid"]["slice"] == "A_random")]
    p_sa, r_sa, n_sa = esc_prf(sa["should_escalate"], sa["rule_esc"])
    md.append(f"\nRule-only recall on the production-like slice A: {f(r_sa)} on just **{n_sa}** positives. Slices B/C were sampled with risk words, so recall there is inflated.\n")

    # ---- risk-coverage
    md.append(f"### Risk-coverage for `hybrid` (threshold tuned on dev -> **{thr_h}**{'' if tuned['hybrid'][1] else ' (no threshold reached 90% auto-accuracy on dev; picked best available)'})\n")
    md.append("| threshold | auto-handled | accuracy of auto-handled | esc. recall | missed |\n|---|---|---|---|---|")
    d = frames["hybrid"][frames["hybrid"]["split"] == "test"]
    res["risk_coverage_hybrid"] = []
    for t in GRID[::2]:
        r = at_thr(d, t)
        res["risk_coverage_hybrid"].append(r)
        md.append(f"| {t}{' (default)' if t == 0.55 else ''}{' (tuned)' if t == thr_h else ''} | {f(r['coverage'])} | {f(r['auto_acc'])} | {f(r['esc_recall'])} | {r['missed_escalations']} |")
    r_tuned = at_thr(d, thr_h)
    res["hybrid_at_tuned_thr"] = r_tuned
    md.append(f"\nAt the tuned threshold {thr_h}: auto-handles {f(r_tuned['coverage'])} of test messages at {f(r_tuned['auto_acc'])} intent accuracy.\n")

    # ---- retrieval / draft diagnostics
    hy = frames["hybrid"][frames["hybrid"]["split"] == "test"]
    p5 = np.mean([np.mean([x == y for x in ri]) if len(ri) else 0 for ri, y in zip(hy["retr_intents"], hy["intent"])])
    dm_draft = hy["draft"].map(is_dm_redirect)
    res["retrieval"] = {"precision_at_5_weak_intent": float(p5), "top1_is_dm": float(hy["top1_dm"].mean()), "draft_is_dm_redirect": float(dm_draft.mean())}
    md.append("### Retrieval / draft diagnostics (hybrid, test)\n")
    md.append(f"- precision@5 vs gold intent: {f(p5)} (proxy: pool intents are keyword hints, 'unlabeled' never matches)")
    md.append(f"- drafts that are just a 'DM us' redirect: {f(dm_draft.mean())} overall; by gold intent: "
              + ", ".join(f"{i} {f(dm_draft[hy['intent'] == i].mean())}" for i in ("account_access", "billing_subscription", "playback_bug", "device_platform") if (hy["intent"] == i).any()) + "\n")

    # ---- judge items + results
    rs = np.random.RandomState(3)
    pick = rs.choice(len(hy), size=min(30, len(hy)), replace=False)
    items = []
    for sysname, col in (("hybrid", "draft"), ("trivial", None)):
        for i in pick:
            row = hy.iloc[i]
            items.append({"system": sysname, "gid": row["gid"], "customer_text": row["customer_text"],
                          "draft": row["draft"] if col else CANNED, "precedent": row["precedent"]})
    items = pd.DataFrame(items).sample(frac=1.0, random_state=3).reset_index(drop=True)
    items.insert(0, "item_id", np.arange(1, len(items) + 1))
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    jp, hp, sp = config.EVAL_DIR / "judge_items.csv", config.EVAL_DIR / "human_scores_template.csv", config.EVAL_DIR / "judge_scores.csv"
    if not jp.exists():
        items.to_csv(jp, index=False)   # frozen once created so batches/scores keep matching
        tmpl = items.head(30)[["item_id", "customer_text", "draft", "precedent"]].copy()
        tmpl["fit"], tmpl["grounded"] = "", ""
        tmpl.to_csv(hp, index=False)
    items = pd.read_csv(jp)
    md.append("### Reply quality (LLM judge, 1-5)\n")
    if sp.exists():
        js = items.merge(pd.read_csv(sp), on="item_id")
        tab = js.groupby("system")[["fit", "grounded"]].mean().round(2)
        res["judge_means"] = tab.to_dict("index")
        md.append("| system | fit | grounded | n |\n|---|---|---|---|")
        for s_, r_ in tab.iterrows():
            md.append(f"| {s_} | {r_['fit']:.2f} | {r_['grounded']:.2f} | {int((js['system'] == s_).sum())} |")
        hs = config.EVAL_DIR / "human_scores.csv"
        if hs.exists():
            hm = read_csv_any(hs).dropna(subset=["fit", "grounded"]).merge(pd.read_csv(sp), on="item_id", suffixes=("_h", "_j"))
            if len(hm):
                res["judge_vs_human"] = {"fit": agreement(hm["fit_h"], hm["fit_j"]), "grounded": agreement(hm["grounded_h"], hm["grounded_j"])}
                md.append("\n**Judge vs human (my own ratings):**\n")
                for m_ in ("fit", "grounded"):
                    z = res["judge_vs_human"][m_]
                    md.append(f"- {m_}: n={z['n']}, exact {f(z['exact'])}, within-1 {f(z['within1'])}, weighted kappa {f(z['kappa_quadratic'], False)}, Spearman {f(z['spearman'], False)}")
        else:
            md.append("\n_Judge-vs-human agreement not measured yet: fill `human_scores_template.csv` (30 rows), save as `human_scores.csv`, re-run._")
    else:
        md.append(f"_No judge scores yet: `python scripts/llm_batch.py export-judge` -> paste batches -> `import-judge`. Items are in {jp.name}._")
    md.append("")

    # ---- per-class + errors
    md.append("### Per-class report: hybrid (test)\n```\n" + classification_report(hy["intent"], hy["pred"], zero_division=0) + "```\n")
    wrong = hy[hy["intent"] != hy["pred"]][["gid", "slice", "intent", "pred", "conf", "ambiguous", "customer_text"]].sort_values("conf", ascending=False)
    wrong.to_csv(config.EVAL_DIR / "errors_hybrid.csv", index=False)
    esc_err = hy[hy["should_escalate"] != (hy["rule_esc"] | (hy["conf"] < thr_h))][["gid", "slice", "should_escalate", "conf", "customer_text"]]
    esc_err.to_csv(config.EVAL_DIR / "errors_escalation.csv", index=False)
    top_conf = wrong.groupby(["intent", "pred"]).size().sort_values(ascending=False).head(6)
    md.append("Top confusions (true -> predicted: count): " + "; ".join(f"{i}->{p}: {n}" for (i, p), n in top_conf.items()) + f". Full list: errors_hybrid.csv ({len(wrong)} rows), errors_escalation.csv ({len(esc_err)} rows).\n")

    # ---- facts for the mandatory 'what is misleading' section
    pairs = pd.read_parquet(config.PAIRS_PATH)
    quiet_share = float(np.mean([lf_vote(t)[0] == "ABSTAIN" for t in pairs["customer_text"]]))
    amb = hy["ambiguous"].mean()
    md.append("### Facts for 'What is misleading about my headline number?'\n")
    md.append(f"- {f(quiet_share)} of all {len(pairs)} brand-reply pairs trigger no keyword rule, so models trained on keyword-labelled rows are untested there unless you read the 'no rule fires' column.")
    md.append(f"- Test n={len(hy)}: a 95% CI on accuracy is about +/-{(res['systems']['hybrid']['acc_ci'][1] - res['systems']['hybrid']['acc_ci'][0]) / 2:.0%}; per-class F1 on ~{len(hy) // 8} rows per class is noisier still.")
    md.append(f"- Slices B and C are not production-like (sampled for coverage); slice A is, but is small (n={res['systems']['hybrid']['n_sliceA']}).")
    md.append(f"- {f(amb)} of test rows are flagged ambiguous (a follow-up tweet whose issue lives in the parent thread); no single-tweet classifier can get those right reliably.")
    md.append("- Labels come from LLM labelers checked against a 50-row reference set (see 'Label quality' and reports/audit_provenance.md for how much of it is human); that agreement is the noise ceiling.")
    dm_by = pairs.assign(lf=[lf_vote(t)[0] for t in pairs["customer_text"]]).groupby("lf")["is_dm"].mean()
    md.append("- Historical brand replies that are DM requests (all pairs, by keyword-hinted intent): "
              + ", ".join(f"{i} {f(dm_by.get(i))}" for i in ("account_access", "billing_subscription", "playback_bug", "device_platform", "other_feedback"))
              + ". For the high-DM intents the 'precedent' is often just 'DM us your email'; the draft prefers a non-DM neighbour when one exists, "
                "which can mean borrowing a reply to a different sub-problem. Judge 'fit' scores are the check.")

    (config.EVAL_DIR / "headline_v2.md").write_text("\n".join(md), encoding="utf-8")
    (config.EVAL_DIR / "headline_v2.json").write_text(json.dumps(res, indent=2, default=float), encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {config.EVAL_DIR / 'headline_v2.md'}")


if __name__ == "__main__":
    main()
