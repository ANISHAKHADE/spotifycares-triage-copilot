"""Autopilot. Run:  python scripts/pipeline.py [--with-judge]

Runs every automatable stage, stops at the first thing it cannot do itself, and writes reports/STATUS.md saying
exactly what happened, which quality gates pass/warn/fail, and what the next action is and who must do it.
Idempotent: re-run as often as you like; finished stages are skipped, so an interrupted run costs nothing.

Overall states:  FAILED | BLOCKED_ON_AGENT | BLOCKED_ON_HUMAN | NEEDS_ATTENTION | READY_FOR_REVIEW
The pipeline MEASURES and REPORTS. It never tunes anything to make numbers look better.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import pandas as pd

    import config
except ImportError as _e:
    sys.exit(f"Missing Python package '{_e.name}'. Activate the venv and run: pip install -r requirements.txt "
             "(pinned versions matter: the saved classifier was trained with them). "
             "If requirements.txt does not exist in this folder, you are not in the full project: unzip the patch INTO your original project folder.")

REPORTS, LOGS = ROOT / "reports", ROOT / "reports" / "logs"
STATUS = REPORTS / "STATUS.md"
HEADLINE_JSON, HEADLINE_MD = config.EVAL_DIR / "headline_v2.json", config.EVAL_DIR / "headline_v2.md"
HUMAN_SCORES = config.EVAL_DIR / "human_scores.csv"
# Heuristic thresholds for the gates. They are judgement calls, not ground truth; edit here if you disagree.
T = dict(label_cover=0.95, audit_n=40, audit_agree=0.80, quiet_acc=0.60, auto_acc=0.85, auto_cov=0.30,
         esc_recall=0.70, esc_npos=10, judge_kappa=0.40, tfidf_margin=0.03)


class Status:
    def __init__(self):
        self.stages, self.gates, self.errors = [], [], []
        self.agent_todo, self.human_todo = [], []
        self.failed = False

    def stage(self, name, state, note=""):
        self.stages.append((name, state, note))

    def fail(self, name, err, fix=""):
        self.failed = True
        self.stage(name, "FAIL", err.strip().splitlines()[-1][:160] if err.strip() else "see log")
        self.errors.append((name, err[-1800:], fix))


def run(stage, fn, *args):
    """Run fn in-process, capture output to reports/logs/<stage>.log, never raise."""
    LOGS.mkdir(parents=True, exist_ok=True)
    buf, err, ok = io.StringIO(), "", True
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            fn(*args)
    except SystemExit as e:
        if e.code not in (None, 0):
            ok, err = False, str(e.code)
    except Exception:
        ok, err = False, traceback.format_exc()
    (LOGS / f"{stage}.log").write_text(buf.getvalue() + ("\n" + err if err else ""), encoding="utf-8")
    return ok, err, buf.getvalue()


# ------------------------------------------------------------------ stages
def stage_root(st: Status) -> bool:
    missing = [n for n in ("src", "data", "app.py", "requirements.txt") if not (ROOT / n).exists()]
    if missing:
        st.fail("0 project root", f"this folder is not the full project; missing: {', '.join(missing)} (folder: {ROOT})",
                "The patch is an OVERLAY, not a standalone project. Unzip stc3_v2_patch.zip INTO your ORIGINAL project folder "
                "(the one that contains src/, data/, app.py, requirements.txt; re-extract STCC-3.zip if you lost it), open THAT folder in VS Code, "
                "create the venv there, and run: pip install -r requirements.txt. Do not install packages by hand.")
        return False
    st.stage("0 project root", "OK", "src/, data/, app.py, requirements.txt found")
    return True


def stage_hygiene(st: Status):
    notes = []
    for p in ROOT.glob("*.pdf"):
        dest = ROOT.parent / "_moved_out_of_repo"
        dest.mkdir(exist_ok=True)
        shutil.move(str(p), str(dest / p.name))
        notes.append(f"moved {p.name} out of repo")
    gi = ROOT / ".gitignore"
    txt = gi.read_text(encoding="utf-8") if gi.exists() else ""
    need = [x for x in ("*.pdf", "reports/logs/", ".venv/", "__pycache__/", "*.py[cod]") if x not in txt.splitlines()]
    if need:
        gi.write_text(txt.rstrip() + "\n" + "\n".join(need) + "\n", encoding="utf-8")
        notes.append("added to .gitignore: " + ", ".join(need))
    rd = ROOT / "README.md"
    if rd.exists():
        r = rd.read_text(encoding="utf-8")
        if "Hiver-style take-home" in r:
            rd.write_text(r.replace("Hiver-style take-home", "ATRISI Amplify Builder Challenge"), encoding="utf-8")
            notes.append("README title line updated")
    dl, add = ROOT / "DECISION_LOG.md", ROOT / "DECISION_LOG_ADD.md"
    if dl.exists() and add.exists() and "D-15" not in dl.read_text(encoding="utf-8"):
        dl.write_text(dl.read_text(encoding="utf-8").rstrip() + "\n" + add.read_text(encoding="utf-8"), encoding="utf-8")
        notes.append("decision log D-15..D-22 appended")
    if shutil.which("git") and not (ROOT / ".git").exists():
        r = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            subprocess.run(["git", "init", "-q"], cwd=ROOT)
            notes.append("git init")
    st.stage("0 hygiene", "OK", "; ".join(notes) or "nothing to change")


def stage_env(st: Status, a) -> bool:
    problems = []
    if sys.version_info[:2] not in ((3, 10), (3, 11), (3, 12)):
        st.stage("1a python", "WARN", f"{sys.version.split()[0]}: 3.11 recommended (pinned numpy/pandas may fail on 3.13)")
    for mod in (("sklearn", "pandas", "pyarrow", "joblib") if a.plumbing_test else ("sentence_transformers", "sklearn", "pandas", "pyarrow", "joblib")):
        try:
            __import__(mod)
        except ImportError:
            problems.append(f"missing package {mod}")
    for p in (config.PAIRS_PATH, config.TRAIN_PATH, config.CLF_PATH, config.INDEX_PATH):
        if not Path(p).exists():
            problems.append(f"missing artifact {Path(p).relative_to(ROOT)}")
    if problems:
        st.fail("1 env", "; ".join(problems),
                "pip install -r requirements.txt (venv, Python 3.11). Missing artifacts: python scripts/prepare_data.py (needs data/raw/spotify_twcs.csv).")
        return False
    from src.embeddings import backend_name
    ok, err, out = run("env_backend", lambda: print(backend_name()))
    bk = out.strip()
    if not ok:
        st.fail("1 env", err, "embedding model failed to load: check internet / proxy; pip install -U sentence-transformers huggingface_hub")
        return False
    if not bk.startswith("sentence-transformers") and not a.plumbing_test:
        st.fail("1 env", f"embedding backend is '{bk}', expected MiniLM",
                "MiniLM download failed (offline/proxy?). Retry on a network that can reach huggingface.co. Do not continue: saved models expect MiniLM vectors.")
        return False
    st.stage("1 env", "OK" if bk.startswith("sentence-transformers") else "WARN", f"backend={bk}")
    return True


def stage_sample(st: Status) -> bool:
    if Path(config.GOLDEN_V2_UNLABELED).exists():
        st.stage("2 sample golden v2", "SKIP", "already sampled")
        return True
    import scripts.make_golden_v2 as mg
    ok, err, out = run("sample", mg.main, [])
    if not ok:
        st.fail("2 sample golden v2", err, "see reports/logs/sample.log")
        return False
    st.stage("2 sample golden v2", "OK", out.strip().splitlines()[-1])
    return True


def pool_ok() -> bool:
    if not (Path(config.INDEX_POOL_PATH).exists() and Path(config.INDEX_PATH).exists()):
        return False
    pool = pd.read_parquet(config.INDEX_POOL_PATH, columns=["tweet_id"])
    g = pd.read_csv(config.GOLDEN_V2_UNLABELED, dtype={"tweet_id": str})
    n_pairs = len(pd.read_parquet(config.PAIRS_PATH, columns=["tweet_id"]))
    return not (set(pool["tweet_id"].astype(str)) & set(g["tweet_id"])) and len(pool) > 0.5 * n_pairs


def stage_pool(st: Status) -> bool:
    if pool_ok():
        st.stage("3 retrieval index", "SKIP", "full pool already built, no golden overlap")
        return True
    import scripts.rebuild_pool as rp
    ok, err, out = run("rebuild_pool", rp.main)
    if not ok:
        st.fail("3 retrieval index", err, "see reports/logs/rebuild_pool.log (MemoryError -> close other apps)")
        return False
    st.stage("3 retrieval index", "OK", out.strip().splitlines()[0])
    return True


def label_batches(lb):
    return sorted(p for p in lb.LABEL_DIR.glob("*.txt") if ".out" not in p.name) if lb.LABEL_DIR.exists() else []


def stage_labels(st: Status) -> bool:
    import scripts.llm_batch as lb
    n_total = len(pd.read_csv(config.GOLDEN_V2_UNLABELED))
    if not label_batches(lb):
        ok, err, _ = run("export_label", lb.main, ["export-label"])
        if not ok:
            st.fail("4 labels", err, "see reports/logs/export_label.log")
            return False
    pending = [p for p in label_batches(lb) if not list(lb.LABEL_DIR.glob(p.stem + ".out.*"))]
    if pending:
        st.stage("4 labels", "BLOCKED", f"{len(pending)} batch(es) need labelling")
        st.agent_todo.append(("label", pending))
        return False
    ok, err, out = run("import_label", lb.main, ["import-label"])
    if not ok:
        st.fail("4 labels", err, "see reports/logs/import_label.log")
        return False
    lab = len(pd.read_csv(config.GOLDEN_V2_PATH)) if Path(config.GOLDEN_V2_PATH).exists() else 0
    if lab < n_total:
        rounds = len({p.stem.rsplit("_", 1)[0] for p in label_batches(lb) if p.stem.startswith("fix")})
        if rounds < 3:
            run(f"export_fix{rounds + 1}", lb.main, ["export-label", "--only-missing", "--tag", f"fix{rounds + 1}"])
            pend = [p for p in label_batches(lb) if not list(lb.LABEL_DIR.glob(p.stem + ".out.*"))]
            st.stage("4 labels", "BLOCKED", f"{lab}/{n_total} labelled; {len(pend)} retry batch(es) exported")
            st.agent_todo.append(("label", pend))
            return False
        if lab / n_total < T["label_cover"]:
            st.fail("4 labels", f"only {lab}/{n_total} rows labelled after 3 retries",
                    "the labeller keeps skipping rows: check reports/logs/import_label.log for renumbering warnings")
            return False
        st.stage("4 labels", "WARN", f"accepted {lab}/{n_total} after retries")
    else:
        st.stage("4 labels", "OK", f"{lab}/{n_total} labelled")
    for line in out.splitlines():
        if line.startswith("KEYWORD-RULE PRECISION"):
            st.stage("4b keyword-rule precision", "INFO", line.split("vs independent labels:")[-1].strip())
    return True


def stage_audit_template(st: Status):
    import scripts.llm_batch as lb
    if Path(config.HUMAN_AUDIT_PATH).exists():
        st.stage("5 human audit", "OK", "human_audit.csv present")
        return
    if not Path(lb.AUDIT_TEMPLATE).exists():
        run("audit_sample", lb.main, ["audit-sample"])
    st.stage("5 human audit", "PENDING", "template written, waiting for the human")
    st.human_todo.append(
        "AUDIT (fast path, ~5 min of your time): run `python scripts/audit_consensus.py export-c`, paste the prompt into a FRESH chat, save its reply as "
        "data/golden/audit_c.out.json, run `python scripts/audit_consensus.py plan`, label the ~20 listed rows blind, run `... finish`, then re-run pipeline. "
        "(Slow path: label all 50 rows in data/golden/human_audit_template.csv yourself and save as human_audit.csv.)")


def newest(*paths):
    return max((Path(p).stat().st_mtime for p in paths if Path(p).exists()), default=0)


def stage_harness(st: Status, a):
    deps = newest(config.GOLDEN_V2_PATH, config.HUMAN_AUDIT_PATH, config.EVAL_DIR / "judge_scores.csv", HUMAN_SCORES,
                  config.INDEX_PATH, config.CLF_PATH)
    if HEADLINE_JSON.exists() and HEADLINE_JSON.stat().st_mtime >= deps:
        st.stage("6 evaluation", "SKIP", "headline_v2 is up to date")
        return True
    import eval.harness_v2 as hv
    ok, err, out = run("harness", hv.main, ["--allow-fallback"] if a.plumbing_test else [])
    if not ok:
        st.fail("6 evaluation", err, "LEAKAGE -> rerun sampling+pool in order; backend error -> see env stage; else reports/logs/harness.log")
        return False
    st.stage("6 evaluation", "OK", "eval/results/headline_v2.md written")
    return True


def stage_judge(st: Status, a):
    import scripts.llm_batch as lb
    items = config.EVAL_DIR / "judge_items.csv"
    if not items.exists():
        st.stage("7 judge", "SKIP", "no judge_items.csv (run evaluation first)")
        return
    if newest(config.INDEX_PATH, config.CLF_PATH) > items.stat().st_mtime:
        st.stage("7 judge", "WARN", "judge items are older than the model/index: delete eval/results/judge_* and human_scores* to regenerate")
    batches = sorted(p for p in lb.JUDGE_DIR.glob("*.txt") if ".out" not in p.name) if lb.JUDGE_DIR.exists() else []
    if not batches:
        run("export_judge", lb.main, ["export-judge"])
        batches = sorted(p for p in lb.JUDGE_DIR.glob("*.txt") if ".out" not in p.name)
    pending = [p for p in batches if not list(lb.JUDGE_DIR.glob(p.stem + ".out.*"))]
    if pending:
        st.stage("7 judge", "BLOCKED", f"{len(pending)} judge batch(es) need scoring")
        st.agent_todo.append(("judge", pending))
        return
    if newest(*lb.JUDGE_DIR.glob("*.out.*")) > newest(lb.JUDGE_SCORES):
        run("import_judge", lb.main, ["import-judge"])
    st.stage("7 judge", "OK", "judge scores imported")
    if not HUMAN_SCORES.exists():
        st.human_todo.append("RATE 30 REPLIES (15 min): open eval/results/human_scores_template.csv, fill fit and grounded (1-5) yourself, "
                             "save as eval/results/human_scores.csv, re-run pipeline --with-judge (this measures judge-vs-human agreement).")


# ------------------------------------------------------------------ gates
def evaluate_gates(st: Status):
    if not HEADLINE_JSON.exists():
        return {}
    r = json.loads(HEADLINE_JSON.read_text(encoding="utf-8"))
    S = r["systems"]
    g = st.gates

    def add(name, status, detail):
        g.append((name, status, detail))

    h, tr, tf = S["hybrid"], S["trivial"], S["tfidf_lr"]
    add("hybrid beats trivial", "PASS" if h["f1_ci"][0] > tr["macro_f1"] else "FAIL",
        f"hybrid macro-F1 {h['macro_f1']:.2f} (CI {h['f1_ci'][0]:.2f}-{h['f1_ci'][1]:.2f}) vs trivial {tr['macro_f1']:.2f}")
    d = h["acc"] - tf["acc"]
    add("hybrid vs TF-IDF baseline", "PASS" if d >= -T["tfidf_margin"] else "WARN",
        f"hybrid {h['acc']:.1%} vs tfidf {tf['acc']:.1%}" + (" -> no clear gain from embeddings; report this honestly" if d < 0.02 else ""))
    q = h["acc_lf_quiet"]
    add("accuracy where no keyword fires", "NA" if q is None else ("PASS" if q >= T["quiet_acc"] else "WARN"),
        "n/a" if q is None else f"{q:.1%} (weak labels are the bottleneck if low; fix = label more random training rows)")
    t = r.get("hybrid_at_tuned_thr", {})
    if t:
        ok = (t["auto_acc"] or 0) >= T["auto_acc"] and t["coverage"] >= T["auto_cov"]
        add("auto-handle quality at tuned threshold", "PASS" if ok else "WARN",
            f"thr {t['thr']}: auto-handles {t['coverage']:.1%} at {t['auto_acc'] or 0:.1%} accuracy (targets >= {T['auto_cov']:.0%} / {T['auto_acc']:.0%})")
        npos, rec = t["n_pos"], t["esc_recall"]
        status = "WARN" if (npos < T["esc_npos"] or rec is None or rec < T["esc_recall"]) else "PASS"
        add("escalation recall", status, f"recall {rec if rec is None else f'{rec:.1%}'} on only {npos} positives; missed {t['missed_escalations']}")
    la = r.get("label_audit")
    if la:
        add("label quality (audit vs reference set)", "PASS" if la["n"] >= T["audit_n"] and la["intent_agreement"] >= T["audit_agree"] else "WARN",
            f"{la['intent_agreement']:.1%} agreement, kappa {la['kappa']:.2f}, n={la['n']}" + (f"; reference sources {la['sources']}" if la.get("sources") else ""))
    else:
        add("label quality (audit vs reference set)", "PENDING", "no audit yet: every number is unverified until it exists")
    jv = r.get("judge_vs_human")
    if jv:
        k = jv["fit"]["kappa_quadratic"]
        add("judge agrees with human", "NA" if k is None else ("PASS" if k >= T["judge_kappa"] else "WARN"),
            f"fit kappa {k if k is None else round(k, 2)} (n={jv['fit']['n']}); grounded kappa {jv['grounded']['kappa_quadratic']}")
    elif "judge_means" in r:
        add("judge agrees with human", "PENDING", "judge scored, human ratings missing")
    leg = r.get("legacy_v1")
    if leg:
        add("legacy v1 vs v2 (misleading-number evidence)", "INFO",
            f"keyword rules scored {leg['keyword_lf']['acc']:.0%} on v1 golden vs {S['keyword_lf']['acc']:.0%} on v2")
    return r


# ------------------------------------------------------------------ report
def section(md: str, title: str) -> str:
    if title not in md:
        return ""
    part = md.split(title, 1)[1]
    return title + part.split("\n### ", 1)[0].rstrip()


def finish(st: Status, a):
    r = evaluate_gates(st)
    bad = [x for x in st.gates if x[1] in ("FAIL", "WARN")]
    pend = [x for x in st.gates if x[1] == "PENDING"]
    if st.failed:
        overall = "FAILED"
        fix = st.errors[0][2] if st.errors and st.errors[0][2] else "Read the error block below."
        nxt = (f"{fix}\nAgent: fix only environment/runtime problems (allowed). For a wrong-folder or missing-project problem, "
               "do NOT try to rebuild anything: STOP and relay the sentence above to the user.")
    elif st.agent_todo:
        overall = "BLOCKED_ON_AGENT"
        lines = []
        for kind, files in st.agent_todo:
            what = ("label each tweet (JSON array exactly as the prompt in the file specifies)" if kind == "label"
                    else "score each item (JSON array exactly as the prompt in the file specifies)")
            for p in files:
                lines.append(f"- {p.relative_to(ROOT)} -> {what}, save as {p.with_suffix('').name}.out.json in the same folder")
        nxt = ("AGENT ACTION. Open ONLY these batch files (nothing else in data/ while doing it, for label independence):\n"
               + "\n".join(lines) + "\nThen run `python scripts/pipeline.py` again.")
    elif st.human_todo:
        overall = "BLOCKED_ON_HUMAN"
        nxt = "HUMAN ACTION REQUIRED. Agent: STOP and relay this to the user verbatim:\n" + "\n".join(f"- {x}" for x in st.human_todo)
    elif bad:
        overall, nxt = "NEEDS_ATTENTION", "All stages ran. Some gates warn or fail: report them exactly as listed. Do NOT tune anything to fix them; the user decides the next lever."
    else:
        overall, nxt = "READY_FOR_REVIEW", "All stages ran and gates pass. Report the headline table and the file locations, then stop."
    if overall == "BLOCKED_ON_HUMAN" and (bad or pend):
        nxt += "\n\n(Numbers already exist: report the gates below as well.)"

    md = [f"# STATUS: {overall}", f"_generated {time.strftime('%Y-%m-%d %H:%M:%S')}{' | PLUMBING TEST, numbers not reportable' if a.plumbing_test else ''}_\n",
          "## Next action", nxt, "", "## Stages", "| stage | state | note |", "|---|---|---|"]
    md += [f"| {n} | {s} | {note} |" for n, s, note in st.stages]
    if st.gates:
        md += ["", "## Gates (thresholds are heuristics defined in scripts/pipeline.py)", "| gate | result | detail |", "|---|---|---|"]
        md += [f"| {n} | **{s}** | {d} |" for n, s, d in st.gates]
    if HEADLINE_MD.exists() and not st.failed:
        tbl = section(HEADLINE_MD.read_text(encoding="utf-8"), "### Intent classification")
        md += ["", "## Headline (copied from eval/results/headline_v2.md)", tbl]
    if st.errors:
        md += ["", "## Errors"]
        for n, e, fix in st.errors:
            md += [f"### {n}", "```", e, "```", f"Likely fix: {fix}"]
    REPORTS.mkdir(exist_ok=True)
    STATUS.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 1 if st.failed else 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-judge", action="store_true", help="also run the reply-quality judge (only once the system is frozen)")
    ap.add_argument("--plumbing-test", action="store_true", help="allow non-MiniLM embeddings; numbers are NOT reportable")
    a = ap.parse_args(argv)
    st = Status()
    if not stage_root(st):
        return finish(st, a)
    stage_hygiene(st)
    if stage_env(st, a) and stage_sample(st) and stage_pool(st) and stage_labels(st):
        stage_audit_template(st)
        if stage_harness(st, a) and a.with_judge:
            stage_judge(st, a)
            stage_harness(st, a)   # picks up judge scores if they were just imported
    return finish(st, a)


if __name__ == "__main__":
    sys.exit(main())
