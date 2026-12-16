"""Deterministic pre-deployment gate (no LLM, no network).

  python scripts/preflight.py --freeze   # ONCE, when you are happy: records sha256 of everything that produced your numbers
  python scripts/preflight.py            # any time: verifies code, bundle, repo hygiene, frozen files, README freshness
  python scripts/preflight.py --skip-smoke   # skip loading the model (fast)

Writes reports/PREFLIGHT.md. Last printed line is READY_FOR_DEPLOYMENT or NOT_READY (n blocking).
FAIL = blocking. WARN = read it, usually fine. INFO = for your notes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPLOY, REPORTS = ROOT / "deploy", ROOT / "reports"
FROZEN = REPORTS / "FROZEN.json"
GREETING = re.compile(
    r"\b(?:[Hh]ey|[Hh]i|[Hh]ello|[Hh]iya)\s+(?!(?i:there|spotify|guys|all|team|friend|friends|everyone|premium|free|we|our|can|could|please|"
    r"thanks|thank|sorry|just|let|are|is|it|you|your|if|so|hope|this|that|the|a|an|i|im)\b)[A-Z][a-z]{1,14}\b")
FORBIDDEN = re.compile(r"(^|/)(\.env$|\.venv/|deploy/|data/raw/|data/processed/|data/index/|data/models/)|\.(joblib|npz|parquet|pdf|pkl)$|__pycache__")
SECRETS = re.compile(r"sk-ant-[A-Za-z0-9_\-]{10,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|(?i:api[_-]?key)\s*[:=]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']")
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def protected() -> list[Path]:
    fixed = ["config.py", "eval/harness_v2.py", "scripts/pipeline.py", "scripts/llm_batch.py", "scripts/make_golden_v2.py", "scripts/rebuild_pool.py",
             "scripts/audit_consensus.py", "scripts/audit_draft.py", "data/golden/golden_v2.csv",
             "data/golden/human_audit.csv", "data/models/intent_logreg.joblib", "eval/results/headline_v2.md", "eval/results/headline_v2.json"]
    out = [ROOT / f for f in fixed if (ROOT / f).exists()]
    return out + sorted((ROOT / "src").glob("*.py"))


def pins(p: Path) -> dict[str, str]:
    return {m.group(1).lower(): m.group(2) for m in re.finditer(r"^([A-Za-z0-9_\-]+)==([\d.]+)", p.read_text(encoding="utf-8"), re.M)} if p.exists() else {}


def smoke(deploy: Path, hook=None) -> list[tuple[str, str, str]]:
    """Import the BUNDLED code exactly as the container would (cwd = bundle root) and exercise it."""
    res = []
    old_cwd, old_path = os.getcwd(), list(sys.path)
    purge = lambda: [sys.modules.pop(k) for k in list(sys.modules) if k == "config" or k == "src" or k.startswith("src.")]  # noqa: E731
    purge()
    old_flag, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    os.chdir(deploy)
    sys.path.insert(0, str(deploy))
    try:
        import src.embeddings as emb
        if hook:
            hook(emb)
        from src.agent import SupportAgent
        t0 = time.time()
        agent = SupportAgent(mock_llm=True)
        res.append(("PASS", "bundle loads", f"agent + index loaded in {time.time() - t0:.1f}s"))
        cases = [("my account got hacked and I cant log in", "hard"), ("spotify keeps skipping songs on my iphone", "intent"),
                 ("love my Wrapped, thanks", "other"), ("asdf qwerty", "esc"), ("", "crash"), ("x" * 2000, "crash")]
        for text, kind in cases:
            label = repr(text[:34]) + ("…" if len(text) > 34 else "")
            try:
                r = agent.handle(text)
            except Exception as e:  # noqa: BLE001
                res.append(("FAIL", f"smoke {label}", f"raised {type(e).__name__}: {e}"))
                continue
            leaks = [t for t in [r.draft_reply] + [x.get("agent_reply", "") for x in r.retrieved] if GREETING.search(t or "")]
            if leaks:
                res.append(("FAIL", f"smoke {label}", f"greeting first-name leak: {leaks[0][:70]!r}"))
            if kind == "hard":
                ok = r.escalate and bool(r.reason)
                res.append(("PASS" if ok else "FAIL", f"smoke {label}", f"escalate={r.escalate}, intent={r.intent}, reason={r.reason!r}"))
            elif kind == "intent":
                ok = r.intent in ("playback_bug", "device_platform")
                res.append(("PASS" if ok else "WARN", f"smoke {label}", f"intent={r.intent} conf={r.confidence:.2f} escalate={r.escalate}"))
            elif kind == "other":
                res.append(("PASS" if r.intent == "other_feedback" else "WARN", f"smoke {label}", f"intent={r.intent} conf={r.confidence:.2f}"))
            elif kind == "esc":
                res.append(("PASS" if r.escalate else "WARN", f"smoke {label}", f"escalate={r.escalate} conf={r.confidence:.2f} reason={r.reason!r}"))
            else:
                res.append(("PASS", f"smoke {label}", f"no crash, escalate={r.escalate}"))
        if "import gradio" in (deploy / "app.py").read_text(encoding="utf-8"):
            try:
                import gradio  # noqa: F401
            except ImportError:
                res.append(("INFO", "gradio UI handler", "gradio not installed locally; `pip install gradio==5.49.1` to include this check"))
            else:
                import importlib.util
                spec = importlib.util.spec_from_file_location("deploy_app", deploy / "app.py")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                route = mod.triage("my account got hacked and I cant log in", "(type your own)")[0]
                res.append(("PASS" if "ESCALATE" in route else "FAIL", "gradio handler: risky message", route.splitlines()[0]))
                empty = mod.triage("", "(type your own)")
                res.append(("PASS" if empty[0] and not empty[1] else "FAIL", "gradio handler: empty input", empty[0][:60]))
                res.append(("PASS" if hasattr(mod, "demo") else "FAIL", "gradio `demo` object exists", "ok" if hasattr(mod, "demo") else "app.py must define demo"))
    except Exception as e:  # noqa: BLE001
        res.append(("FAIL", "bundle loads", f"{type(e).__name__}: {e}"))
    finally:
        os.chdir(old_cwd)
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_flag
        purge()
        for d in deploy.rglob("__pycache__"):
            shutil.rmtree(d, ignore_errors=True)
    return res


def main(argv=None, smoke_hook=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args(argv)
    REPORTS.mkdir(exist_ok=True)
    if a.freeze:
        FROZEN.write_text(json.dumps({str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in protected()}, indent=1), encoding="utf-8")
        print(f"froze {len(protected())} files -> {FROZEN}")
    C: list[tuple[str, str, str]] = []
    add = lambda s, n, d: C.append((s, n, d))  # noqa: E731

    # 1 syntax of every .py
    bad = []
    for p in ROOT.rglob("*.py"):
        if SKIP_DIRS & set(p.relative_to(ROOT).parts):
            continue
        try:
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        except SyntaxError as e:
            bad.append(f"{p.relative_to(ROOT)}:{e.lineno}")
    add("FAIL" if bad else "PASS", "all .py files compile", ", ".join(bad) or "ok")

    # 2 frozen files
    if FROZEN.exists():
        fz = json.loads(FROZEN.read_text(encoding="utf-8"))
        changed = [k for k, h in fz.items() if k != "scripts/make_deploy_bundle.py" and (not (ROOT / k).exists() or sha(ROOT / k) != h)]
        add("FAIL" if changed else "PASS", "protected files unchanged since freeze",
            f"CHANGED: {changed[:6]}  (if intentional: rebuild bundle, re-run pipeline, then --freeze again)" if changed else f"{len(fz)} files identical")
    else:
        add("WARN", "protected files unchanged since freeze", "not frozen yet: run `python scripts/preflight.py --freeze` once you are happy")

    # 3 tests
    if (ROOT / "tests").exists():
        try:
            import pytest  # noqa: F401
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True, timeout=300)
            add("PASS" if r.returncode == 0 else "WARN", "unit tests (tests/)", (r.stdout.strip().splitlines() or ["no output"])[-1])
        except ImportError:
            add("INFO", "unit tests (tests/)", "pytest not installed; run `pip install pytest` to include them")

    # 4 git hygiene
    if (ROOT / ".git").exists():
        r = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
        files = [f for f in r.stdout.splitlines() if f]
        if not files:
            add("WARN", "git: tracked files", "nothing committed yet (git add -A && git commit)")
        else:
            forb = [f for f in files if FORBIDDEN.search(f)]
            add("FAIL" if forb else "PASS", "git: no data/secrets/binaries tracked", f"TRACKED: {forb[:8]}" if forb else f"{len(files)} files tracked, none forbidden")
            hits = []
            for f in files:
                p = ROOT / f
                if p.suffix in (".py", ".md", ".txt", ".json", ".env", ".yml", ".yaml", ".toml") and p.exists() and p.stat().st_size < 400_000:
                    if SECRETS.search(p.read_text(encoding="utf-8", errors="ignore")):
                        hits.append(f)
            add("FAIL" if hits else "PASS", "git: no secrets in tracked text files", f"possible secret in {hits[:5]}" if hits else "none found")
    else:
        add("WARN", "git repository", "no .git folder: nothing to push yet")

    # 5 deploy bundle (Gradio Space; a legacy Docker bundle is still recognised)
    docker = (DEPLOY / "Dockerfile").exists()
    req_name = "requirements-deploy.txt" if docker else "requirements.txt"
    need = ["README.md", "app.py", "config.py", req_name, "data/models/intent_logreg.joblib", "data/index/retrieval.npz", "src/agent.py"] + (["Dockerfile"] if docker else [])
    if not DEPLOY.exists():
        add("FAIL", "deploy bundle", "deploy/ missing: run scripts/make_deploy_bundle.py")
    else:
        caches = [d for d in DEPLOY.rglob("__pycache__")]
        for d in caches:
            shutil.rmtree(d, ignore_errors=True)
        if caches:
            add("INFO", "bundle caches", f"removed {len(caches)} __pycache__ folder(s) from deploy/ (they must not be uploaded)")
        miss = [n for n in need if not (DEPLOY / n).exists()]
        junk = [str(p.relative_to(DEPLOY)) for p in DEPLOY.rglob("*") if p.name in (".env", ".DS_Store") or p.suffix == ".pyc"]
        add("FAIL" if miss or junk else "PASS", "bundle complete and clean", f"missing {miss}; junk {junk[:4]}" if miss or junk else "all required files, no caches/.env")
        if not miss:
            rd, app_txt = (DEPLOY / "README.md").read_text(encoding="utf-8"), (DEPLOY / "app.py").read_text(encoding="utf-8")
            if docker:
                df = (DEPLOY / "Dockerfile").read_text(encoding="utf-8")
                ok = "sdk: docker" in rd and "app_port: 7860" in rd and "--server.port=7860" in df
                add("PASS" if ok else "FAIL", "Space header + port consistent (Docker)", "ok" if ok else "README needs sdk: docker + app_port: 7860")
                add("WARN", "Docker SDK may be paid on free accounts", "this Space type showed as 'Paid' for some accounts: prefer the Gradio bundle")
            elif "sdk: gradio" in rd:
                ok = "sdk: gradio" in rd and "app_file: app.py" in rd and "python_version:" in rd and "sdk_version:" in rd and "sdk: docker" not in rd
                add("PASS" if ok else "FAIL", "Space header (Gradio SDK)", "sdk/app_file/python_version/sdk_version present" if ok else "README needs sdk: gradio, sdk_version, python_version, app_file: app.py")
                add("PASS" if "import gradio" in app_txt and "demo" in app_txt else "FAIL", "bundled app is a Gradio app with `demo`", "ok" if "import gradio" in app_txt else "app.py is not Gradio")
                rq = (DEPLOY / req_name).read_text(encoding="utf-8")
                add("PASS" if "streamlit" not in rq and "gradio==" not in rq else "WARN", "requirements free of streamlit / gradio pin", "ok" if "streamlit" not in rq and "gradio==" not in rq else "remove streamlit; do not pin gradio here")
            else:
                rq = (DEPLOY / req_name).read_text(encoding="utf-8")
                add("PASS" if "import streamlit" in app_txt else "FAIL", "bundled app is the Streamlit app (Streamlit Cloud target)", "ok" if "import streamlit" in app_txt else "app.py is not Streamlit")
                add("PASS" if "streamlit" in rq and "torch" in rq and "download.pytorch.org/whl/cpu" in rq else "WARN", "requirements: streamlit + CPU torch", "ok" if "download.pytorch.org/whl/cpu" in rq else "add the CPU torch index line")
            stale = [n for n in ["config.py"] + [f"src/{p.name}" for p in (ROOT / "src").glob("*.py")] + (["app.py"] if (docker or "import streamlit" in app_txt) else [])
                     if not (DEPLOY / n).exists() or sha(ROOT / n) != sha(DEPLOY / n)]
            add("FAIL" if stale else "PASS", "bundle mirrors current source", f"STALE: {stale[:6]} -> re-run make_deploy_bundle.py" if stale else "config.py and src/ identical to project files")
            try:
                import numpy as np
                z = np.load(DEPLOY / "data/index/retrieval.npz", allow_pickle=True)
                reps = [str(x) for x in z["agent_replies"]]
                leaks = [x for x in reps if GREETING.search(x)]
                add("FAIL" if leaks else "PASS", "public index has no greeting first names", f"{len(leaks)} of {len(reps)} replies still match, e.g. {leaks[0][:60]!r}" if leaks else f"0 of {len(reps)}")
                add("PASS" if len(reps) <= 1500 else "WARN", "demo index is small", f"{len(reps)} pairs (public data, keep it small)")
            except Exception as e:  # noqa: BLE001
                add("FAIL", "public index readable", f"{type(e).__name__}: {e}")
            size = sum(p.stat().st_size for p in DEPLOY.rglob("*") if p.is_file()) / 1e6
            add("PASS" if size < 50 else "WARN", "bundle size", f"{size:.1f} MB")
    # 6 pins must match so the pickled classifier loads identically in the Space
    rp, dp = pins(ROOT / "requirements.txt"), pins(DEPLOY / req_name)
    for pkg, sev in (("scikit-learn", "FAIL"), ("numpy", "FAIL"), ("sentence-transformers", "FAIL"), ("pandas", "WARN")):
        if pkg in rp and pkg in dp and rp[pkg] != dp[pkg]:
            add(sev, f"pin {pkg}", f"project {rp[pkg]} vs deploy {dp[pkg]}")
    if not any(c[1].startswith("pin ") for c in C):
        add("PASS", "dependency pins match (project vs deploy)", ", ".join(f"{k} {v}" for k, v in dp.items() if k in rp))

    # 7 evidence artifacts + README freshness
    for f, sev in (("eval/results/headline_v2.md", "FAIL"), ("data/golden/golden_v2.csv", "FAIL"), ("data/golden/human_audit.csv", "WARN"), ("reports/audit_provenance.md", "WARN")):
        add("PASS" if (ROOT / f).exists() else sev, f"evidence: {f}", "present" if (ROOT / f).exists() else "missing")
    rm = ROOT / "README.md"
    hj = ROOT / "eval/results/headline_v2.json"
    if rm.exists() and hj.exists():
        txt, acc = rm.read_text(encoding="utf-8"), json.loads(hj.read_text(encoding="utf-8"))["systems"]["hybrid"]["acc"]
        add("PASS" if f"{acc:.1%}" in txt else "WARN", "README quotes the current hybrid accuracy", f"looking for {acc:.1%}" + ("" if f"{acc:.1%}" in txt else ": README is stale or not written yet"))
        add("PASS" if re.search(r"hf\.space|huggingface\.co/spaces", txt) else "WARN", "README links the live demo", "found" if re.search(r"hf\.space|huggingface\.co/spaces", txt) else "add the Space URL")
    else:
        add("WARN", "README freshness", "README.md or headline_v2.json missing")

    # 8 smoke test of the bundled app
    if a.skip_smoke or not DEPLOY.exists():
        add("INFO", "smoke test of bundled app", "skipped")
    else:
        C.extend(smoke(DEPLOY, smoke_hook))

    nf = sum(1 for c in C if c[0] == "FAIL")
    nw = sum(1 for c in C if c[0] == "WARN")
    verdict = "READY_FOR_DEPLOYMENT" if nf == 0 else f"NOT_READY ({nf} blocking)"
    md = [f"# PREFLIGHT: {verdict}", f"_generated {time.strftime('%Y-%m-%d %H:%M:%S')} | {nf} FAIL, {nw} WARN, {sum(1 for c in C if c[0] == 'PASS')} PASS_\n",
          "| result | check | detail |", "|---|---|---|"] + [f"| **{s}** | {n} | {d} |" for s, n, d in C]
    (REPORTS / "PREFLIGHT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md) + f"\n\n{verdict}")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
