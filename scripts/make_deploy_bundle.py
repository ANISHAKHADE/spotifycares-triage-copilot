"""Build deploy/ : everything a Hugging Face *Gradio* Space needs (free CPU), in one folder.

    python scripts/make_deploy_bundle.py            # demo index of 800 redacted pairs
    python scripts/make_deploy_bundle.py --n 500    # even smaller

Why a small demo index: the full retrieval index holds ~20k tweet texts. X's developer terms restrict bulk public redistribution
of tweet content (I am not a lawyer; stay conservative). The live demo only needs enough precedents to look sensible, so it ships a
small, handle-redacted sample. The full index stays on your machine and is never committed (deploy/ is gitignored).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.clean import scrub_names
from src.retrieval import build_index, save_index

OUT = ROOT / "deploy"

GRADIO_APP = r'''\
"""Gradio console for the SpotifyCares support-triage copilot (Hugging Face Space, free CPU)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr

try:  # ZeroGPU Spaces insist on one @spaces.GPU function at startup; this one is never called, so no GPU quota is used
    import spaces

    @spaces.GPU
    def _zerogpu_startup_check() -> bool:
        return True
except Exception:  # CPU Space or local run
    pass

import config
from src.agent import SupportAgent

AGENT = SupportAgent(mock_llm=True) if Path(config.CLF_PATH).exists() else None
MAX_CHARS = 1000
NONE = "(type your own)"
EXAMPLES = [
    "someone got into my account and wiped my playlists, I already reset the password",
    "Spotify keeps buffering every 10 seconds on wifi and then the app freezes",
    "I paid for Premium yesterday but I still get ads and can't skip",
    "please add a block-artist button - I keep getting recommended the same people",
    "Roku stick says my Spotify account is already in use when it isn't",
]
NOTE = (
    "Draft = a real past brand reply to the closest similar case (extractive, no LLM, so it can mention another case's details). "
    "The demo index holds 800 redacted public pairs; first names in greetings are scrubbed heuristically. "
    "Accuracy, baselines and limitations are in the project repository."
)


def triage(text: str, pick: str = NONE):
    text = (text or "").strip()[:MAX_CHARS]
    if not text:
        return "Paste a customer message (or pick an example) and click **Triage**.", "", ""
    if AGENT is None:
        return "Model files are missing from this Space.", "", ""
    try:
        r = AGENT.handle(text)
    except Exception as exc:  # keep the demo alive; never show a traceback
        return f"Something went wrong ({type(exc).__name__}). Try another message.", "", ""
    banner = "### 🔴 ESCALATE to a human" if r.escalate else "### 🟢 AUTO-HANDLE"
    route = (f"{banner}\n\n**Intent:** `{r.intent}` · **Confidence:** {r.confidence:.2f} · **Policy:** `{r.policy}`\n\n"
             f"**Reason:** {r.reason}")
    draft = f"### Draft reply\n\n{r.draft_reply}\n\n*method: {r.draft_method} · {r.latency_ms:.0f} ms*"
    rows = []
    for i, p in enumerate(r.retrieved, 1):
        rows.append(f"**{i}. {p['intent']}** · sim={p['score']:.2f}{' · DM-redirect' if p['is_dm'] else ''}\n\n"
                    f"> Customer: {p['customer_text'][:240]}\n>\n> Agent: {p['agent_reply'][:240]}")
    return route, draft, "### Retrieved precedents\n\n" + "\n\n".join(rows)


with gr.Blocks(title="SpotifyCares triage copilot") as demo:
    gr.Markdown("# 🎵 SpotifyCares Support Triage Copilot\n"
                "Classify a customer tweet, retrieve how similar cases were resolved, draft a reply, "
                "and decide **auto-handle vs escalate** with an auditable reason.")
    with gr.Row():
        with gr.Column(scale=1):
            pick = gr.Dropdown([NONE] + EXAMPLES, value=NONE, label="Try an example")
            box = gr.Textbox(lines=6, max_length=MAX_CHARS, label="Incoming customer tweet")
            go = gr.Button("Triage", variant="primary")
        with gr.Column(scale=1):
            out_route = gr.Markdown("Paste a customer message (or pick an example) and click **Triage**.")
            out_draft = gr.Markdown()
            out_prec = gr.Markdown()
    gr.Markdown(NOTE)
    pick.change(lambda p: "" if p == NONE else p, pick, box)
    go.click(triage, [box, pick], [out_route, out_draft, out_prec])

if __name__ == "__main__":
    demo.launch()
'''

# torch from the CPU index (the Space has no GPU); pins match the project so the pickled classifier loads identically.
REQS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
numpy==1.26.4
pandas==2.2.2
scikit-learn==1.5.1
sentence-transformers==3.0.1
joblib>=1.3.0
python-dotenv>=1.0.0
pyyaml>=6.0
tqdm>=4.66.0
"""

REQS_ST = REQS + "streamlit\n"

README_ST = """# SpotifyCares Support Triage Copilot (live demo bundle)

Streamlit demo of a retrieval-based support-triage system: intent classification, retrieval of similar resolved cases,
an extractive draft reply, and an auto-handle vs escalate decision with a stated reason.

The retrieval index here is a small sample of {n} public Twitter customer-support pairs (Kaggle "Customer Support on Twitter"),
@handles replaced by @user, links by [link], greeting first names scrubbed heuristically (some may be missed). Not for redistribution.
Accuracy, baselines, limitations and the evaluation story live in the main project repository: <MAIN_REPO_URL>.
"""

README = """---
title: SpotifyCares Support Triage Copilot
emoji: 🎵
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 5.49.1
python_version: "3.10.13"
app_file: app.py
suggested_hardware: cpu-basic
pinned: false
---

# SpotifyCares Support Triage Copilot (live demo)

Classifies a customer tweet into one of 8 intents, retrieves how the brand resolved similar cases, drafts a grounded reply,
and decides **auto-handle vs escalate** with a stated reason. Drafts are extractive (a real past agent reply); no LLM key is used.

**Read before trusting any number:** accuracy, baselines, confidence intervals and the "what is misleading about my headline number"
section are in the project repository (link in the submission), not in this demo.

**Data note:** the retrieval index here is a small sample of {n} public Twitter customer-support pairs
(Kaggle "Customer Support on Twitter"), @handles replaced by @user, links by [link], and first names in greetings scrubbed heuristically
(some may be missed). It exists only so the demo has precedents to show. Not for redistribution.
Free Spaces sleep when idle: the first load after a pause takes a minute.
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800, help="size of the demo index")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--target", choices=["gradio", "streamlit"], default="gradio", help="gradio = Hugging Face Space; streamlit = Streamlit Community Cloud (GitHub repo)")
    a = ap.parse_args(argv)

    pool = pd.read_parquet(config.INDEX_POOL_PATH).reset_index(drop=True)
    pool["is_dm"] = pool["is_dm"].astype(bool)
    per = max(1, a.n // pool["intent"].nunique())
    parts = []
    for _, g in pool.groupby("intent"):
        w = pd.Series(np.where(g["is_dm"], 1.0, 4.0), index=g.index)   # prefer real in-thread fixes over "DM us" replies
        parts.append(g.sample(n=min(per, len(g)), weights=w, random_state=a.seed))
    demo = pd.concat(parts)
    if len(demo) < a.n:
        rest = pool.drop(demo.index)
        demo = pd.concat([demo, rest.sample(n=min(a.n - len(demo), len(rest)), random_state=a.seed)])
    demo = demo.sample(frac=1.0, random_state=a.seed).head(a.n).reset_index(drop=True)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data" / "models").mkdir(parents=True)
    (OUT / "data" / "index").mkdir(parents=True)
    shutil.copy(ROOT / "config.py", OUT / "config.py")
    if a.target == "gradio":
        (OUT / "app.py").write_text(GRADIO_APP, encoding="utf-8")
    else:
        shutil.copy(ROOT / "app.py", OUT / "app.py")
    shutil.copytree(ROOT / "src", OUT / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(config.CLF_PATH, OUT / "data" / "models" / "intent_logreg.joblib")
    index = build_index(demo["customer_text"], demo["agent_reply"].map(scrub_names), demo["intent"], demo["is_dm"].astype(float))
    save_index(index, OUT / "data" / "index" / "retrieval.npz")
    (OUT / "requirements.txt").write_text(REQS if a.target == "gradio" else REQS_ST, encoding="utf-8")
    (OUT / "README.md").write_text((README if a.target == "gradio" else README_ST).format(n=len(demo)), encoding="utf-8")

    gi = ROOT / ".gitignore"
    txt = gi.read_text(encoding="utf-8") if gi.exists() else ""
    if "deploy/" not in txt.splitlines():
        gi.write_text(txt.rstrip() + "\ndeploy/\n", encoding="utf-8")

    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"deploy bundle ready: {OUT}  ({len(demo)} demo pairs, {size:.1f} MB)")
    print("NEXT: test it locally (see DEPLOY.md step 3), then upload the CONTENTS of deploy/ to your host (Gradio Space or the demo GitHub repo for Streamlit Cloud).")


if __name__ == "__main__":
    main()
