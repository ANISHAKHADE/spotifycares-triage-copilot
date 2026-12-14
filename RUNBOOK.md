# RUNBOOK v2: follow top to bottom. You do not need a chat for steps 0-6.

Windows note: use `python` (not `python3`). Run everything from the project root (the folder with `config.py`).

## AUTOPILOT (skips most of this file)
Give a VS Code agent the prompt in `AGENT_TASK.md`, or run `python scripts/pipeline.py` yourself in a loop. It does steps 0-3 and 5-8 below, tells you precisely when a LABELLING batch needs a chat/agent and when YOU must act (50-row audit, 30 ratings), and writes `reports/STATUS.md`. The manual steps below are the fallback.

## 0. Apply the patch + hygiene (10 min)
1. Unzip `stc3_v2_patch.zip` INTO the project root, overwrite `config.py` when asked.
2. DELETE `Hiver SDE Intern Assignment.pdf` and `Support Triage Copilot - Build Plan.pdf` from the repo root (another company's assignment; do not publish it).
3. Add the line `*.pdf` to `.gitignore`.
4. In `README.md` replace "Built for the Hiver-style take-home" with "Built for the ATRISI Amplify Builder Challenge".
5. `git init`, then commit in small steps with real messages ("add eval v2", "rebuild retrieval pool"). The commit history is evidence for ATRISI's "Reproducibility" gap.
6. Check: `git status` must NOT list `data/raw/`, `.env`, `*.pdf`, `*.joblib`.
7. Paste `DECISION_LOG_ADD.md` at the bottom of `DECISION_LOG.md`.

## 1a. Clean Windows setup (do this once, before step 1)
```
py -3.11 -m venv .venv
.venv\Scripts\activate            # PowerShell blocked? run: Set-ExecutionPolicy -Scope Process Bypass
pip install torch --index-url https://download.pytorch.org/whl/cpu    # small CPU build, avoids a 2 GB download
pip install -r requirements.txt
```
Use Python 3.11 (see runtime.txt). The pinned numpy/pandas have no wheels for 3.13 and fail to build. First run downloads MiniLM (~90 MB) from huggingface.co: needs internet (college proxy -> use a hotspot). A "symlinks not supported" warning from huggingface_hub is harmless.
Save the chat replies with VS Code, not Notepad. Save CSVs you edit as "CSV UTF-8". Never open golden_v2.csv in Excel and re-save it.

## 1. Environment check (2 min)
```
pip install -r requirements.txt
python -c "from src.embeddings import backend_name; print(backend_name())"
python scripts/smoke_test.py
```
Must print `sentence-transformers (all-MiniLM-L6-v2)`. If it prints `tfidf-fallback`, the model download failed: see "Errors" below. Do NOT continue: the saved classifier expects MiniLM vectors.

## 2. Sample golden v2 (1 min)
`python scripts/make_golden_v2.py` -> `data/golden/golden_v2_unlabeled.csv` (~225-240 rows, no labels).

## 3. Rebuild retrieval index from all eligible pairs (3-6 min CPU)
`python scripts/rebuild_pool.py`   (must come AFTER step 2 so golden rows are excluded)

## 4. Independent labels (20 min, ~15k tokens total across 4 tiny chats)
```
python scripts/llm_batch.py export-label
```
For each `data/golden/label_batches/label_NN.txt`: open a FRESH chat (Haiku or Sonnet, thinking OFF), paste the whole file, save the reply as `label_NN.out.json` in the same folder (raw reply is fine, fences and chatter are tolerated).
```
python scripts/llm_batch.py import-label
```
It prints how many rows are missing/invalid and, importantly, **how precise your keyword rules really are** against independent labels. If rows are missing:
`python scripts/llm_batch.py export-label --only-missing --tag fix1`, label that batch, import again.
Have an API key in `.env`? Add `--api` to export-label and skip the pasting.

## 5. Human audit (15 min, the most valuable 15 minutes in the project)
```
python scripts/llm_batch.py audit-sample
```
Open `data/golden/human_audit_template.csv`. Fill `my_intent` and `my_escalate` (TRUE/FALSE) for all 50 rows WITHOUT looking at any model output. Save as `data/golden/human_audit.csv`.

## 6. First honest numbers (2 min)
`python eval/harness_v2.py` -> prints and writes `eval/results/headline_v2.md` (+ `errors_hybrid.csv`, `errors_escalation.csv`).
Commit it. Read the "legacy v1" table: that gap is your "what is misleading" story.

## 7. What to do with the numbers (decision tree)
- Accuracy where NO keyword fires is far below where one fires -> the weak labels are the bottleneck. Fix: label ~400 more RANDOM training rows with the same batch tool, retrain. Ask for `train_v2.py` in a new chat (attach PROJECT_STATE.md + headline_v2.md only).
- Escalation recall on slice A is low (check `errors_escalation.csv`) -> add the missed phrasings to `RISK_KEYWORDS`, re-run, and report the before/after honestly.
- Hybrid ~ TF-IDF baseline -> that is a legitimate finding. Report it; do not tune until it "wins".
- Label audit agreement < 80% -> your taxonomy has fuzzy boundaries; that goes in the report as failure mode #1.

## 8. Reply-quality judge (last, after the system is frozen; 40 min)
```
python eval/harness_v2.py              # creates judge_items.csv + human_scores_template.csv (frozen on first run)
python scripts/llm_batch.py export-judge
```
Paste each `judge_NN.txt` into a fresh chat, save as `judge_NN.out.json`, then `python scripts/llm_batch.py import-judge`.
Rate `human_scores_template.csv` yourself (fit, grounded, 1-5, 30 rows), save as `eval/results/human_scores.csv`. Re-run the harness: it prints judge-vs-human agreement.
If you change the system after this step, delete `judge_items.csv`, `judge_scores.csv`, `human_scores*.csv` and redo.

## 9. Failure analysis (30 min, one chat)
Open `errors_hybrid.csv`, copy the 30 highest-confidence wrong rows into one chat: "group these into 5 failure modes, one real example + one hypothesis each". Verify each example yourself before it goes in the report.

## 9b. GO / NO-GO before any deployment (all five must be true)
1. **Integrity:** harness prints backend `sentence-transformers`, no LEAKAGE abort, label audit shows N=50 and no "rows skipped" warning.
2. **Honest numbers:** every figure in README/REPORT is copied from `eval/results/headline_v2.md`. The legacy-v1 table is in the report. If hybrid does not beat TF-IDF, say so.
3. **Fresh-clone test (the "<15 minutes" claim):** clone your GitHub repo into a NEW folder, new venv, follow ONLY the README: download CSV -> `python scripts/prepare_data.py` -> `python scripts/rebuild_pool.py` -> `python eval/harness_v2.py`. It must reproduce headline_v2.md without you touching anything. (Commit `golden_v2_unlabeled.csv` and `golden_v2.csv` so nobody needs to re-label.) Anything that fails here WILL fail for the reviewer.
4. **App smoke test:** `streamlit run app.py` and try five messages: "my account got hacked and I cant log in" -> ESCALATE with a risk reason; "spotify keeps skipping songs on my iphone" -> auto-handle, playback_bug, precedent shown; "love my Wrapped, thanks" -> other_feedback; "asdf qwerty" -> low-confidence ESCALATE; empty text and a 2,000-character paste -> no crash.
5. **Repo hygiene:** `git status` shows no `data/raw`, `.env`, `*.pdf`, `*.joblib`; `git grep -inE "api_key|token|secret"` finds nothing real; README top says what it is, how to run it, and the headline table.

**What ships to production:** code + the classifier (28 KB, no tweet text). The retrieval index contains tweet text; do NOT commit it to a public repo. For the live demo ship a small redacted demo index (<= ~1,500 pairs, handles already @user) or deploy from your local folder. Ask for the exact deploy commands on deploy day so they are checked against current Railway / Hugging Face Spaces docs.

## 10. Deploy + submit
- Streamlit app = `app.py`. torch is large: for Railway use CPU torch (`--extra-index-url https://download.pytorch.org/whl/cpu`) or deploy on Hugging Face Spaces. Do not commit `data/index` or `data/processed` to the PUBLIC repo (tweet text); deploy from your local folder. Ask for exact commands on deploy day (verify against current docs).
- ATRISI form needs: public repo URL, live URL, 2-minute demo video, "what I learned". Demo script: problem (15s), one risky message -> escalate (30s), one normal message -> draft + precedent (30s), the legacy-v1 vs v2 table and what it taught you (30s), what's next (15s).

## Errors: what to paste into a chat (saves 80% of tokens)
1. Start a NEW chat. First message = `PROJECT_STATE.md` (whole file).
2. Then: the command you ran, the LAST 25 lines of the traceback, and ONLY the one function/file named in it.
3. Say "reply with a minimal diff, not whole files".
More: label file saved as `x.out.json.txt` or UTF-16 -> handled automatically. `WARNING ... renumbered` -> re-paste that batch, add "keep the numbers I gave you". Wrong intent spelling in audit -> harness warns how many rows it skipped. Known ones: `No module named src` -> run from project root. `tfidf-fallback` -> `pip install -U sentence-transformers huggingface_hub`, check internet/proxy, retry step 1. `LEAKAGE` -> redo steps 2 then 3. `parquet` error -> `pip install pyarrow`.
