# AGENT_TASK: run the evaluation pipeline to completion, then report honestly

You are a coding agent with terminal access inside this repo (SpotifyCares support-triage copilot). Read `PROJECT_STATE.md` first (2 min). Your job is to MEASURE and REPORT. You are not here to make the numbers look good.

## Hard rules (breaking any one invalidates the whole project)
1. DO NOT edit: `eval/harness_v2.py`, `src/weak_label.py`, `src/escalate.py`, `src/intents.py`, anything in `data/golden/` (the pipeline writes those), or generated files in `eval/results/`. DO NOT tune thresholds, keywords, models or labels to improve a metric.
2. You MAY fix environment/runtime errors (installs, paths, encodings, a typo in `scripts/pipeline.py` or `scripts/llm_batch.py`). Log EVERY code edit in `reports/AGENT_CHANGES.md` (file, why, 3-line diff). Max 3 fix attempts per error, then STOP and report.
3. NEVER create or fill `data/golden/human_audit.csv` or `eval/results/human_scores.csv`. They are the human's blind judgments; fabricating them destroys the evidence the project rests on.
4. NEVER `git push`, delete user data, open or print `.env` values, or install packages outside `.venv`. Commit locally only.
5. LABEL BY READING, NOT BY CODE. When pipeline.py asks you to label/score a batch: open ONLY that `.txt` batch file, read each tweet yourself, and write the JSON answer file. Do NOT write a script, regex, keyword list or classifier to produce labels, do NOT reuse the project's rules, and do NOT open `golden_v2_unlabeled.csv` or v1 labels meanwhile. Independence from the keyword rules is the entire point. Keep the ids exactly as given in the file.
6. Never claim success without reading `reports/STATUS.md` after the last run.

## Setup (once; skip if `.venv` exists and imports work)
0. Confirm the repo root contains `src/`, `data/`, `app.py` and `requirements.txt`. If any is missing, STOP: tell the user the patch must be unzipped INTO their original project folder. Do not try to rebuild the project.
1. Install ONLY with `pip install -r requirements.txt` (versions are pinned on purpose: the saved classifier was trained with them). Never install unpinned packages by hand.
Windows PowerShell:
`py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1; pip install torch --index-url https://download.pytorch.org/whl/cpu; pip install -r requirements.txt`
macOS/Linux:
`python3.11 -m venv .venv && source .venv/bin/activate && pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt`
If Python 3.11 is missing, STOP and tell the user to install it. Always run python from the venv. First run downloads MiniLM (~90 MB), which needs internet.

## Loop
1. `python scripts/pipeline.py`  (it prints and writes `reports/STATUS.md`)
2. Read `# STATUS: <state>` and `## Next action`.
   - BLOCKED_ON_AGENT: do exactly what it lists (rule 5), then go to 1.
   - BLOCKED_ON_HUMAN: STOP. Relay the Next action to the user verbatim, and report the gates.
   - FAILED: read the named log in `reports/logs/`. Fix only environment/runtime problems (rule 2). Otherwise STOP and report.
   - NEEDS_ATTENTION or READY_FOR_REVIEW: STOP and write the final report.
3. After a stage changes files, commit locally: `git add -A && git commit -m "<stage name>"`. First run `git status` and confirm it does NOT stage `.venv`, `__pycache__`, `data/raw`, `.env`, `*.pdf`, `*.joblib`; if it would, STOP.
4. Only when the user says the system is frozen, run `python scripts/pipeline.py --with-judge`.

## Final report (copy this shape; no extra prose)
RESULT: <Overall state>
STAGES: one line each, verbatim from STATUS.md
GATES: the table verbatim (PASS / WARN / FAIL / PENDING)
HEADLINE: the intent table verbatim
CODE CHANGES: contents of reports/AGENT_CHANGES.md, or "none"
WHAT THE USER MUST DO: from Next action
NOT VERIFIED: anything you could not check
Do not interpret WARN/FAIL gates as bugs to fix. They are findings. Report them plainly.
