# PROJECT_STATE: paste this FIRST in any new chat. Update the STATUS block after each session.

## Goal
ATRISI Amplify Builder Challenge entry (also an ML/AI-intern interview artifact): **SpotifyCares Support Triage Copilot**. Classify a customer tweet into 8 intents, draft a reply grounded in how the brand resolved similar cases (retrieval), and decide auto-handle vs escalate with a stated reason. The hard part is PROVING it is trustworthy. Deliverables: public GitHub repo + README (reproducible <15 min), live URL, 2-min demo video, report incl. mandatory "what is misleading about my headline number", decision log. Hand-labelling 224 rows is NOT required. Deadline: submit by Tue 15 Dec 2026.

## Stack
Python 3.11, sentence-transformers all-MiniLM-L6-v2 (frozen), LogisticRegression, NumPy cosine retrieval over ~20k resolved pairs, rule-based escalation (risk keywords + confidence floor 0.55), extractive reply (LLM optional), Streamlit. Dataset: Kaggle Customer Support on Twitter, SpotifyCares slice (21,033 usable pairs). Never commit raw tweets / data/raw.

## File map
config.py (paths, thresholds) | src/{intents,weak_label,classifier,retrieval,escalate,generate,agent,embeddings,clean,pairs}.py | scripts/prepare_data.py (v1 pipeline) | scripts/make_golden_v2.py (sample) | scripts/rebuild_pool.py | scripts/llm_batch.py (label/judge/audit IO) | scripts/pipeline.py (AUTOPILOT: runs everything automatable, writes reports/STATUS.md) | AGENT_TASK.md (single-prompt instructions for a VS Code agent) | eval/harness_v2.py (THE evaluation) | eval/harness.py (v1, do not cite) | app.py | RUNBOOK.md | DECISION_LOG.md

## Known facts (measured, not guessed)
- v1 golden (224) was built where keyword rules and seed-kNN agreed -> keyword baseline scores 100% on it; v1 escalation labels came from the SAME function used at runtime and had 1 positive. v1 numbers are invalid and only used as the cautionary table.
- Keyword rules abstain on 66% of all pairs. Escalation-pattern prevalence in all pairs is 3.4% (golden v1 had 0.4%).
- 67% (account) and 75% (billing) of historical brand replies are DM requests; playback 14%, device 20%.
- v1 retrieval pool had 88 playback and 59 catalog precedents (earliest-tweet slice); replaced by full-pool index.
- v1 "faithfulness" was token overlap with the reply that IS the draft (~1.0 by construction); removed.

## Fast path
`python scripts/pipeline.py` (add `--with-judge` once the system is frozen). Read reports/STATUS.md: it says what ran, gate results, and who must act next (agent / human). Re-run after each action; finished stages are skipped.

## STATUS (edit me)
- [x] v1 pipeline built and artifacts trained (Cursor), never evaluated
- [x] Audit + v2 patch written and tested with a stub embedder (not with real MiniLM)
- [ ] 0 hygiene + git init   [ ] 1 env check   [ ] 2 sample golden v2   [ ] 3 rebuild pool
- [ ] 4 labels imported   [ ] 5 human audit   [ ] 6 headline_v2.md produced
- [ ] 7 improve weakest lever   [ ] 8 judge + human 30   [ ] 9 failure analysis
- [ ] 10 deploy   [ ] README/REPORT filled from headline_v2.md   [ ] video   [ ] submitted
Latest headline numbers: (paste the table from eval/results/headline_v2.md)
Open problem right now: (one line)

## Rules for the assistant
- Reply with minimal diffs or one function, never whole files unless asked. Prefer a short script over prose.
- Never invent numbers: every figure in README/REPORT must come from eval/results/headline_v2.md.
- Do not tune until the system "wins"; report what is true.
- End EVERY reply with one line: "Model/effort check: ..." saying whether the current Claude model/effort setting is overkill, right, or too low for the NEXT step, and what to switch to.
