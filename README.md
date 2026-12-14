# SpotifyCares Support Triage Copilot

Hybrid **classify + retrieve + escalate** agent for one brand’s Twitter support queue. Built for the ATRISI Amplify Builder Challenge (proof over theatre) on the ATRISI-oriented stack: local MiniLM embeddings, logistic regression, NumPy cosine, rule escalation, Streamlit.

This is **not** a chatbot wrapper. Only reply *wording* may call an LLM. Intent and escalation do not.

## Headline results

Fill from `eval/results/headline.json` after `python eval/harness.py`.

| System | Intent acc | Macro-F1 | Escalation F1 | Reply quality (1–5 local) |
|---|---|---|---|---|
| Trivial baseline | — | — | 0.00 | — |
| Keyword baseline | — | — | — | — |
| **MiniLM + logreg + RAG** | — | — | — | — |

Golden set: stratified **~224** redacted examples (`data/golden/golden_set.csv`). Labelling protocol: `DECISION_LOG.md` D-06 and `report/REPORT.md`.

## Reproduce in under 15 minutes

```bash
python -m pip install -r requirements.txt
# First MiniLM download is extra; then CPU eval is minutes.

# Uses data/raw/spotify_twcs.csv if present, else searches TWCS_PATH / Downloads/twcs.csv
python scripts/prepare_data.py
python eval/harness.py
streamlit run app.py
```

Single message:

```bash
python -m src.agent "I paid for Premium but I still get ads" --pretty
```

**Do not commit `twcs.csv`.** X’s terms restrict bulk redistribution of tweet text. Raw files are gitignored; golden rows are redacted.

## Architecture

```
message
  → MiniLM embedding (local, frozen)
       ├─ logistic regression → intent + confidence
       └─ cosine kNN over ~1.8k resolved pairs → precedents
  → escalation rules (risk / takeover / confidence floor)
  → draft: nearest non-DM historical reply  (LLM rewrite optional)
```

## Layout

```
config.py                 thresholds + paths
app.py                    Streamlit UI
src/agent.py              orchestrator
src/weak_label.py         LF + seed-kNN labelling loop
src/classifier.py         logreg on embeddings
src/retrieval.py          NumPy cosine index
src/escalate.py           auditable policy
scripts/prepare_data.py   pairs → golden → model → index
eval/harness.py           two baselines + hybrid
data/golden/              author-protocol eval set (committed)
report/REPORT.md          ≤6 page writeup
DECISION_LOG.md           D-01…D-14
```

## Licensing

Kaggle `thoughtvector/customer-support-on-twitter`. Quote tweet text sparingly; handles redacted.
