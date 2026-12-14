# Support Triage Copilot — report

Brand: **SpotifyCares**. Stack: sentence-transformers `all-MiniLM-L6-v2`, logistic regression, NumPy cosine retrieval, rule escalation, extractive (optional LLM) drafts.

Numbers below are filled by `python eval/harness.py` → `eval/results/headline.json`.

## Problem framing

**Good** for this brand means: (1) the incoming tweet is put in an intent a human would recognise, (2) the draft is a plausible continuation of how Spotify actually replied to a similar case, (3) account takeovers, fraud-shaped billing, and legal language never auto-send.

**Not built:** ticket systems, live X posting, multilingual models, fine-tuned seq2seq, a vector DB, and an LLM on the classify/escalate path.

## Labelling protocol (golden set)

- Population: English, ≥40-character customer cores, paired with a SpotifyCares reply (~27k pairs from TWCS).
- Author artefacts: 8-class taxonomy, 3 seed exemplars per class, high-precision regex LFs, conflict policy.
- Machine loop: LF vote + MiniLM kNN to seeds. Golden rows require agreement (or a high-precision LF). Stratified **28 per intent ≈ 224** examples. Escalation gold from the same written policy (hack/fraud/legal/safety).
- Hold-out: golden `tweet_id`s are excluded from classifier training and from the retrieval index.
- Redaction: `@handles` → `@user`, URLs → `[link]`, `/LS`-style agent initials stripped.
- This is author-owned labelling with a reviewable protocol, not 224 unrelated Mechanical Turk clicks.

See `data/golden/labeling_report.json`.

## Results vs two baselines

| System | Intent acc | Macro-F1 | Escalation F1 | Context prec. | Reply quality (local 1–5) |
|---|---|---|---|---|---|
| Trivial (majority + canned) | *(run harness)* |  | 0 (never escalate) | n/a | low |
| Keyword LFs + extractive | | | | | |
| **Hybrid MiniLM+LR+RAG** | | | | | |

Trivial is the assignment’s “dumb” baseline. Keyword is the simple one (the same LFs, no embeddings). The hybrid has to beat both on intent macro-F1 without collapsing escalation recall.

## Failure analysis (top 5)

1. **Follow-up tweets without the original issue.** “I’m on iOS 11” is a second turn. The pair extractor uses the immediate parent, so some golden rows are underspecified. *Fix:* reconstruct the thread root (one more day).
2. **Playback vs billing on “can’t skip”.** Free-tier skip limits vs failed Premium entitlements share surface form. Seeds and D-14 bias toward billing when purchase language is present; residual errors remain.
3. **Library wipe after takeover.** Dual-intent: security *and* playlists. We label `account_access` + escalate, which is correct for routing and wrong if you wanted library retrieval.
4. **DM-only resolutions in account/billing.** Extractive drafts ask for a DM because that is what the brand did. Faithfulness is high; user-visible “fix” is low. Honest for this corpus.
5. **Catalog vs feature request.** “Please add this album” is both. LFs lean catalog if a title is implied, feature if “please add a feature”. Borderline by construction.

## What is misleading about the headline number?

- **Balanced golden accuracy ≠ production accuracy.** Playback would dominate a live sample; we forced 12.5% per class. Macro-F1 is the number to quote, not accuracy.
- **Weak-to-gold agreement is a ceiling.** The classifier is trained on LFs related to the golden protocol. It will look better here than on a fully independent double-annotated set.
- **Extractive reply quality is not “helpfulness”.** Overlap with retrieved Spotify replies rewards copying the brand, including “send us a DM”.
- **Escalation F1 uses a policy we wrote.** We are measuring rule-fire on rule-labels plus the confidence floor’s extras (false-positive escalations on low-conf playback). Precision will look worse than a keyword-only escalator; that is intended.
- **No LLM does not mean “no generation quality”.** It means we refused to buy a vanity Ragas score.

## What one more week buys

Thread-root reconstruction; 30-example author vs LLM-judge table; a tiny LoRA only if macro-F1 stalls; a production mix-weighted metric; Railway demo with the committed model artifacts.

## How to reproduce (<15 min after MiniLM is cached)

```bash
pip install -r requirements.txt
python scripts/prepare_data.py
python eval/harness.py
python scripts/smoke_test.py
streamlit run app.py
```
