# SpotifyCares Support Triage Copilot

A small retrieval-based triage system for one brand's social-support queue. For each incoming customer tweet it (1) classifies the intent, (2) retrieves how the brand resolved similar cases, (3) drafts a reply from that precedent, and (4) decides **auto-handle vs escalate to a human, with a stated reason**.

**Live demo:** https://spotifycaress-triagee-ymfrehbsvdvkausu2cazxo.streamlit.app/ (free Streamlit Cloud tier: it sleeps when idle, the first load can take a minute)
**2-minute demo video:** https://drive.google.com/file/d/1zmFACiBcNSj9JQ_P2tYlxxTFIRA2uiiH/view?usp=sharing
**Repos:** this one (pipeline, evaluation, decision log) and https://github.com/ANISHAKHADE/spotifycaress-triagee (the small deploy bundle behind the live demo: app, classifier, 800-pair demo index).
**Built for:** the ATRISI Amplify Builder Challenge. Solo project, built with AI coding assistants (see "How this was built").

The point of this project is less the model than the evidence around it. I found that my first evaluation was circular, rebuilt it, and report what the honest numbers do and do not show.

## The problem

A support team gets more messages than humans can read. Auto-replying to everything is risky: a wrong answer to someone whose account was hacked, or who was charged twice, is worse than a slow answer. This project asks which incoming tweets a system can handle with a grounded draft, which must go to a person, and how to *prove* where that line is.

## What I tried

Keyword rules, TF-IDF + logistic regression, and sentence embeddings (MiniLM) + logistic regression, each scored against a trivial baseline. My first evaluation turned out to be circular and I rebuilt it (see "What is misleading about my headline number"). On top of that: a confidence threshold with a risk-coverage table, an escalation rule layer, retrieval over ~21k resolved cases, a 50-row audit of my labels, and a deploy bundle.

## How it works

```
tweet -> embed (all-MiniLM-L6-v2) -> intent classifier (logistic regression, 8 intents)
                                  -> retrieve top-5 similar resolved cases (cosine, ~21k brand-reply pairs)
                                  -> draft reply = a real past brand reply to the closest case (extractive, no LLM key needed)
                                  -> escalate if a risk rule fires OR classifier confidence < threshold; always return a reason
```

Intents: playback_bug, account_access, billing_subscription, library_playlist, device_platform, ads_complaint, catalog_availability, other_feedback.
Data: public Kaggle "Customer Support on Twitter", SpotifyCares slice (21,033 usable tweet/reply pairs).

## Results (test split, n=137, 95% bootstrap confidence intervals)

| system | accuracy | macro-F1 | accuracy where no keyword rule fires (n=50) |
|---|---|---|---|
| trivial (majority class) | 13.1% [8-20] | 0.03 | 8.0% |
| keyword rules | 62.0% [53-71] | 0.58 | 32.0% |
| TF-IDF + logistic regression | 62.0% [53-70] | 0.57 | 38.0% |
| **hybrid (MiniLM + logistic regression)** | **73.7% [66-81]** | **0.71 [0.62-0.78]** | **62.0%** |

- The hybrid is 11.7 points above TF-IDF, but the intervals overlap, so I say "likely better", not "proven" at this sample size. Against my 50-row reference set the direction is the same (hybrid 72%, TF-IDF 56%, keyword rules 62%).
- The result I trust most: where **no keyword rule fires** (66% of all tweets), the embedding model holds 62% while keyword rules and TF-IDF fall to 32% and 38%.
- **Confidence threshold** (tuned on a separate 91-row dev split, reported on test): at 0.75 the system auto-handles 43.1% of messages at 88.1% intent accuracy; at 0.5 it handles 58.4% at 85.0%. Everything else is escalated.
- Strongest classes: billing_subscription F1 0.95, ads_complaint 0.95, account_access 0.81. Weakest: playback_bug 0.50, catalog_availability 0.56, library_playlist 0.61, other_feedback 0.62.

## What is misleading about my headline number

1. **My first golden set was circular.** It was built from rows where keyword rules and a nearest-neighbour check agreed, so the keyword baseline scored **100%** on it, TF-IDF and the hybrid **94.2%**. On the rebuilt set, with labels independent of the rules, they score 62.0%, 62.0% and 73.7%. Those old numbers measured label circularity, not model quality. The old harness and golden set stay in the repo only as a cautionary artifact and are invalid.
2. **Labels are not human gold.** The 228 golden labels come from an LLM labeller. I checked them against a 50-row reference set: three independent LLM labelers, and I labelled 25 rows blind (the 15 they disputed and a 10-row spot-check on rows they agreed on; I matched the consensus 10/10). The other 25 reference rows are unanimous LLM consensus, not human judgement. The pipeline's labels agree with this reference 80.0% of the time (Cohen's kappa 0.76), and on the 15 disputed rows my label matched the pipeline labeller on only 5 (versus 9 and 14 for the other two). Two of my 25 blind labels were discussed with an AI assistant before I finalised them. A 10-row spot-check cannot rule out errors all labelers share.
3. **Small samples.** n=137 gives about +/-7 points on accuracy and roughly 17 rows per class. Only slice A (n=50, random draw) is production-like; slices B and C were sampled to cover rare intents and risk words.
4. **"Accuracy of auto-handled" is intent accuracy, not reply quality.** I did not measure whether drafts are good (see limits).
5. **Escalation numbers are inflated by sampling.** There are only 21 positives. Rule-only recall on the production-like slice is 33% on 6 positives.
6. **About 8% of test tweets are bare follow-ups** whose real issue lives in the parent thread. A single-tweet classifier cannot resolve those reliably.

## Known limitations and what I would do next

- **Escalation is the weakest part.** At the default threshold: precision 20.3%, recall 57.1% (9 of 21 risky messages missed); at the tuned 0.75, recall 61.9% (8 missed). Most escalations are low-confidence routing, not real risk. Raising the threshold to 0.9 reaches 76.2% recall but auto-handles only 23.4%. Next: label ~200 fresh risk-relevant messages, train a dedicated risk model, and evaluate on those new positives instead of tuning on the current 21.
- **Reply quality is unmeasured.** Drafts are extractive: a real brand reply to a *different* customer, which can carry that case's details. The LLM-judge stage with human agreement was skipped for time. Next: judge 60 drafts, rate 30 myself, report agreement; then try generation grounded on retrieved cases.
- **The drafts rarely say "DM us", but the brand usually does.** 66.5% of historical account_access and 74.7% of billing_subscription replies are DM requests, yet only 1.5% of drafts are, because the drafter prefers a non-DM neighbour. For those intents a draft may answer a different sub-problem than the typical brand action.
- **Training labels are weak.** They come from keyword rules plus seed nearest-neighbours, and rules fire on only 34% of tweets. Next: label ~400 random training rows (LLM plus audit) and retrain.
- **Retrieval is checked only by a proxy** (precision@5 = 40.6% against keyword-hinted pool intents).

## Failure analysis

Largest confusions on test (true -> predicted: count): device_platform -> other_feedback 5; device_platform -> playback_bug 4; playback_bug -> account_access 3; playback_bug -> library_playlist 2; catalog_availability -> other_feedback 2; other_feedback -> library_playlist 2. Full list: `eval/results/errors_hybrid.csv` (36 rows), `errors_escalation.csv`.

Five failure modes. These are **hypotheses drawn from the counts above**; the misclassified rows are in `eval/results/errors_hybrid.csv` and I have not yet verified each one with verbatim examples.

1. **Device problems read as other or playback.** device_platform recall is 0.52 (21 rows): 5 went to other_feedback and 4 to playback_bug. Hypothesis: device and OS mentions are weak signals in short tweets, and device faults often show up as playback symptoms.
2. **playback_bug is the weakest class (F1 0.50, 14 rows).** 3 went to account_access and 2 to library_playlist. Hypothesis: keyword rules rarely fire on playback wording, so its training labels are thin, and its symptoms overlap with logout and library complaints.
3. **catalog_availability (F1 0.56, 9 rows).** 2 went to other_feedback. Hypothesis: "song is missing" tweets are phrased as requests or praise, and there are few examples.
4. **other_feedback is a catch-all with fuzzy borders** (2 confused with library_playlist), and about 8% of rows are bare follow-ups with no context.
5. **Missed escalations.** 8 to 9 of 21 risky messages were missed, and rule-only recall on the production-like slice is 33% (6 positives). Hypothesis: risky phrasings fall outside the keyword list.

## Run it

```
python -m venv .venv && .venv\Scripts\activate          # Python 3.11
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
# put the Kaggle file at data/raw/twcs.csv (free account), then:
python scripts/prepare_data.py          # filter brand, build pairs, train classifier
python scripts/pipeline.py              # sample, index, label batches, evaluation; writes reports/STATUS.md
streamlit run app.py
```

`pipeline.py` stops where it needs a labeller or a human and says exactly what to do next. Results land in `eval/results/headline_v2.md`. Raw tweets are not in this repo. I ran this path end to end on my machine; a clean-clone run has not been verified yet.

## Repo map

`src/` core logic · `scripts/` pipeline, labelling batches, audit, deploy bundle, preflight · `eval/harness_v2.py` the evaluation (the old `eval/harness.py` and `baselines/` are legacy v1, kept only as the circular example) · `data/golden/` golden set v2, audit files (redacted tweets) · `DECISION_LOG.md` 22 decisions with reasons · `reports/` audit provenance and status.
`docs/` runbook and the instruction files I gave the AI agents, kept for transparency.

## Data note

Public tweets from the Kaggle dataset. Handles are replaced by @user and links by [link]; first names in agent greetings are scrubbed heuristically and some may be missed. The live demo ships a sample of only 800 pairs. Some retrieved precedents contain placeholder tokens such as `id::93__credit_card__::`: these come from the original dataset's own anonymisation, not from my pipeline. In the demo's precedent list, `unlabeled` means no keyword rule fired on that tweet; retrieval itself does not use those labels. Not for redistribution.

## How this was built

I built this with AI assistants: Claude in chat for design and review, an IDE agent for the initial scaffold and for running the pipeline, and LLM labelers for the golden set (disclosed above). I chose the project and brand, ran the pipeline end to end, labelled 25 audit rows blind, reviewed every result, spotted and had fixed a privacy flaw in the demo (customer first names appearing in draft replies), and deployed it. <Edit anything here that is not accurate.> Every number here is copied from `eval/results/headline_v2.md`, produced by the committed pipeline.
