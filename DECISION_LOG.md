# Decision log

Non-obvious calls. Numbered so the report can cite them.

**D-01 — SpotifyCares, not AppleSupport or AmazonHelp.**  
Amazon is the tutorial default. Apple has volume but many “resolutions” are DM redirects, which give retrieval nothing to ground on. Spotify more often ships the fix in-thread (restart/Bluetooth/reinstall/content article), has 4–6 turn threads, and a wider intent mix. Volume is irrelevant once we only keep ~2k pairs.

**D-02 — Hybrid MiniLM + logistic regression, not an LLM classifier.**  
The assignment rewards proof, not a wrapper. Frozen local embeddings + LR trains in seconds, yields calibrated `predict_proba` for the escalation floor, and costs zero tokens at inference. LLM classification is reserved as a *baseline* if a key exists, not as the system.

**D-03 — NumPy cosine, not Chroma.**  
At 1–2k vectors a vector DB is ceremony. Same embedding as the classifier, so one encode serves both heads.

**D-04 — Extractive RAG is the default draft; LLM is a swappable skin.**  
Historical replies already are the brand voice. Using the nearest non-DM precedent as the draft (a) works offline, (b) is a faithful upper bound for “grounded in how this brand resolved it”, (c) saves the entire eval budget. LLM rewrite is `--llm` / env key only.

**D-05 — Escalation is a rule, not a model.**  
“The LLM decided” is not auditable. Keywords + takeover/billing/legal detectors + confidence floor. The golden `should_escalate` flag is the same policy, so eval is not circular with a second neural head.

**D-06 — Weak-supervision loop instead of 224 serial hand clicks.**  
Author work is concentrated where it changes quality: taxonomy, seed exemplars, labeling functions, conflict policy. A row enters the golden set only if LF vote and seed-kNN agree (or a high-precision LF stands alone). Train uses a larger weak set, **held out from golden tweet_ids**. That is how labelling stays honest *and* cheap.

**D-07 — Eight intents, praise folded into `other_feedback`.**  
A dedicated praise class is a free accuracy point and hides failure modes. Ads, catalog, library, and Connect are separate because they need different retrieval neighborhoods.

**D-08 — Balanced golden set (28/class).**  
The live queue is imbalanced. A natural sample would grade us on playback/other. Stratifying puts equal pressure on account/billing — the classes that matter for escalation. Headline accuracy is therefore *optimistic on rare classes and pessimistic vs production mix*. See the misleading-number section.

**D-09 — DM redirects stay in the index with a 0.03 cosine penalty, not a hard drop.**  
Account/billing genuinely continue in DMs. Dropping them blinds those intents. Penalising them lets playback retrieve an in-thread fix when one exists.

**D-10 — ASCII-ratio English filter, not langdetect.**  
Deterministic, free, good enough. Residual mix-language tweets are rare and usually still retrievable.

**D-11 — Local faithfulness/relevancy overlap as the default judge; two-prompt LLM judge optional.**  
Ragas-style LLM judges double-charge the same API and still need a human agreement check. Token-overlap vs retrieved replies is inspectable. If a key is present, strict vs lenient prompts estimate judge variance without a second human.

**D-12 — Do not commit `twcs.csv`.**  
X’s terms restrict bulk public redistribution. The repo ships redacted golden rows only.

**D-13 — Train on weak labels, evaluate on the agreed golden slice.**  
Evaluating on the same LF labels used for training would report LF self-consistency, not system quality.

**D-14 — `can't skip` is allowed to vote billing.**  
On this brand, “can’t skip” after a Premium purchase is a billing failure, not a playback bug. Playback LFs require buffer/crash/skip-loop language. Documented because it is a known confusion pair.

**D-15: Golden v1 retired; golden v2 sampled blind to the keyword rules.**
v1 rows were chosen where regex rules and seed-kNN agreed, so the keyword baseline scored 100% and escalation labels were produced by the runtime rule itself (1 positive in 224). v2 samples without looking at agreement and keeps v1 only as a cautionary comparison row.

**D-16: Three slices (A random / B per-intent / C risk-word) instead of one balanced set.**
Only slice A is production-like, but it has almost no rare-class or escalation positives. B and C add coverage, C adds escalation positives and near-miss negatives. Every table can say which slice it is about.

**D-17: Independent LLM labeller + 50-row blind human audit, not 224 hand labels.**
The labeller never sees keyword-rule output. Agreement between the labeller and my own labels on 50 rows is reported as the noise ceiling for every metric. LLM-as-labeller means a zero-shot LLM classifier cannot be an honest baseline here (it would agree with itself), so it is not reported as one.

**D-18: Baselines = trivial, TF-IDF+LR, keyword rules.**
TF-IDF+LR is the simple ML baseline trained on the same weak labels. Keyword rules are shown but flagged as the label source of the training data.

**D-19: Confidence threshold tuned on a dev split, reported on test; risk-coverage table instead of one number.**
0.55 was arbitrary. Dev is ~40% of golden v2, test ~60%; bootstrap CIs show how little n=~140 can claim.

**D-20: Retrieval index = every eligible pair, not a 1,800-row curated slice.**
The v1 pool was the earliest-by-id slice of keyword-selected rows (88 playback precedents). Brute-force cosine over ~20k vectors is still instant. Golden rows are excluded; the harness aborts on any train/index overlap.

**D-21: Harness refuses to run if the embedding backend silently fell back to TF-IDF.**
The saved classifier expects MiniLM vectors; a silent fallback would produce plausible-looking garbage.

**D-22: Local token-overlap "faithfulness" removed.**
The extractive draft is a retrieved reply, so overlap is ~1.0 by construction. Replaced by an LLM judge (fit, grounded) with measured agreement against my own ratings on 30 items.
