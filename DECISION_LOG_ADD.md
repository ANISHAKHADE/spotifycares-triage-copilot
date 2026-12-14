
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
