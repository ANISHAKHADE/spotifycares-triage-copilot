## Evaluation v2 (sentence-transformers (all-MiniLM-L6-v2))

Golden v2: **228** rows, labels from an independent labeller (not the keyword rules). Split: dev 91 (threshold tuning only) / test 137 (all numbers below). Slices: {'B_strat': 98, 'A_random': 90, 'C_risk': 40}. Ambiguous (needs thread context): 21.

**Label quality:** reference set of 50 rows (three independent LLM labelers, with 25 rows labelled blind by me (the disputed ones plus a spot-check) and 25 unanimous LLM-consensus rows; see reports/audit_provenance.md). The pipeline's independent labels agree with it 80.0% (Cohen kappa 0.76). Treat that as the noise ceiling for every number below.

Accuracy against MY labels on those rows: hybrid 72.0%, tfidf_lr 56.0%, keyword_lf 62.0%.

### Intent classification (test split, 95% bootstrap CI)

| system | accuracy | macro-F1 | acc: a keyword rule fires | acc: no rule fires | acc: slice A (production-like) |
|---|---|---|---|---|---|
| trivial | 13.1% [0.08-0.20] | 0.03 [0.02-0.04] | 16.1% (n=87) | 8.0% (n=50) | 10.0% (n=50) |
| keyword_lf | 62.0% [0.53-0.71] | 0.58 [0.49-0.65] | 79.3% (n=87) | 32.0% (n=50) | 50.0% (n=50) |
| tfidf_lr | 62.0% [0.53-0.70] | 0.57 [0.49-0.65] | 75.9% (n=87) | 38.0% (n=50) | 56.0% (n=50) |
| hybrid | 73.7% [0.66-0.81] | 0.71 [0.62-0.78] | 80.5% (n=87) | 62.0% (n=50) | 72.0% (n=50) |

`keyword_lf` is the function that produced the training labels, so it is a ceiling-style baseline, not an independent competitor.

### The misleading number: legacy golden v1 (labels derived from the keyword rules)

| system | v1 accuracy | v1 macro-F1 | v2 test accuracy |
|---|---|---|---|
| keyword_lf | 100.0% | 1.00 | 62.0% |
| tfidf_lr | 94.2% | 0.94 | 62.0% |
| hybrid | 94.2% | 0.94 | 73.7% |

Same systems, same brand. The gap between the columns is label circularity, not model quality.

### Escalation (test split, default threshold 0.55; rule flags OR confidence below threshold)

| system | precision | recall | positives (n) | auto-handled | accuracy of auto-handled | escalations missed |
|---|---|---|---|---|---|---|
| trivial | n/a | 0.0% | 21 | 100.0% | 13.1% | 21 |
| keyword_lf | 19.4% | 61.9% | 21 | 51.1% | 77.1% | 8 |
| tfidf_lr | 16.0% | 61.9% | 21 | 40.9% | 78.6% | 8 |
| hybrid | 20.3% | 57.1% | 21 | 56.9% | 85.9% | 9 |

Rule-only recall on the production-like slice A: 33.3% on just **6** positives. Slices B/C were sampled with risk words, so recall there is inflated.

### Risk-coverage for `hybrid` (threshold tuned on dev -> **0.75**)

| threshold | auto-handled | accuracy of auto-handled | esc. recall | missed |
|---|---|---|---|---|
| 0.3 | 71.5% | 77.6% | 57.1% | 9 |
| 0.4 | 65.7% | 78.9% | 57.1% | 9 |
| 0.5 | 58.4% | 85.0% | 57.1% | 9 |
| 0.6 | 53.3% | 87.7% | 57.1% | 9 |
| 0.7 | 47.4% | 89.2% | 57.1% | 9 |
| 0.8 | 35.8% | 89.8% | 71.4% | 6 |
| 0.9 | 23.4% | 87.5% | 76.2% | 5 |

At the tuned threshold 0.75: auto-handles 43.1% of test messages at 88.1% intent accuracy.

### Retrieval / draft diagnostics (hybrid, test)

- precision@5 vs gold intent: 40.6% (proxy: pool intents are keyword hints, 'unlabeled' never matches)
- drafts that are just a 'DM us' redirect: 1.5% overall; by gold intent: account_access 0.0%, billing_subscription 6.1%, playback_bug 0.0%, device_platform 0.0%

### Reply quality (LLM judge, 1-5)

_No judge scores yet: `python scripts/llm_batch.py export-judge` -> paste batches -> `import-judge`. Items are in judge_items.csv._

### Per-class report: hybrid (test)
```
                      precision    recall  f1-score   support

      account_access       0.79      0.83      0.81        18
       ads_complaint       0.91      1.00      0.95        10
billing_subscription       0.97      0.94      0.95        33
catalog_availability       0.56      0.56      0.56         9
     device_platform       0.85      0.52      0.65        21
    library_playlist       0.54      0.70      0.61        10
      other_feedback       0.58      0.68      0.62        22
        playback_bug       0.50      0.50      0.50        14

            accuracy                           0.74       137
           macro avg       0.71      0.72      0.71       137
        weighted avg       0.75      0.74      0.74       137
```

Top confusions (true -> predicted: count): device_platform->other_feedback: 5; device_platform->playback_bug: 4; playback_bug->account_access: 3; playback_bug->library_playlist: 2; catalog_availability->other_feedback: 2; other_feedback->library_playlist: 2. Full list: errors_hybrid.csv (36 rows), errors_escalation.csv (73 rows).

### Facts for 'What is misleading about my headline number?'

- 66.0% of all 21033 brand-reply pairs trigger no keyword rule, so models trained on keyword-labelled rows are untested there unless you read the 'no rule fires' column.
- Test n=137: a 95% CI on accuracy is about +/-7%; per-class F1 on ~17 rows per class is noisier still.
- Slices B and C are not production-like (sampled for coverage); slice A is, but is small (n=50).
- 8.0% of test rows are flagged ambiguous (a follow-up tweet whose issue lives in the parent thread); no single-tweet classifier can get those right reliably.
- Labels come from LLM labelers checked against a 50-row reference set (see 'Label quality' and reports/audit_provenance.md for how much of it is human); that agreement is the noise ceiling.
- Historical brand replies that are DM requests (all pairs, by keyword-hinted intent): account_access 66.5%, billing_subscription 74.7%, playback_bug 14.3%, device_platform 20.4%, other_feedback 7.7%. For the high-DM intents the 'precedent' is often just 'DM us your email'; the draft prefers a non-DM neighbour when one exists, which can mean borrowing a reply to a different sub-problem. Judge 'fit' scores are the check.