# STATUS: BLOCKED_ON_HUMAN
_generated 2026-12-14 11:31:58_

## Next action
HUMAN ACTION REQUIRED. Agent: STOP and relay this to the user verbatim:
- AUDIT (15 min): open data/golden/human_audit_template.csv, fill my_intent (one of the 8 intents) and my_escalate (TRUE/FALSE) for all 50 rows WITHOUT looking at any model output, save as data/golden/human_audit.csv (CSV UTF-8), then re-run pipeline.

(Numbers already exist: report the gates below as well.)

## Stages
| stage | state | note |
|---|---|---|
| 0 project root | OK | src/, data/, app.py, requirements.txt found |
| 0 hygiene | OK | nothing to change |
| 1 env | OK | backend=sentence-transformers (all-MiniLM-L6-v2) |
| 2 sample golden v2 | SKIP | already sampled |
| 3 retrieval index | SKIP | full pool already built, no golden overlap |
| 4 labels | OK | 228/228 labelled |
| 4b keyword-rule precision | INFO | 79.2% (n=144 where a rule fired; 84 rows had no rule fire) |
| 5 human audit | PENDING | template written, waiting for the human |
| 6 evaluation | OK | eval/results/headline_v2.md written |

## Gates (thresholds are heuristics defined in scripts/pipeline.py)
| gate | result | detail |
|---|---|---|
| hybrid beats trivial | **PASS** | hybrid macro-F1 0.71 (CI 0.62-0.78) vs trivial 0.03 |
| hybrid vs TF-IDF baseline | **PASS** | hybrid 73.7% vs tfidf 62.0% |
| accuracy where no keyword fires | **PASS** | 62.0% (weak labels are the bottleneck if low; fix = label more random training rows) |
| auto-handle quality at tuned threshold | **PASS** | thr 0.75: auto-handles 43.1% at 88.1% accuracy (targets >= 30% / 85%) |
| escalation recall | **WARN** | recall 61.9% on only 21 positives; missed 8 |
| label quality (human audit) | **PENDING** | no human audit yet: every number is unverified until it exists |
| legacy v1 vs v2 (misleading-number evidence) | **INFO** | keyword rules scored 100% on v1 golden vs 62% on v2 |

## Headline (copied from eval/results/headline_v2.md)
### Intent classification (test split, 95% bootstrap CI)

| system | accuracy | macro-F1 | acc: a keyword rule fires | acc: no rule fires | acc: slice A (production-like) |
|---|---|---|---|---|---|
| trivial | 13.1% [0.08-0.20] | 0.03 [0.02-0.04] | 16.1% (n=87) | 8.0% (n=50) | 10.0% (n=50) |
| keyword_lf | 62.0% [0.53-0.71] | 0.58 [0.49-0.65] | 79.3% (n=87) | 32.0% (n=50) | 50.0% (n=50) |
| tfidf_lr | 62.0% [0.53-0.70] | 0.57 [0.49-0.65] | 75.9% (n=87) | 38.0% (n=50) | 56.0% (n=50) |
| hybrid | 73.7% [0.66-0.81] | 0.71 [0.62-0.78] | 80.5% (n=87) | 62.0% (n=50) | 72.0% (n=50) |

`keyword_lf` is the function that produced the training labels, so it is a ceiling-style baseline, not an independent competitor.
