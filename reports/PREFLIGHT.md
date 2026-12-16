# PREFLIGHT: READY_FOR_DEPLOYMENT
_generated 2026-12-16 21:09:28 | 0 FAIL, 2 WARN, 23 PASS_

| result | check | detail |
|---|---|---|
| **PASS** | all .py files compile | ok |
| **PASS** | protected files unchanged since freeze | 25 files identical |
| **INFO** | unit tests (tests/) | pytest not installed; run `pip install pytest` to include them |
| **PASS** | git: no data/secrets/binaries tracked | 76 files tracked, none forbidden |
| **PASS** | git: no secrets in tracked text files | none found |
| **PASS** | bundle complete and clean | all required files, no caches/.env |
| **PASS** | bundled app is the Streamlit app (Streamlit Cloud target) | ok |
| **PASS** | requirements: streamlit + CPU torch | ok |
| **PASS** | bundle mirrors current source | config.py and src/ identical to project files |
| **PASS** | public index has no greeting first names | 0 of 800 |
| **PASS** | demo index is small | 800 pairs (public data, keep it small) |
| **PASS** | bundle size | 2.5 MB |
| **PASS** | dependency pins match (project vs deploy) | numpy 1.26.4, pandas 2.2.2, scikit-learn 1.5.1, sentence-transformers 3.0.1 |
| **PASS** | evidence: eval/results/headline_v2.md | present |
| **PASS** | evidence: data/golden/golden_v2.csv | present |
| **PASS** | evidence: data/golden/human_audit.csv | present |
| **PASS** | evidence: reports/audit_provenance.md | present |
| **WARN** | README quotes the current hybrid accuracy | looking for 73.7%: README is stale or not written yet |
| **WARN** | README links the live demo | add the Space URL |
| **PASS** | bundle loads | agent + index loaded in 0.0s |
| **PASS** | smoke 'my account got hacked and I cant l'… | escalate=True, intent=account_access, reason='policy flag: account_takeover' |
| **PASS** | smoke 'spotify keeps skipping songs on my'… | intent=playback_bug conf=0.80 escalate=False |
| **PASS** | smoke 'love my Wrapped, thanks' | intent=other_feedback conf=0.76 |
| **PASS** | smoke 'asdf qwerty' | escalate=True conf=0.43 reason='classifier confidence 0.43 < 0.55 (other_feedback)' |
| **PASS** | smoke '' | no crash, escalate=False |
| **PASS** | smoke 'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx'… | no crash, escalate=True |
