# Audit provenance (paste into README / report)
- Reference set: 50 rows. Three independent LLM labelers (A = pipeline agent, B = second pass, C = fresh chat). 35 rows were unanimous; 15 were disputed and I labelled those BLIND (no labels shown).
- On the 15 disputed rows my label matched A on 5, B on 9, C on 14, and none of them on 0.
- Spot-check: I labelled 10 unanimous rows blind and matched the LLM consensus on 10/10 (intent), 10/10 (escalate). That is the estimate of errors the labelers share (n is small).
- Agreement with the reference set: pipeline labels (A) 80%, B 88%, C 98%.
- Limit: on unanimous rows not in the spot-check the reference is LLM consensus, not a human judgement.
