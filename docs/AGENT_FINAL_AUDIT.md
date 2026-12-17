# AGENT_FINAL_AUDIT: read-only review + documentation polish, then report READY or NOT

You are a code-review agent. The project's numbers were produced by frozen code and frozen data. **Your job is to check, report and polish wording. You do NOT change logic.**

## Hard rules
1. You may edit ONLY: `README.md`, `report/REPORT.md`, `DECISION_LOG.md`, `.gitignore`. Nothing else, not even comments or docstrings in `.py` files.
2. NEVER edit or regenerate: anything in `src/`, `eval/`, `scripts/`, `config.py`, `data/`, `deploy/`, `reports/FROZEN.json`. Never run `pipeline.py`, `harness_v2.py`, training, labelling, or `make_deploy_bundle.py`. Never `git push`. Never deploy.
3. NEVER change a number, metric, label or threshold anywhere. If a number in a doc disagrees with `eval/results/headline_v2.md`, the doc is wrong: fix the doc.
4. Do not delete files. Do not claim a limitation is fixed unless you can point to code that fixes it.
5. Report problems you find in code as findings (file:line, issue, suggested fix). Do not apply them; the human decides.

## Steps
1. `python scripts/make_snapshot.py`, then read `PROJECT_SNAPSHOT.md` (the whole project in one file).
2. `python scripts/preflight.py` and read `reports/PREFLIGHT.md`. (If `reports/FROZEN.json` does not exist, STOP and tell the user to run `python scripts/preflight.py --freeze` first.)
3. Review, in this order:
   a. Do README/REPORT claims match `eval/results/headline_v2.md` and `reports/audit_provenance.md` exactly (numbers, n, wording like "likely better" vs "proven")?
   b. Does any doc oversell? (it must say drafts are extractive past replies, not generated; the judge stage was skipped; labels are LLM-labelled and audited per audit_provenance.md; escalation recall is weak on few positives.)
   c. Do any docstrings or comments in `.py` files contradict what the code does? (report only)
   d. Legacy v1 material (`eval/harness.py`, `baselines/`, old tables in `report/REPORT.md`): is it clearly marked as invalid/legacy in the README? If not, add that note to the README.
   e. Obvious bugs, unused code, risky edge cases in `src/` (report only, with file:line).
   f. README must include: live demo link (placeholder `<SPACE_URL>` is fine), repo reproduction steps, AI-assistance disclosure, and the data note (public tweets, handles redacted, greeting first names scrubbed heuristically, small demo index only).
4. Apply doc edits that are within rules 1 to 3. Re-run `python scripts/preflight.py`.
5. Write `reports/FINAL_AUDIT.md` with a findings table: severity (high/med/low), file:line, issue, suggested fix, applied (yes/no).

## Final output (exactly this shape)
AUDIT RESULT: READY_FOR_DEPLOYMENT  or  NOT_READY
PREFLIGHT: <copy the verdict line and any FAIL rows>
DOC EDITS MADE: <list>
HIGH-SEVERITY FINDINGS: <list, or none>
NOT VERIFIED: <anything you could not check>
Say READY_FOR_DEPLOYMENT only if preflight has 0 FAIL and the frozen-file check passes. WARN rows must be listed, not hidden.
