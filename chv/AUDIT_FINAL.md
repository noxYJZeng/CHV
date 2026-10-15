# Final audit evaluation: frozen configuration (2026-10-15)

The audit bank is opened once, by `chv/ice/audit_final.sbatch`. Nothing below may be tuned on audit
results. Primary analysis and diagnostics are reported separately. The job refuses to start if its output
directory already exists and verifies every code file against `chv/AUDIT_MANIFEST.sha256` before running;
input data checksums are written to `eval/audit_final/inputs.sha256`.

## Code version
The git commit that adds this file and `chv/AUDIT_MANIFEST.sha256` (recorded in the report and in
`logs/pipeline_jobs.txt`). The ICE copy has no git metadata; the manifest check ties it to that commit.

## 1. Preregistered primary analysis (Stage-1 preregistration + Amendment 1)
- Bank: `banks/audit.jsonl` (300 states, K = 8, R = 16, plus 16 independent outcome continuations per
  sibling); sources: `banks/audit_sources.jsonl`.
- Writers: SFT warm start (`models/qwen3-1.7b-chv-sft`, no adapter); CHV and likelihood-gain writers,
  seeds 17 / 29 / 43, checkpoint `update_100` (trained on the hotpotqa-only training bank that existed
  at the time; see "Known deviations"). One greedy skill per paired source episode.
- Scorer: the frozen pi_0; Delta on the query/answer span.
- Returns: token F1 (Amendment 1). HA, Delta_HA = mean over seeds of HA(CHV_s) - HA(SFT).
- Uncertainty: 10,000 paired bootstrap draws stratified by data source with continuation-column
  resampling (`chv.ha.bootstrap_delta_ha`, seed 0).
- Reliability for "practical equivalence": audit F1 split-half agreement >= 0.8 and coverage >= 0.5
  (`coverage_report`, halves of 8); the flag is computed by the job, not chosen.
- Decision: `chv.ha.decide` (supported / practical equivalence / evidence of harm / inconclusive).
- Secondary baseline: CHV vs each likelihood-gain seed (reported, no decision rule).
- Sensitivity only: the same primary comparison with exact-match returns (the pre-amendment definition).
- Outcome check: each writer's top-Delta sibling, its return on the independent outcome continuations
  (F1 and EM), all 300 states included; paired difference vs SFT.

## 2. kNN selection diagnostic
Exactly `chv/DIAG_KNN_PLAN.md`: library `eval/knn/library.jsonl` and training labels
`eval/knn/train_deltas.jsonl` from the dev run (training data only), action check on the outcome bank.
Its stopping rule is applied to this result.

## 3. Report diagnostics (no decision rule; exploratory confirmation)
8B writer conditions (strong, noexp_greedy, state_noexp, state_exp), strong_shuffled (within data
source), fixed_generic, no skill, and the label-leaking controls (ctrl_best / ctrl_worst / ctrl_answer /
ctrl_shuffled). Paired Delta_HA for the dev comparisons, span (main) and all-token (supplementary);
state_exp vs state_noexp also without the union of states where either state-conditioned skill names the
gold answer; outcome check of each condition vs no skill.

## Known deviations, disclosed
- The writers were trained on a training bank that contained only hotpotqa (a prefix bug in the bank
  limit, fixed afterwards); audit, dev and the warm start are unaffected.
- The preregistered "answer-masked episode" diagnostic was not implemented.
- 296 / 300 audit states are at turn 0: conclusions concern the first search decision.
- Dev was used for many exploratory decisions; only audit numbers are confirmatory.
