# Diagnostic plan: state-conditioned skill selection (fixed 2026-10-14, before any selector result)

This is a diagnostic outside the Stage-1 preregistration. It is the last small test of the current
route; it does not change the preregistered CHV-vs-SFT audit analysis.

## Question
Can a selector that sees only decision-time information (question text and earlier steps; skill
identity) obtain part of the label-assisted per-state selection gain, beyond the best static policy?

Scope note: 632/640 train, 127/128 dev and 296/300 audit fork states are at turn 0, so the visible
state is essentially the question. Conclusions are limited to this initial-state distribution.

## Fixed candidate library (per data source, written from training data only)
16 skills per data source plus `none` (no skill):
- 6 from the 8B writer (Qwen3-8B, greedy) on 6 seeded training source episodes of that type
- 6 from the 1.7B SFT writer (greedy) on 6 other seeded training source episodes of that type
- 4 from the 8B no-experience prompt (task type only): 4 samples at T=1 (one request, seed 1)
Every state of a type is scored with the same library.

## Labels
- Selector inputs and baselines use labels from the stratified training bank only
  (`banks/train.jsonl`, K=4, R=16, F1 returns).
- Per (skill, state) label: state HA (pairwise sign agreement of Delta with G); `none` is 0.5 by
  definition (all Delta tied), so HA measures whether a prompt changes the ranking, not success.
- Delta: span scope (query/answer tokens), frozen pi_0 scorer, as in the main analysis.

## Selectors and baselines (all choose from the same library incl. `none`)
1. `none` (never load).
2. `random` (expected value over the library, incl. `none`).
3. `best_fixed`: per data source, the library skill with the highest mean training HA, always used.
4. `knn_select` (SkillApt-E-style extension to choosing among skills): question+history text ->
   lowercase whitespace unigrams+bigrams -> signed SHA-256 hashing into 256 dims -> L2 norm; for each
   skill, p = (0.5 + sum_j w_j y_j) / (1 + sum_j w_j) over the 5 most similar training states
   (w = max(0, cos)), y = that skill's training HA; choose argmax p; ties and p <= 0.5 -> `none`.
5. `knn_load_best`: SkillApt-faithful LOAD/ABSTAIN of the `best_fixed` skill with the same estimator.
6. `oracle_state` (upper bound, not deployable): choose per evaluation state with half A of its own
   continuations, evaluate with half B.

## Metrics on an evaluation bank
- Primary: mean state HA of the chosen skill over states with an unequal-return pair.
- Action check: return of the top-Delta sibling (ties averaged) under independent continuations
  (dev: half B of the continuations, with HA then computed on half A; audit: the outcome bank).
- Paired differences `knn_select - best_fixed` (main), `knn_select - none`, `knn_load_best - best_fixed`,
  with bootstrap 95% CIs stratified by data source; fractions of states improved / tied / worse.

## Stages
- Dev (exploration; already used for several method decisions): run everything, report.
- Audit (final, not yet opened): only after the user confirms, with this plan unchanged. Opening the
  audit bank for this diagnostic should be done together with the frozen preregistered CHV-vs-SFT
  audit analysis so the audit set is used once.

## Stopping rule (applied on audit)
- Continue the selector direction only if `knn_select - best_fixed` has a 95% CI above 0 on HA AND
  the top-Delta action return under independent outcomes also improves (95% CI above 0).
- If there is no clear advantage, stop training extensions of the current configuration and report:
  "label-assisted selection headroom exists, but the tested selector did not turn it into a
  generalizable gain under the current representation, selector and budget".
- If intervals stay wide, stop by budget and report the result as uncertain.
