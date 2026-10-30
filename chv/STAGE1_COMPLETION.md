# Stage 1 completion: the two preregistered diagnostics not yet run (plan fixed 2026-10-30, before running)

The Stage-1 primary result is final and unchanged (AUDIT_RESULTS.md: Delta_HA -0.016 [-0.0346, -0.0001],
evidence of harm). The proposal also listed two Stage-1 items that were not done (AUDIT_FINAL.md "Known
deviations"). Both are run now, after the audit, as diagnostics without a decision rule. Neither can change the
primary result. The audit bank is not used.

## D1. Answer-masked source episodes (proposal Sec. 5, "Diagnostics")

Question: do the writers' HA values (and the CHV - SFT contrast) depend on the writer seeing answer strings in
its source episode?

- Bank: dev (128 states, 64 NQ / 64 HotpotQA, K = 8, R = 16, F1 returns by Amendment 1), dev sources. Dev was
  already used for exploration; these numbers are exploratory.
- Masking (`chv.writer_prompt.mask_answers`): in the source episode, every case-insensitive, word-bounded
  occurrence of a gold answer or of any answer the agent gave is replaced by `[MASKED]` in the question,
  responses, actions and returned information, longest string first. The success label is kept.
- Writers: SFT; CHV s17/29/43 and likelihood-gain s17/29/43 (update 100); same-question and trajectory reward
  s17 (update 50). One greedy skill per masked source (`write_skills --mask_answers`), 192-token cap.
- Scoring: frozen pi_0, query/answer span, masked and existing unmasked dev skills in one scoring job.
- Analyses (job `chv/ice/stage1_masked.sbatch`, 10,000-draw paired bootstrap, seed 0):
  1. masked CHV (3 seeds) - masked SFT: Delta_HA, 95% and 90% intervals, per-seed differences;
  2. the same unmasked contrast, rescored in the same job (reference: dev report Delta_HA +0.0036);
  3. masked - unmasked HA for each of the nine writers;
  4. skill statistics: parse rate, length, copied source strings and source-gold mentions (measured against the
     original episode), share of sources with at least one masked string.
- Reading fixed in advance: no decision rule. A masked - unmasked difference whose 95% interval excludes 0 is
  reported as "HA depends on answer strings in the source for this writer"; otherwise "no detectable
  dependence at n = 128". The CHV - SFT contrast under masking is reported next to the unmasked one, not as a
  replacement of the audit result.
- Cost: about 1 H100-hour (9 x 128 greedy skills, 18 x 128 x 8 scores).

## D2. Power and interval width (proposal Sec. 5 and preregistration "Calibration and uncertainty")

Question: with 300 audit states, R = 16, three seeds and the preregistered decision rule, how likely was
"supported" if the true gain were 0.08, and how wide are the intervals?

- Script `chv/scripts/power_sim.py`, job `chv/ice/stage1_power.sbatch` (CPU), seed 0, 500 simulated audits per
  scenario, 2,000 bootstrap draws each, decision by `chv.ha.decide` with reliability not met (as on the audit).
- Value model: true sibling value v = mean of all continuations in the bank state; a writer's shift is
  beta * z(v) + N(0, 1) noise per writer, state and sibling. SFT beta = 0; the three CHV seeds share beta_alt
  (alternative, calibrated to an expected HA gain of 0.08) or 0 (null), each with independent noise.
- Banks: (a) pilot, 64 states (32 NQ / 32 HotpotQA), EM returns (the pilot stores no answers, so F1 is not
  available), 32 continuations, 16-label draws without replacement; (b) dev, 128 states, F1 returns,
  16 continuations, 16-label draws with replacement.
- Output: decision frequencies, Delta_HA quantiles, 95% / 90% interval widths, under the alternative and the null.
- Limits fixed in advance: the noise model has no seed-to-seed variation in beta, no correlation between
  writers and no state-specific signal, so power is an upper-side approximation. In (b) the true value and the
  labels come from the same 16 continuations, which understates Monte Carlo noise. The comparison with the
  observed audit interval width (0.034) is a sanity check, not a fit.

## Also written up now (no new computation)

Training curves, reward (gate-return covariance), copying rates of the writer runs, and the dev results of the
same-question and trajectory reward diagnostics are summarized in STAGE1_RESULTS.md together with D1 and D2.
