# Stage 1 corrected-bank replication (plan fixed 2026-10-30, before any writer is trained)

## Why

The preregistered Stage-1 writers (CHV and likelihood-gain, seeds 17/29/43) were trained on a HotpotQA-only
training bank: they finished on 2026-10-13 01:11, and the corrected `banks/train.jsonl` (640 states, 320 NQ +
320 HotpotQA, as the proposal specifies) was rebuilt at 15:07 the same day. The old bank is kept as
`banks/train_hotpotqa_only.jsonl`. The audit and dev banks and the warm start pi_0 were not affected. Half of
the audit states are NQ, a type the trained writers never saw. This replication trains the six writers as the
proposal specifies and repeats the primary analysis.

## Status of the result

- The preregistered audit result (AUDIT_RESULTS.md, Delta_HA -0.016 [-0.0346, -0.0001], evidence of harm) stays
  the confirmatory Stage-1 result and is reported unchanged.
- This replication is exploratory. Its audit evaluation is the **second use of the audit bank**: the audit
  labels were seen on 2026-10-15. Nothing in training reads the audit bank; configuration, scripts and the
  decision rule are those of the original audit and are not changed after seeing any result of this run.
- The decision rule (`chv.ha.decide`) is applied and reported as the "replication decision".

## Training (chv/ice/train_writer.sbatch, TAG=_fixbank; chv/ice/submit_stage1_rep.sh)

- Bank `banks/train.jsonl`, episodes `banks/train_episodes.jsonl`; hashes in `runs/writer_*_fixbank/inputs.sha256`
  (a resumed job refuses to continue if they changed).
- Everything else as the original writers (TrainConfig defaults, recorded in each run's config.json): 100
  updates, 64 sources x 32 targets per update, 4 skills per source, 4 targets per skill, LoRA r16/alpha32,
  lr 2e-5, KL 0.01, gate beta 5, F1 returns, seeds 17/29/43; reward modes chv and likelihood.
- Final checkpoint update_100 only; no checkpoint selection.
- Engineering failures are fixed and resumed (resume from ckpt); no rerun because of a result.
- Cost: about 3.4 GPU-h per CHV writer and 1.2 per likelihood writer (original runs), about 14 GPU-h; two jobs at
  a time.

## Evaluation (chv/ice/stage1_rep_eval.sbatch, after all six writers succeeded; runs once)

For dev (128 states) and then audit (300 states), unchanged from `chv/ice/audit_final.sbatch` Sec. 1:
SFT writer and the six new writers, one greedy skill per paired source; frozen pi_0 scorer, query/answer span;
reliability flag from the split-half report; primary Delta_HA (CHV - SFT) with F1 returns, 10,000-draw paired
bootstrap (seed 0) and decision; secondary CHV vs each likelihood-gain seed; EM sensitivity; on audit, the
outcome check. Check: the SFT audit skills must equal those of the original audit (same model, greedy).

## Reporting

Both results next to each other (original / corrected bank), per seed, with the deviation explained.
Neither the original nor this result is dropped. The kNN and report diagnostics of the original audit are not
repeated.

## Code differences from the original training (checked before submission)

`chv/writer_trainer.py`, `chv/reward.py`, `chv/scorer.py` and `chv/scripts/train_writer.py` are unchanged since the
audit commit 0f83838. Changes elsewhere on the writer path: `policy_vllm.py` (one LoRA id per adapter path,
e6430ad; train_writer passes its own id per sync, so sampling is the same) and additive functions in `fork.py`,
`search_episode.py` and `writer_prompt.py` (masking, X1). TrainConfig fields added later (`target_reward` "cov",
`min_gap` 0) default to the original behaviour.
