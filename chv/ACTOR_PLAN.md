# Second round: Actor training and later-turn states (fixed 2026-10-17, before any second-round result)

The Stage-1 audit (`AUDIT_RESULTS.md`) is final and is not reanalysed. It answered whether the CHV writer
raises HA under a frozen model. This round asks three new questions:

1. Does a writer's HA predict the task gain after RL + skill-conditioned distillation of the Actor?
2. Does experience act differently before the first search and after retrieval results were seen?
3. Once the training bank covers real multi-turn states, does training the writer directly help?

Groups 1 and 2 come first. Group 3 starts only after the Group-2 banks exist.

## Data (`chv/splits_v2.py`, `splits_v2.json` sha256 792efe1a...)
- All question ids from earlier banks, source episodes and warm-start annotations, plus the first 4,000 ids
  of the v1 train pool, are removed (4,628 ids).
- The remainder is split per data source (seed 2026): `v2_dev` 600, `v2_confirm` 1,200, `v2_writer_train`
  2,000, `v2_reserve` 1,000. The other 159,267 questions form the Actor training pool.
- v1 dev/audit are not reused. Actor evaluation uses the fixed Search-R1 test panels (`test_panels.json`,
  7 test sets, ≤1,000 questions each, fixed before Stage 1, never used so far).

## Group 1: Actor training with existing checkpoints
Conditions (one shared trainer, `chv/stage2/trainer.py`):

| Condition | Writer for distillation | Purpose |
|---|---|---|
| `grpo` | none | Task-reward baseline |
| `frozen_sft` | pi_0 (adapter off), frozen | Distillation from the original experience generator |
| `frozen_chv` | CHV writer `writer_chv_s{seed}/update_100`, frozen | Does the negative HA result show up in the Actor? |
| `seed_sync` | current Actor (synchronous SEED) | Writer updated together with the Actor |

- Seeds: 17 / 29 / 43, paired across conditions. For a given seed every condition sees the same question
  sequence and rollout seeds. `frozen_chv` seed s uses CHV writer seed s.
- Shared recipe: init pi_0 + LoRA r 32; 100 updates × 64 questions × 8 episodes; lr 1e-5; PPO clip 0.2;
  KL 0.001; OPD coefficient 0.01 and gate beta 5 in all three writer conditions; temperature 1.0; no
  environment-step cap.
- Cost reporting: environment steps, Actor and writer generated tokens (from `log.jsonl`), and GPU-hours
  (from sacct).
- Before any run, a throughput pilot (`chv/ice/stage2_pilot.sbatch`) measures cost. Pilot runs are
  discarded, and only their timing is used. Scheduling may change after the pilot, but the recipe above
  does not.

Evaluation (no checkpoint selection):
- Final Actor = update 100, greedy decoding, all panel questions.
- Primary metric: macro EM over the 7 test sets. Co-reported: macro F1 and per-dataset EM/F1.
- Learning curve: updates 25 / 50 / 75 on the first 200 questions of each panel, plus training-batch
  EM/F1 from `log.jsonl`. Descriptive only.
- pi_0 without training is evaluated as a reference.

Comparisons (difference of seed-mean macro EM):
- Main: `frozen_chv - frozen_sft`.
- Secondary: `frozen_sft - grpo`, `seed_sync - grpo`, `frozen_chv - seed_sync`.
- Uncertainty: paired bootstrap over questions within datasets (B = 10,000). The three per-seed
  differences are always reported next to it.
- Decision wording:
  - Practical equivalence: the 90% CI lies inside ±1 EM point, and every per-seed difference lies
    inside ±2 points.
  - A difference: the 95% CI excludes 0, and all three seeds have the same sign.
  - Otherwise: inconclusive.
  - The question bootstrap ignores training-seed variance. With 3 seeds, seed-level uncertainty is
    stated, not modelled.
- HA as mechanism: writer audit HA (SFT 0.521; CHV 0.501 / 0.501 / 0.514) is shown next to each Actor's
  gain. With 3 writers this is descriptive, with no correlation claim.

## Group 2: state layers
Cause of the turn-0 concentration (checked on existing data):
- pi_0 searches once and then answers in ~94% of episodes. Audit source episodes: 281/300 had one
  search, 4/300 two; 285/300 had at least two turns.
- The v1 fork rule takes only non-final search turns, so the decision after the first retrieval (where
  pi_0 usually answers) was never a candidate.
- So both reasons hold: the policy rarely searches twice, and the fork rule excludes post-retrieval
  answer decisions.

New fork rule: a fork may be any non-terminal decision state, whatever the action taken there. Siblings
there can be answers or searches. Layers:

| Layer | State | Expected availability under pi_0 |
|---|---|---|
| L0 | before the first search | all questions |
| L1 | one retrieval result seen | ~95% |
| L2+ | two or more results seen | ~3%; recorded, not forced |

- One state per question. Questions are assigned to a layer before rollout (balanced by data source).
- If the assigned layer is unavailable after 4 episodes, the question is recorded as unavailable and not
  re-assigned. L2+ may draw from `v2_reserve`.
- NQ and HotpotQA are reported separately.
- Existing writers (SFT, CHV s17 / s29 / s43, 8B) are scored on `v2_dev` first. `v2_confirm` is opened
  once, with a design fixed in a follow-up section of this file before it is opened.

## Group 3: CHV-A / CHV-B (after Group 2)
- Training banks come from `v2_writer_train` with the new fork rule, both data sources and later layers.
- CHV-A input: source episode. CHV-B input: source episode + target's current history. Nothing else
  differs: same data, init, covariance reward, budget.
- 2 variants × 3 seeds = 6 writer runs. Each is then used in `frozen_chv`-style Actor training (6 runs).
- The design details are fixed here before the first Group-3 run.
