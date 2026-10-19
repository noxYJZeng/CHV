# Group 1 results: Actor training with existing writers (2026-10-19)

Design: `chv/ACTOR_PLAN.md` (fixed 2026-10-17, before any second-round result). 4 conditions × seeds
17 / 29 / 43, 100 updates each, final Actor = update 100. Evaluation uses all 6,125 questions of the 7 Search-R1 test
panels with greedy decoding. Analysis: `chv/scripts/actor_analysis.py`. Raw files: `results/actor/`.
No setting was changed after results were seen.

## 1. Final Actors (macro EM / macro F1, mean turns)

| Condition | s17 | s29 | s43 | Seed mean EM / F1 |
|---|---|---|---|---|
| pi_0 (no training) | 21.4 / 29.1 (2.01) | | | |
| grpo | 34.3 / 42.0 (2.87) | 30.0 / 37.4 (2.00) | 30.3 / 37.9 (2.00) | 31.5 / 39.1 |
| frozen_sft | 29.8 / 37.1 (2.00) | 29.5 / 36.8 (2.00) | 34.4 / 41.5 (3.10) | 31.2 / 38.4 |
| frozen_chv | 30.3 / 37.6 (2.00) | 30.4 / 38.0 (2.00) | 32.0 / 40.1 (2.64) | 30.9 / 38.6 |
| seed_sync | 33.5 / 41.1 (2.78) | 30.1 / 37.4 (2.00) | 30.2 / 37.8 (2.01) | 31.3 / 38.8 |

## 2. Preregistered comparisons (seed-mean macro EM; paired bootstrap over questions within sets, B = 10,000)

| Comparison | EM diff | 95% CI | 90% CI | Per seed (17 / 29 / 43) | Verdict |
|---|---|---|---|---|---|
| **frozen_chv - frozen_sft** (main) | **-0.30** | [-0.83, 0.21] | [-0.75, 0.13] | +0.47 / +0.96 / -2.34 | **inconclusive** |
| frozen_sft - grpo | -0.32 | [-0.85, 0.20] | [-0.76, 0.12] | -4.49 / -0.51 / +4.04 | inconclusive |
| seed_sync - grpo | -0.28 | [-0.73, 0.17] | [-0.67, 0.10] | -0.79 / +0.11 / -0.17 | practical equivalence |
| frozen_chv - seed_sync | -0.34 | [-0.80, 0.12] | [-0.72, 0.03] | -3.23 / +0.33 / +1.87 | inconclusive |

- Main comparison: the 90% CI lies inside ±1, but the s43 difference (-2.34) is outside ±2. So
  equivalence is not met, and no difference is found either.
- F1 (co-reported):
  - frozen_chv - frozen_sft: +0.12 [-0.41, 0.65]; per seed +0.59 / +1.16 / -1.39. This meets the
    equivalence wording, but F1 is not the primary metric.
  - frozen_sft - grpo: -0.67 [-1.21, -0.13]; per-seed signs are mixed, so this is not a difference.
- The question bootstrap ignores training-seed variance. The per-seed differences span up to 8.5
  points, so seed variance dominates. With 3 seeds this is stated, not modelled.

## 3. Mechanism: multi-search mode (descriptive)
- Exactly one seed per condition learned to search more than once:

  | Condition | Multi-search seed | Mean turns |
  |---|---|---|
  | grpo | s17 | 2.87 |
  | seed_sync | s17 | 2.78 |
  | frozen_chv | s43 | 2.64 |
  | frozen_sft | s43 | 3.10 |

  These 4 runs average 33.6 EM. The other 8 runs stayed at about 2.0 turns and average 30.1 EM,
  ranging from 29.5 to 30.4.
- Among runs at the same search mode, the conditions differ by under 1 EM point.
- The large per-seed differences in Section 2 come from which run entered the multi-search mode. They
  are not attributable to a condition.
- Writer HA next to the main per-seed difference:

  | Seed | CHV HA − SFT HA (audit) | Actor EM difference |
  |---|---|---|
  | s17 | −0.020 | +0.47 |
  | s29 | −0.021 | +0.96 |
  | s43 | −0.007 | −2.34 |

  No relation is claimed.

Learning curves (macro EM / mean turns, first 200 questions per panel; Bamboogle 125):

| Run | u25 | u50 | u75 |
|---|---|---|---|
| grpo s17 / s29 / s43 | 26.6/2.43, 26.3/2.00, 27.0/2.00 | 28.4/2.67, 26.7/2.00, 27.9/2.00 | 30.5/2.67, 27.4/2.00, 26.8/2.00 |
| frozen_sft | 26.3/2.00, 25.9/2.00, 26.8/2.97 | 28.0/2.00, 26.9/2.00, 32.2/2.95 | 28.4/2.00, 27.3/2.00, 32.4/3.21 |
| frozen_chv | 27.0/2.00, 26.7/2.00, 26.7/2.00 | 26.6/2.00, 28.4/2.00, 27.7/2.19 | 29.8/3.01, 27.9/2.00, 27.6/2.26 |
| seed_sync | 26.2/2.14, 26.5/2.01, 26.6/2.01 | 26.7/2.62, 26.1/2.00, 27.2/2.06 | 28.8/2.44, 28.7/2.00, 27.5/2.00 |

## 4. Cost (from `log.jsonl` and sacct; 1 H200 per job)

| Run | Env steps | Actor tokens | Writer tokens | Train h | Job GPU-h |
|---|---|---|---|---|---|
| grpo s17 / s29 / s43 | 125,276 / 102,492 / 102,646 | 2.09M / 1.58M / 1.63M | 0 | 5.26 / 2.90 / 7.59 | 6.44 / 3.25 / 8.72 |
| frozen_sft | 102,471 / 102,580 / 145,095 | 1.64M / 1.58M / 2.44M | 1.91M / 1.91M / 1.97M | 3.66 / 3.65 / 14.84 | 4.43 / 4.15 / 17.98 |
| frozen_chv | 113,135 / 102,958 / 109,056 | 1.85M / 1.58M / 1.77M | 1.93M / 1.92M / 1.85M | 4.79 / 3.65 / 4.66 | 5.32 / 4.27 / 5.39 |
| seed_sync | 115,449 / 103,279 / 105,766 | 1.91M / 1.61M / 1.70M | 1.91M / 1.91M / 1.93M | 5.38 / 3.77 / 4.13 | 6.29 / 4.43 / 4.82 |

- The total over all jobs is 75.5 GPU-h, including jobs that timed out or were cancelled.
- Writer conditions add about 1.9M writer tokens per run. Multi-search runs need 10–40% more env
  steps.
- Hours for grpo s43 and frozen_sft s43 are inflated by slow hardware (see disclosures).

## Disclosures
- grpo s17 OOMed at update 22. It resumed from the update-20 checkpoint with exact micro-batch gradient
  accumulation, which is numerically equivalent. Updates 0–19 ran on the pre-fix code.
- grpo s43 and frozen_sft s43 timed out on node atl1-1-03-017-16-0, at 330–1000 s per update vs a
  normal 130–250 s, and resumed from checkpoints 70 and 30.
- frozen_sft s43 was slow again on atl1-1-03-018-2-0, where the GPU was thermally throttled (SM 360 MHz,
  86°C). It was cancelled and resumed from checkpoint 40 on another node. Updates 40–43 were rerun, and
  log lines past a checkpoint are dropped on resume.
- An H100 smoke test failed: the retriever index needs a 32 GB temporary allocation. All Actor runs used
  H200.
