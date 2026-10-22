# CF step 1b results (chv/CF_PLAN.md, Step 1b / Amendment 3)

Jobs (all COMPLETED, no resubmission):

| Job | Content | Elapsed (h:mm, sacct) |
|---|---|---|
| prep 6422318 | labels, pi_0 eval, lambda* | 0:51 |
| cond 6422319 | 3 seeds | 6:45 |
| fixed 6422320 | 3 seeds | 7:52 |
| grpo 6422321 | 3 seeds | 4:30 |
| gated 6422322 | 3 seeds | 5:26 |

Code at commit f66089e. ICE was unreachable from here for about 36 h while the jobs ran (VPN), so they
were not monitored live. All 12 runs reached 30/30 updates, and all 13 evaluation files exist.

Outputs:
- `results/cf_1b/` (committed: analysis.json, lambda.json, labels_1b.json, the 13 evaluation JSONs);
- training runs at `runs/cf1b_<arm>_s<seed>` on ICE.

## Preparation

- `cf_1b_train`: 1000 NQ + 1000 HotpotQA.
  - 842 decisive, of which 93 are answer-labelled.
  - Type forcing failed in 34 / 24,000 repetitions.
- lambda* (frozen rule, pilot seed 5, 3 rounds, 12,291 guided tokens):

| Quantity | Value |
|---|---|
| median \|A_ep\| | 0.540 |
| median \|clip(l_guided - l_plain)\| | 8.2e-5 |
| tokens with \|delta\| > 1 | 1.5% |
| **lambda\*** | **1640** |

## The signed arms collapsed in training

| Arm | train EM, updates 1-5 -> 26-30 | turns, last 5 | env steps | mean pg_loss |
|---|---|---|---|---|
| grpo (3 seeds) | 0.24-0.29 -> 0.33-0.38 | 2.0-2.6 | 30.9k-33.6k | 0.01 |
| gated | 0.24-0.28 -> 0.34-0.36 | 2.0-2.9 | 30.9k-36.2k | 0.01 |
| fixed | 0.23-0.26 -> 0.00-0.04 | 4.0 (the cap) | 47.7k-49.7k | 2.1-2.4 |
| cond | 0.23-0.26 -> 0.02-0.10 | 3.8-4.0 | 41.2k-48.5k | 2.4-3.0 |

On the held-out L0 states, the trained fixed and cond Actors almost never produce a valid action:
- next action is search: fixed 0.3%, cond 1.6% of near-tie states;
- match with the label: about 0-1.5%.

Dev EM is 0.3% (fixed) and 3.2% (cond), against 33.2% (grpo) and 25.7% (pi_0).

- **Cause (verified):** the calibration rule divides by the median |clip(delta)|. Most guided tokens are
  practically identical with and without guidance, so that median is 8e-5 and lambda* = 1640.
  - Tokens with a non-negligible delta then get advantages of up to +-1640, against |A_ep| of about 0.5.
  - The signed term dominates every update; with gradient clipping at 1.0 it sets the update
    direction.
  - The policy is driven off the valid-action format.
- This is a failure of the frozen lambda rule. It is not evidence about whether training retains
  guided behaviour.
- The rule's stop condition (lambda* not finite and positive) did not catch it.

## Frozen decision

Primary comparison: cond - fixed, match rate on the 47 answer-labelled held-out states.

| Quantity | Value |
|---|---|
| Primary diff | +0.002 [+0.000, +0.005] |
| Per-seed diffs | 0.000 / +0.003 / +0.003 |
| cond - fixed, match on all 418 decisive states | +0.011 |

- Gates: CI lower bound > 0 not met; 3/3 seeds positive not met; decisive-state match positive met.
- **expand_to_writer_trial = false.**
- Both arms are collapsed policies, so this comparison does not measure the intended mechanism.

## Reported, not gated

Held-out levels (seed means; pi_0 once):

| Arm | match, decisive | match, answer | match, search | F1, decisive | F1, answer | F1, near-tie | EM, decisive |
|---|---|---|---|---|---|---|---|
| pi_0 | 0.852 | 0.053 | 0.953 | 0.611 | 0.290 | 0.121 | 0.454 |
| grpo | 0.887 | 0.000 | 0.999 | 0.734 | 0.455 | 0.202 | 0.594 |
| gated | 0.887 | 0.000 | 0.999 | 0.731 | 0.456 | 0.216 | 0.591 |
| fixed | 0.003 | 0.001 | 0.003 | 0.008 | 0.004 | 0.002 | 0.006 |
| cond | 0.014 | 0.003 | 0.015 | 0.084 | 0.086 | 0.026 | 0.060 |

Comparisons (diff [95% CI]):

| Comparison | match, answer | F1, decisive | dev EM (points) | dev F1 (points) |
|---|---|---|---|---|
| gated - grpo | +0.000 | -0.003 [-0.013, +0.007] | +0.85 [+0.13, +1.57] | +0.66 [-0.04, +1.38] |
| grpo - pi0 | -0.053 [-0.077, -0.032] | +0.124 [+0.100, +0.147] | +7.50 [+6.17, +8.85] | +7.74 |
| gated - pi0 | -0.053 | +0.121 | +8.35 [+6.93, +9.77] | +8.40 |
| cond - grpo | +0.003 | -0.650 | -30.05 | -38.35 |
| fixed - grpo | +0.001 | -0.727 | -32.93 | -42.46 |
| cond - gated | +0.003 | -0.647 | -30.90 | -39.01 |

Observations, within scope:
- grpo and gated both converge to always searching at L0. Their match on answer-labelled states drops from
  pi_0's 5.3% to 0.0%.
  - With the Group-1 gated loss at 0.01, the answer guidance on the 93 answer-labelled training
    questions is not retained in 30 updates.
  - The gated arm's L0 action-type choice on the held-out states is identical to grpo's.
- gated - grpo dev EM is +0.85 [+0.13, +1.57]. This is a single reported comparison among many and not
  gated. The L0 action type is identical in the two arms, so the difference is not explained by the L0
  type choice. It is not excluded that query content or later decisions explain it.
- Training-time compute is not matched across arms: the collapsed signed arms took ~45k env steps,
  grpo ~32k. The label rollouts (2,000 x 12 type-forced episodes) are an extra one-time cost.

## What this does and does not show

- **Shows:**
  - the frozen lambda* rule yields an unusable scale for the signed term;
  - the gated version with lambda = 0.01 did not retain answer-guided behaviour at L0 in 30 updates. The
    cause is not established.
- **Does not show:**
  - whether conditional guidance can be retained by training at a working scale: the main arm never
    trained at a working scale;
  - any task-performance effect of guidance.
- No new run is started. Whether to repair the signed-term scale, and how, is the user's decision. A
  repair would be a new, separately frozen experiment, not a re-reading of this one.

## Follow-up (user decision, 2026-10-22)

Repair the scale, then a controlled small experiment: Amendment 4 in CF_PLAN.md (4a label recheck with the
trained grpo Actors, 4b bounded signed term lambda = 0.1 stability pilot, 4c only after both). The gated
coefficient is not raised for now. This record stays as it is.
