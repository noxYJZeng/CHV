# CF Amendment 7 results: cost-sensitive router with the frozen grpo_s17 executor

Code frozen at commit b6480dd. Job 6510939, 0:41:56 (sacct), completed, no resubmission. Outputs in `results/cf_7/`.
New pools (splits_cf_7.json): cf_route_train 2000, cf_route_calib 1000, cf_route_confirm 2000.

## Frozen decision

- positive_gain_established = **False**: no net gain was shown (point estimate <= 0).
- Under the frozen rule: end the L0 search/answer branch.
- The calibration step found no tau with gain > 0, so the frozen router is always-search; the confirmation gain is
  exactly 0 (degenerate interval [0, 0]).

## Router training (cf_route_train, 2000 states)

- D > 0 share 0.1135, D < 0 share 0.5075; D = 0 share 0.379.
- Weighted share of |D| mass on answer-better states: 0.093; constant-predictor weighted log-loss 0.3104.
- Chosen: layer L14, lambda 1.0 (largest value in the grid). OOF gain at tau 0.5: -0.0003.

| layer \ lambda | 1e-4 | 1e-3 | 1e-2 | 1e-1 | 1 |
|---|---|---|---|---|---|
| L14 | 0.7621 | 0.4940 | 0.3255 | 0.2687 | 0.2674 |
| L21 | 0.8501 | 0.5233 | 0.3436 | 0.2812 | 0.2713 |
| L28 | 0.9282 | 0.5655 | 0.3497 | 0.2795 | 0.2712 |

## Calibration (cf_route_calib, 1000 states)

| tau | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 | 0.35 | 0.4 | 0.45 | 0.5 | 0.55 | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gain | -0.1931 | -0.0765 | -0.0326 | -0.0164 | -0.0121 | -0.0078 | -0.0058 | -0.0011 | -0.0003 | -0.0010 | -0.0018 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

Chosen tau: None (always-search). tau 0.5: -0.0010 [-0.0042, +0.0017], answer share 0.004.
Router sha256: f221d03329aac1c83094186e897a2b7f7ebe94e6a4925a8e84fa783b8dee6991

## Dev check (Amendment 6 held-out sample, opened data, weighted)

| router | gain (F1) | answer share |
|---|---|---|
| router | +0.0000 [+0.0000, +0.0000] | 0.000 |
| tau_0.5 | +0.0003 [-0.0002, +0.0013] | 0.005 |
| label | +0.0140 [+0.0088, +0.0191] | 0.047 |
| always_answer | -0.3079 [-0.3423, -0.2748] | 1.000 |

## Confirmation (cf_route_confirm, 2000 new questions), F1

| router | gain vs always-search | answer share |
|---|---|---|
| frozen router | +0.0000 [+0.0000, +0.0000] | 0.000 |
| tau 0.5 | -0.0004 [-0.0011, +0.0000] | 0.003 |
| always-answer | -0.2961 [-0.3153, -0.2768] | 1.000 |
| split-half outcome-label reference (scored on last 3 reps) | +0.0197 [+0.0142, +0.0255] | 0.087 |
| frozen router on the same half | +0.0000 [+0.0000, +0.0000] | 0.000 |

Levels: always-search 0.4358, router 0.4358, always-answer 0.1397. Turns: always-search 2.023, router 2.023. By source: hotpotqa +0.0000 [+0.0000, +0.0000], nq +0.0000 [+0.0000, +0.0000]

## Confirmation (cf_route_confirm, 2000 new questions), EM

| router | gain vs always-search | answer share |
|---|---|---|
| frozen router | +0.0000 [+0.0000, +0.0000] | 0.000 |
| tau 0.5 | -0.0004 [-0.0012, +0.0000] | 0.003 |
| always-answer | -0.2457 [-0.2650, -0.2263] | 1.000 |
| split-half outcome-label reference (scored on last 3 reps) | +0.0175 [+0.0123, +0.0232] | 0.041 |
| frozen router on the same half | +0.0000 [+0.0000, +0.0000] | 0.000 |

Levels: always-search 0.3446, router 0.3446, always-answer 0.0989. Turns: always-search 2.023, router 2.023. By source: hotpotqa +0.0000 [+0.0000, +0.0000], nq +0.0000 [+0.0000, +0.0000]

type_ok: {"cf_route_train": {"answer": 11997, "search": 12000}, "cf_route_calib": {"answer": 5997, "search": 6000}, "cf_route_confirm": {"answer": 11995, "search": 12000}}

Executor: runs/cf1b_grpo_s17/final/actor, LoRA id 1000000, sha256 3f2664463aab1b75 (matches 1b / A6).

## Scope

- Precise meaning: with this frozen executor, these features, a linear head, this loss and this data budget, no
  deployable positive-gain selection rule was found. The frozen router is the same policy as always-search, so
  the gain is exactly 0. [0, 0] reflects that identity, not that every other selection method equals the baseline.
- CV log-loss improved over a constant predictor (0.267 vs 0.310) without becoming a positive-gain choice.
- lambda at the grid edge is a limitation. It does not overturn the frozen stopping decision.
- The branch is closed (CF_PLAN.md, "Closure of the L0 search/answer branch").

- One executor seed; CIs over questions only.
- Direct-supervision baseline with a linear head on frozen executor features; not a writer contribution.
- Only this head, these features (layers 14/21/28 at the decision position) and this loss were tested.
- The outcome-label reference shows selection room (+0.020 F1 on new questions), but it uses outcome labels.
