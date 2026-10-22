# CF step 1a results (chv/CF_PLAN.md, Amendment 2)

Run: job 6411403, H200 (atl1-1-03-017-30-0), elapsed 0:26:41 (h:mm:ss, sacct), 2026-10-20. The first submission 6404071 was
OOM-killed on host memory (96G) while loading the retriever, before writing any file; it was resubmitted
once with 192G (commit ee56fde), with no code or design change. Code at commit 433a6e5 (the chunked faiss
load in that commit applies only to GPUs < 100 GB and was not used on this H200).

Raw outputs: `results/cf_1a/` (the phase `.jsonl` files are kept locally and on ICE, not in git;
`report.json`, `decision.json` and `unavailable_*.json` are committed).

## Integrity

- 300 questions (NQ / HotpotQA questions 6-155 of `cf_actor_dev`), 0 overlap with the smoke questions.
- Per policy: 300 L0 + 300 L1 states; 0 L1 states unavailable for either policy.
- Type forcing failed in 10 of 14,400 repetitions for pi_0 (0.07%, all at L0) and 0 of 14,400 for
  grpo_s29.

## Primary cell pi_0 | L1 | NQ+HotpotQA (F1; frozen rule)

| Quantity | Value |
|---|---|
| States / decisive | 300 / 39 |
| Labels over all states: search / answer / near-tie | 8.7% / 4.3% / 87.0% |
| Contrast sufficient (>= 30 decisive, each label >= 10% of them) | yes (39; answer = 13/39) |
| Decisive states whose shuffled text differs | 30.8% (12 / 39) |
| **Selection gain** | **+0.026 [+0.010, +0.044]** gate passed |
| **Guidance gain, correct - shuffled** | **-0.013 [-0.059, +0.029]** gate not passed |
| correct - none (reported, not gated) | -0.001 [-0.069, +0.064] |
| correct - shuffled, shuffled-differs subset (auxiliary) | -0.039 [-0.146, +0.049], n = 12 |
| Next action matches the A-half label: none / correct / shuffled | 0.33 / 0.45 / 0.44 |

Decision: `proceed_to_1b = false`. The selection gate passed and the guidance gate did not. 1b does not
start; the next step is for the user to decide.

EM, same cell: selection +0.021 [+0.005, +0.039]; correct - shuffled -0.022 [-0.071, +0.022];
correct - none -0.026 [-0.093, +0.042].

Diagnostics (no decision attached): split-half correlation of D 0.70; sign agreement on decisive
states 0.79; mean D +0.031; non-cross-fitted oracle +0.044.

## Secondary cells (F1; mean [95% CI])

| Cell | N / dec | labels S / A / T | shuf. differs | selection | correct - shuffled | correct - none |
|---|---|---|---|---|---|---|
| pi0 L1 NQ | 150 / 19 | .11/.02/.87 | .32 | +0.031 [+0.009, +0.058] | -0.021 [-0.102, +0.050] | -0.007 [-0.101, +0.074] |
| pi0 L1 HotpotQA | 150 / 20 | .07/.07/.87 | .30 | +0.021 [-0.003, +0.047] | -0.005 [-0.051, +0.038] | +0.004 [-0.094, +0.108] |
| pi0 L0 all | 300 / 132 | .40/.04/.56 | .12 | +0.021 [+0.007, +0.036] | +0.053 [+0.022, +0.085] | +0.063 [+0.035, +0.092] |
| pi0 L0 NQ | 150 / 78 | .47/.05/.48 | .13 | +0.025 [+0.006, +0.046] | +0.055 [+0.019, +0.094] | +0.059 [+0.026, +0.092] |
| pi0 L0 HotpotQA | 150 / 54 | .33/.03/.64 | .11 | +0.017 [-0.001, +0.037] | +0.049 [-0.005, +0.107] | +0.070 [+0.019, +0.123] |
| pi0 L0+L1 all | 600 / 171 | .24/.04/.71 | .16 | +0.023 [+0.013, +0.034] | +0.038 [+0.012, +0.065] | +0.048 [+0.022, +0.075] |
| grpo_s29 L1 all | 300 / 33 | .08/.03/.89 | .48 | +0.040 [+0.022, +0.060] | +0.018 [-0.014, +0.054] | +0.040 [-0.016, +0.100] |
| grpo_s29 L0 all | 300 / 153 | .46/.05/.49 | .17 | +0.015 [+0.004, +0.028] | +0.015 [+0.002, +0.029] | -0.027 [-0.044, -0.011] |
| grpo_s29 L0+L1 all | 600 / 186 | .27/.04/.69 | .23 | +0.028 [+0.017, +0.039] | +0.015 [+0.004, +0.028] | -0.015 [-0.031, +0.001] |

Every (policy, layer, source) cell, the EM tables, behaviour shift and diagnostics are in
`results/cf_1a/report.json`.

## What this does and does not show

- The frozen rule gives "do not proceed to 1b". This is not changed below.
- Selection gain is positive in the primary cell: choosing the action type by the A half and evaluating
  on the independent B half beats natural behaviour by +0.026 F1. So the type labels carry
  state-dependent value at L1.
- No return gain was detected from delivering that label as answer-free guidance at pi_0 L1: correct - shuffled and
  correct - none are both near 0, with wide CIs (39 decisive states). The behaviour data are consistent
  with this: correct and shuffled guidance raise the matched share by about the same amount (0.45 vs
  0.44, from 0.33 under no guidance), so pi_0 at L1 does not follow the state-specific content of the
  guidance more than a random text.
- **Pooling check for the original primary cell (pi0 L0+L1).** The numbers below are what the frozen
  code computes, and how they depend on the weights:

  | Quantity | States used (L0 / L1) | Pooled as frozen (each counted state equal) | L0 and L1 weighted equally |
  |---|---|---|---|
  | Selection gain | 300 / 300 (all states; non-decisive count as 0) | +0.023 [+0.014, +0.034] | +0.023 (same, equal counts) |
  | correct - shuffled | 132 / 39 (decisive states only) | +0.038 [+0.013, +0.064] | +0.020 [-0.008, +0.047] |
  | correct - none | 132 / 39 (decisive states only) | +0.048 [+0.024, +0.076] | +0.031 [-0.006, +0.067] |

  - The plan defines the guidance gain "on decisive states" and pools the cell. The code was frozen with
    the plan (commit ead86de) and averages over all decisive states, so L0 has weight 132/171 = 77%.
  - The plan text did not state the weights. So "the original primary cell would have passed both
    gates" holds only under decisive-state weighting. With L0 and L1 weighted equally, the guidance
    gate would not pass. The claim is withdrawn; the original cell's result depends on an unstated
    weighting choice.
  - Amendment 2 was fixed before the formal run, and this decision stands either way.
  - The smoke test (0 / 7 answer labels at pi_0 L0) was too small to call L0 near-degenerate. In the
    formal data pi_0 L0 has 4% answer labels, and 12% of its decisive states have a different shuffled
    text.
- At L0, correct - shuffled partly reflects harmful shuffled guidance: telling the policy to answer
  closed-book at the start is costly. For grpo_s29 L0, correct - shuffled is positive but
  correct - none is negative (-0.027 [-0.044, -0.011]), so there the guidance helps only relative to a
  harmful control. For pi_0 L0, correct - none is positive (+0.063 [+0.035, +0.092]).
- The secondary cells are many and not corrected for multiplicity. Following the plan, a result that
  holds only in secondary cells is reported, and the next step is decided with the user.
- The guidance result does not show that pi_0 cannot use guidance, or that language guidance fails in
  general: the CIs are wide (39 decisive states).

## Next step (user decision, 2026-10-20)

1b is paused. The pi_0 L0 signal (correct - none +0.063, correct - shuffled +0.053; secondary cells)
is checked once on new questions with a fixed analysis: step 1a-L0 in CF_PLAN.md.
