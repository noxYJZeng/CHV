# CF Amendment 5 results: supervision at the L0 decision position (fit check, seed 17)

Code frozen at commit c8246e6. Outputs are in `results/cf_5/`: analysis.json, evaluations, probability files, run
logs, dp_fit_final and dp_teacher.

| Job | Content | Elapsed (h:mm:ss, sacct) |
|---|---|---|
| 6493114 | distill_correct, then label (each followed by its evaluation) | 3:45:36 |
| 6493115 | distill_fixed (followed by its evaluation) | 4:37:56 |
| 6493116 | probabilities and analysis | 0:08:59 |

All three jobs completed with no resubmission. All 3 runs reached 30/30 updates.

## Teacher (frozen pi_0 + guidance, decision position; answer-tag share)

| Teacher | answer states (93) | search states (749) |
|---|---|---|
| distill_correct (label guidance) | 0.807 (median 0.852; 87% > 0.5) | 0.0075 |
| distill_fixed (search guidance) | 0.0077 | 0.0075 |

## Training-state fit (frozen rule `channel_established`)

| Arm | answer-state share, final | search-state share, final | F1 | F2 | F3 | S1 | S2 | S3 | **channel_established** |
|---|---|---|---|---|---|---|---|---|---|
| distill_correct | 0.536 (>= 0.403) | 0.041 | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | **true** |
| label | 0.518 (>= 0.5) | 0.035 | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | **true** |
| distill_fixed | 0.007 | 0.007 | - | - | - | ✔ | ✔ | ✔ | (reference) |

Answer-state share on the training states, every 3 updates (the value before that update), then the final
value:

| Arm | 0 | 3 | 6 | 9 | 12 | 15 | 18 | 21 | 24 | 27 | final |
|---|---|---|---|---|---|---|---|---|---|---|---|
| distill_correct, answer | .056 | .120 | .246 | .377 | .361 | .383 | .386 | .382 | .437 | .445 | .536 |
| distill_correct, search | .050 | .085 | .116 | .131 | .100 | .101 | .091 | .065 | .062 | .037 | .041 |
| label, answer | .056 | .119 | .111 | .191 | .308 | .405 | .384 | .550 | .451 | .476 | .518 |
| label, search | .050 | .090 | .061 | .066 | .084 | .102 | .076 | .109 | .052 | .042 | .035 |
| distill_fixed, both | .056 | .012 | .005 | .008 | .007 | .007 | .007 | .008 | .007 | .007 | .007 |

Training dynamics:

| Arm | valid u0 / min | turns u0 / max | train EM first 2 -> last 2 | KL, last | \|grad D\| / \|grad GRPO\|, median (range) |
|---|---|---|---|---|---|
| distill_correct | .989 / .970 | 1.98 / 2.00 | .212 -> .302 | 0.028 | 7.1 (2.3-38) |
| label | .989 / .963 | 1.98 / 2.00 | .204 -> .281 | 0.022 | 10.9 (2.6-52) |
| distill_fixed | .989 / .988 | 1.98 / 2.22 | .228 -> .358 | 0.067 | 0.20 (0.03-20) |

In the two answering arms the decision-position term dominates the gradient (beta = 1.0 was fixed in advance).

## Held-out (1,000 cf_l0_confirm L0 states, no guidance; one seed, bootstrap over states)

Levels:

| Policy | match answer (47) | match search (371) | match decisive | search share near-tie | F1 answer | F1 search | F1 decisive | F1 near-tie | EM decisive | dev EM | dev F1 | dev turns |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pi_0 | .053 | .953 | .852 | .961 | .290 | .651 | .611 | .121 | .454 | 25.7 | 35.0 | 2.01 |
| grpo s17 (1b) | .000 | .999 | .887 | 1.000 | .443 | .756 | .721 | .200 | .581 | 33.8 | 43.2 | 2.00 |
| cond s17 (4c) | .000 | .999 | .887 | 1.000 | .469 | .752 | .720 | .200 | .582 | 33.5 | 43.0 | 2.04 |
| fixed s17 (4c) | .000 | 1.000 | .887 | 1.000 | .457 | .751 | .718 | .211 | .578 | 34.3 | 43.5 | 2.50 |
| distill_fixed | .008 | .991 | .881 | .994 | .448 | .757 | .723 | .195 | .584 | 32.2 | 41.5 | 2.21 |
| **distill_correct** | **.271** | .934 | .860 | .895 | .448 | .700 | .672 | .146 | .525 | 29.0 | 37.8 | 1.96 |
| **label** | **.316** | .943 | .873 | .893 | .445 | .690 | .662 | .142 | .514 | 27.7 | 36.9 | 1.94 |

Comparisons (diff [95% CI]):

| Comparison | match answer | match search | F1 answer | F1 decisive | F1 near-tie | EM decisive | dev EM (points) | dev F1 (points) |
|---|---|---|---|---|---|---|---|---|
| distill_correct - distill_fixed | **+.263 [+.178, +.354]** | -.057 [-.074, -.042] | +.000 [-.065, +.065] | -.051 [-.071, -.031] | -.049 [-.061, -.037] | -.059 [-.082, -.036] | -3.20 [-4.50, -1.90] | -3.63 [-4.87, -2.38] |
| label - distill_fixed | +.309 [+.218, +.404] | -.048 [-.064, -.034] | -.002 [-.071, +.066] | -.060 [-.082, -.040] | -.053 [-.067, -.040] | -.070 [-.094, -.046] | -4.50 [-5.85, -3.15] | -4.56 [-5.87, -3.27] |
| distill_correct - label | -.045 [-.088, -.008] | -.009 [-.016, -.002] | +.003 [-.039, +.040] | +.010 [-.002, +.021] | +.004 [-.002, +.011] | +.011 [-.001, +.023] | +1.30 [+0.50, +2.10] | +0.93 [+0.17, +1.68] |
| distill_correct - grpo | +.271 [+.186, +.362] | -.065 [-.082, -.049] | +.005 [-.065, +.071] | -.049 [-.073, -.027] | -.054 [-.070, -.039] | -.056 [-.082, -.030] | -4.75 [-6.15, -3.35] | -5.33 [-6.71, -3.94] |
| distill_fixed - grpo | +.008 [+.000, +.019] | -.008 [-.011, -.004] | +.005 [-.036, +.045] | +.002 [-.014, +.017] | -.005 [-.015, +.004] | +.003 [-.014, +.019] | -1.55 [-2.65, -0.45] | -1.69 [-2.78, -0.60] |
| label - grpo | +.316 [+.226, +.412] | -.056 [-.072, -.041] | +.003 [-.063, +.068] | -.059 [-.083, -.035] | -.059 [-.075, -.043] | -.067 [-.094, -.040] | -6.05 [-7.55, -4.60] | -6.26 [-7.68, -4.85] |
| distill_correct - cond s17 (4c) | +.271 [+.186, +.362] | -.065 [-.082, -.050] | -.021 [-.101, +.055] | -.048 [-.072, -.025] | -.053 [-.068, -.039] | -.056 [-.083, -.031] | -4.50 [-5.95, -3.05] | -5.19 [-6.52, -3.80] |
| distill_correct - pi_0 | +.218 [+.136, +.306] | -.019 [-.034, -.005] | +.158 [+.095, +.225] | +.061 [+.044, +.078] | +.025 [+.016, +.035] | +.071 [+.052, +.092] | +3.30 [+2.15, +4.50] | +2.79 [+1.65, +3.96] |

## No-guidance decision-token probability (held-out; L0 prompt + "<")

| Policy | answer share, answer states | answer share, search states | answer share, near-tie | log-odds answer / search / near-tie |
|---|---|---|---|---|
| pi_0 | .042 | .046 | .035 | -3.51 / -3.34 / -3.61 |
| grpo s17 | .000 | .000 | .000 | -11.36 / -10.83 / -11.26 |
| cond s17 (4c) | .000 | .000 | .000 | -13.15 / -12.56 / -13.03 |
| distill_fixed | .007 | .007 | .006 | -5.16 / -5.04 / -5.20 |
| distill_correct | .278 | .064 | .108 | -1.60 / -3.96 / -3.59 |
| label | .294 | .057 | .108 | -1.52 / -4.30 / -3.66 |

| Comparison, log-odds | answer states | search states | near-tie |
|---|---|---|---|
| distill_correct - distill_fixed | +3.56 [+2.98, +4.16] | +1.08 [+0.90, +1.25] | +1.62 [+1.45, +1.79] |
| label - distill_fixed | +3.64 [+3.05, +4.26] | +0.74 [+0.54, +0.94] | +1.55 [+1.37, +1.73] |
| distill_correct - label | -0.08 [-0.24, +0.08] | +0.34 [+0.28, +0.41] | +0.07 [+0.02, +0.13] |
| distill_correct - pi_0 | +1.91 [+1.35, +2.48] | -0.62 [-0.79, -0.45] | +0.02 [-0.14, +0.19] |

## Adapter record

| Policy | adapter (runs/...) | id at eval | id in the probability engine | sha256 (first 16) |
|---|---|---|---|---|
| distill_correct | cf5_distill_correct_s17/final/actor | 1000000 | 1000000 | 3674bd94d6deca29 |
| distill_fixed | cf5_distill_fixed_s17/final/actor | 1000000 | 1000001 | 86691ff61e757e5c |
| label | cf5_label_s17/final/actor | 1000000 | 1000002 | 8f393595b9e98082 |
| grpo s17 / cond s17 / fixed s17 | references, as in CF_4C_RESULTS.md | | | 3f2664463aab1b75 / d41e063419d96659 / b75941964e33372c |

## What this does and does not show

- **Shows (training-state fit):**
  - With the correct label guidance as teacher (and with direct label supervision), the optimisation channel at
    the decision position works.
  - The answer-tag share on the answer-labelled training states rises from 0.06 to 0.52-0.54, while it stays low
    on the search-labelled states (0.04).
  - distill_fixed keeps both at the teacher's 0.007.
- **Reported, one seed (not gated):**
  - The changed action choice carries over to held-out states. Answer-state match is +0.26 vs distill_fixed, and
    the log-odds gain is larger on answer states (+3.6) than on search states (+1.1).
  - The change is not fully state-specific: near-tie states and search states also answer more (near-tie search
    share 0.99 -> 0.90).
  - **Return did not improve.**
    - F1 on the answer-labelled held-out states is unchanged (+0.000 [-0.065, +0.065]).
    - F1 / EM fall on search and near-tie states.
    - Dev EM is -3.2 points vs distill_fixed and -4.8 vs grpo.
  - distill_fixed itself is -1.6 dev EM vs grpo.
- **Not shown:**
  - any generalisation or task gain: training-set fit only shows that the channel works;
  - seed robustness: one seed only, with bootstrap over states;
  - why the extra answers did not raise F1 on answer states, although 4a found that answering is better there for
    the grpo Actors.
- Under Amendment 5, an established channel would allow the next step: swapping the label guidance for
  writer-generated skills. That step is not started; it is the user's decision. No writer training.
