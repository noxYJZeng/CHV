## main_results

| Writer | Seeds | HA, audit (mean ± sd) | Per seed | HA, corrected bank (mean ± sd) | HA, dev (mean ± sd) |
|---|---|---|---|---|---|
| SFT | - | 0.521 | 0.521 | 0.521 | 0.490 |
| CHV | 17 / 29 / 43 | 0.505 ± 0.007 | 0.501 / 0.501 / 0.514 | 0.504 ± 0.010 | 0.494 ± 0.021 |
| Likelihood gain | 17 / 29 / 43 | 0.511 ± 0.005 | 0.514 / 0.506 / 0.515 | 0.517 ± 0.007 | 0.522 ± 0.018 |

## main_contrasts

| Contrast | Estimate | 95% CI | 90% CI | Per seed s17 / s29 / s43 | Decision |
|---|---|---|---|---|---|
| CHV - SFT, audit (preregistered) | -0.0161 | [-0.0346, -0.0001] | [-0.0318, -0.0026] | -0.020 / -0.021 / -0.007 | evidence of harm |
| CHV - SFT, audit, corrected bank | -0.0170 | [-0.0307, -0.0038] | [-0.0285, -0.0059] | -0.008 / -0.015 / -0.028 | evidence of harm |
| CHV - SFT, dev (Stage-2 gate >= 0.05) | +0.0036 | [-0.0163, +0.0246] | [-0.0130, +0.0215] | +0.004 / +0.024 / -0.017 | inconclusive |
| CHV - SFT, audit, EM returns (sensitivity) | -0.0205 | [-0.0419, +0.0005] | [-0.0385, -0.0031] | -0.024 / -0.023 / -0.014 | inconclusive |
| CHV - likelihood gain, seed 17 (secondary) | -0.0086 | [-0.0274, +0.0098] | [-0.0245, +0.0070] | - | - |
| CHV - likelihood gain, seed 29 (secondary) | -0.0006 | [-0.0237, +0.0248] | [-0.0197, +0.0209] | - | - |
| CHV - likelihood gain, seed 43 (secondary) | -0.0098 | [-0.0322, +0.0141] | [-0.0287, +0.0100] | - | - |

## ablations

| Variant | What changes vs CHV | Updates x seeds | Dev HA | Training signal (first -> last 10) | Dev HA, answer-masked sources |
|---|---|---|---|---|---|
| CHV (full) | - | 100 x 3 | 0.494 ± 0.021 | +0.0023 -> +0.0019 ; +0.0011 -> -0.0002 ; +0.0011 -> +0.0000 | 0.518 ± 0.019 |
| Same-question reward | targets from the source's own question (no transfer) | 50 x 1 | 0.505 | +0.0010 -> -0.0000 | 0.521 |
| Trajectory reward | episode-level return instead of sibling contrast | 50 x 1 | 0.500 | +0.0554 -> +0.0422 | 0.495 |
| Likelihood-gain reward | no counterfactual returns: source-action likelihood gain | 100 x 3 | 0.522 ± 0.018 | -0.0566 -> -0.0375 ; -0.0541 -> -0.0286 ; -0.0582 -> -0.0332 | 0.508 ± 0.010 |
| No writer training (SFT) | no reward at all | 0 | 0.490 | - | 0.536 |

## controls

| Control (audit, span scope) | Delta_HA [95% CI] | Reading |
|---|---|---|
| Best-sibling skill - shuffled skill | +0.083 [+0.024, +0.112] | label-leaking positive control: HA can detect a signal |
| Worst-sibling skill - shuffled skill | -0.186 [-0.230, -0.152] | label-leaking negative control |
| Answer-only skill - shuffled skill | +0.034 [+0.007, +0.059] | a skill naming the gold answer |
| Strong writer (Qwen3-8B) - SFT | +0.002 [-0.026, +0.023] | a stronger writer does not help either |
| Strong writer - its shuffled skills | +0.020 [-0.005, +0.047] | specificity of the source episode |
| Strong writer - fixed generic skill | +0.016 [-0.007, +0.041] | content vs generic advice |

## scaling

|  | Qwen3-1.7B | Qwen3-4B | Qwen3-8B |
|---|---|---|---|
| Audit states | 300 | 257 | 95 |
| Delta_HA (CHV - SFT) [95% CI] | -0.0161 [-0.0346, -0.0001] | +0.0099 [-0.0137, +0.0395] | +0.0006 [-0.0512, +0.0528] |
| Decision (preregistered rule) | evidence_of_harm | inconclusive | inconclusive (invalid, A3) |
| Audit ctrl_best - ctrl_shuffled [95% CI] | +0.083 [+0.024, +0.112] | -0.045 [-0.109, +0.010] | -0.014 [-0.073, +0.060] |
| GPU-hours (all jobs) | 40.1 | 29.9 | 43.9 |
| Audit siblings: search / answer / empty (pi_0 validity, A3) | 92.8% / 6.5% / 0.7% | 56.5% / 37.4% / 6.1% | 7.2% / 16.1% / 76.7% |
| Valid test of CHV | yes | yes, weak: the label-leaking control does not separate (PLAN A3) | no: pi_0 emits no parsable action for most siblings (PLAN A3) |

## hyperparameters

| Setting | Value |
|---|---|
| Base model / pi_0 | Qwen3-1.7B; pi_0 = full-parameter SFT warm start (thinking disabled) |
| Retrieval | Search-R1 wiki-18 index, e5 dense (flat), top-3 passages, at most 4 agent turns |
| Data | NQ + HotpotQA; disjoint train / dev / audit question pools (results/banks/splits.json) |
| Banks | train 640 states (K = 4); dev 128 and audit 300 (K = 8); pilot 64 (32 continuations) |
| Continuations R | 16 per sibling (pilot rule; reliability marked insufficient) |
| Returns | token F1 (Amendment 1); EM as sensitivity |
| Sampling | siblings and continuations temperature 1.0; skills for evaluation greedy |
| Warm-start data | 1,024 base-model episodes annotated by Qwen3-8B (temperature 0); 910 kept -> 864 train / 46 val |
| SFT | 3 epochs (324 steps), batch 8, AdamW lr 5e-6, betas (0.9, 0.95), weight decay 0.01, cosine, warmup 10%, grad clip 1.0, fp32, FSDP2, seed 1 |
| Writer | LoRA r 16, alpha 32, dropout 0.0 on pi_0 (all linear) |
| Writer optimiser | AdamW lr 2e-05, grad clip 1.0, KL to pi_0 0.01, micro-batch 4 |
| Writer RL | GRPO over M = 4 skills per source; 100 updates; 64 sources and 32 target states per update, 4 targets per skill |
| Skill generation | temperature 1.0, max 192 skill tokens (generation budget 384) |
| CHV reward | centred covariance of sigmoid(5 x mean query/answer-token log-likelihood shift) with sibling return |
| Training seeds | 17, 29, 43 (CHV, likelihood gain); 17 (same-question, trajectory) |
| Bank selection seed | 42 |
| Bootstrap | 10,000 paired draws, stratified by dataset, continuation blocks resampled; seed 0 |

## software

| Environment | Package | Version |
|---|---|---|
| training / inference | python | 3.12.14 |
| retrieval server | datasets | 5.0.1 |
| retrieval server | faiss | 1.8.0 |
| retrieval server | torch | 2.6.0+cu124 |
| retrieval server | transformers | 5.16.1 |
| training / inference | accelerate | 1.14.0 |
| training / inference | datasets | 5.0.1 |
| training / inference | numpy | 2.2.6 |
| training / inference | peft | 0.20.0 |
| training / inference | ray | 2.50.0 |
| training / inference | torch | 2.8.0 |
| training / inference | transformers | 4.57.3 |
| training / inference | vllm | 0.11.0 |

## compute

| Phase | Jobs | GPU-hours | Not completed |
|---|---|---|---|
| 0 setup | 2 | 0.0 | 1 (0.0 GPU-h) |
| 1 smoke test | 3 | 1.1 | 2 (0.8 GPU-h) |
| 2 warm-start SFT | 1 | 0.5 | 0 (0.0 GPU-h) |
| 2 warm-start data | 2 | 0.7 | 1 (0.1 GPU-h) |
| 3 fork banks | 4 | 1.2 | 1 (0.1 GPU-h) |
| 4 writer training (incl. pilot writer) | 26 | 17.4 | 8 (1.6 GPU-h) |
| 5 dev diagnostics | 9 | 2.8 | 1 (0.1 GPU-h) |
| 5 dev evaluation | 1 | 0.2 | 0 (0.0 GPU-h) |
| 6 audit (once) | 2 | 0.6 | 1 (0.1 GPU-h) |
| 7 post-audit diagnostics | 3 | 0.3 | 1 (0.3 GPU-h) |
| 8 replication | 7 | 15.3 | 0 (0.0 GPU-h) |
| total | 60 | 40.1 |  |
