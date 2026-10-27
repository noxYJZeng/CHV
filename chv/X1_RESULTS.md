# X1 exploratory writer trial: result (2026-10-26)

Frozen design: WRITER_PLAN.md. Scope: exploratory, single writer seed (17), development states already opened;
not confirmatory. Job 6612784 (2x H100, 13:37-14:42, 1 h 04 min wall = 2.14 GPU-h allocated). 40/40 CHV updates.

Hardware note: the S0 / SFT-continue / CHV arms were executed in this job on 2x H100 (retriever on GPU 1); the
none / D-text / D-act levels are reused from W0 (`x1.py:540`), which ran on H200. Same seeds and states, but
numerical non-determinism across hardware is not excluded for the comparisons against none / D-text / D-act.
CHV - SFT-continue and CHV - S0 are within-job.

Disclosure: in the CHV GRPO trainer the KL term is applied only to items with nonzero advantage
(`chv/scripts/x1.py:419`), not to all samples; zero-advantage share per update was 0.47-0.88.

Cost note: `cost.jsonl` logs gpus=1 per phase (known `_phase` default) and sums to 0.87 GPU-h; the allocation
was 2 GPUs, so the charged cost is 2.14 GPU-h. A twin copy (6618363, 1x H200, 12 min, 0.20 GPU-h) started later
because I resubmitted X1 believing 6612784 had not run; it found all phase outputs, skipped them and recomputed
analysis.json with identical numbers. No new states or executions.

## Decision

Rule: development F1 over all states, CHV - none AND CHV - SFT-continue both with 95% CI lower bound > 0.

| Comparison (dev F1, 1000 states x 8 executions) | diff | 95% CI |
|---|---|---|
| CHV - none | +0.0071 | [-0.0049, +0.0191] |
| CHV - SFT-continue | +0.0028 | [-0.0084, +0.0140] |

**Not passed. No confirmation design is drafted; X1 stops here.**

## All levels and comparisons

| Arm | F1 | EM |
|---|---|---|
| none | 0.5029 | 0.4061 |
| D-text | 0.5125 | 0.4124 |
| S0 (SFT writer) | 0.5063 | 0.4110 |
| SFT-continue | 0.5072 | 0.4089 |
| CHV | 0.5100 | 0.4126 |
| D-act (oracle best action) | 0.5579 | 0.4562 |

| F1 comparison | all (n=1000) | best-search (n=677) | best-answer (n=322) |
|---|---|---|---|
| CHV - none | +0.0071 [-0.0049, +0.0191] | +0.0075 [-0.0086, +0.0240] | +0.0058 [-0.0068, +0.0191] |
| CHV - SFT-continue | +0.0028 [-0.0084, +0.0140] | +0.0052 [-0.0098, +0.0206] | -0.0021 [-0.0167, +0.0126] |
| CHV - S0 | +0.0037 [-0.0080, +0.0158] | +0.0097 [-0.0065, +0.0264] | -0.0088 [-0.0217, +0.0043] |
| CHV - D-text | -0.0025 [-0.0157, +0.0103] | -0.0035 [-0.0210, +0.0145] | -0.0003 [-0.0148, +0.0139] |
| SFT-continue - none | +0.0043 [-0.0091, +0.0178] | +0.0023 [-0.0158, +0.0202] | +0.0080 [-0.0094, +0.0255] |
| S0 - none | +0.0034 [-0.0115, +0.0181] | -0.0022 [-0.0220, +0.0172] | +0.0146 [-0.0018, +0.0316] |
| D-act - CHV | +0.0476 [+0.0331, +0.0626] | +0.0532 [+0.0343, +0.0720] | +0.0358 [+0.0147, +0.0575] |

EM shows the same pattern (CHV - none +0.0065 [-0.0059, +0.0193]; CHV - SFT-continue +0.0038 [-0.0083, +0.0156]).

## Diagnostics

| | none | D-text | S0 | SFT-continue | CHV |
|---|---|---|---|---|---|
| executor search share | 67.7% | 41.1% | 32.5% | 40.3% | 37.4% |
| advice target match (all) | | | 13.1% | 16.5% | 19.3% |
| target match (search states) | | | 28.6% | 29.4% | 36.0% |
| executed query in A-table | | | 48.2% | 47.9% | 62.1% |
| advice ok / parse / long / leak | | | 951/6/21/22 | 963/1/15/21 | 971/10/3/16 |
| fallback share | | | 4.9% | 3.7% | 2.9% |
| mean advice tokens (ok) | | | 33.5 | 32.4 | 29.6 |

Reading (narrow): CF-RL moved the writer's advice toward the A-table target (target match 19.3% vs 16.5% for
SFT-continue; executed query in table 62% vs 48%), but this did not turn into a measurable return gain over
SFT-continue or over no advice. All advice arms push the executor from search to answer relative to none.
The oracle gap (D-act - CHV +0.048 F1) is still large.

Raw data: `results/x1/` (analysis, per-state rows, advice and execution logs, train log, cost).
