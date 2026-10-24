# CF Amendment 6 results: routing vs execution diagnosis (seed 17 Actors; no training)

Code frozen at commit fa90593. Job 6509473, 0:22:08 (sacct), completed, no resubmission. Outputs in `results/cf_6/`.

States: all 47 answer-labelled, 150 of 371 search-labelled, 150 of 582 near-tie cf_l0_confirm states (default_rng(6006)).
Weighted = reweighted to the 1,000 held-out states (47 / 371 / 582). Paired stratified bootstrap, B = 10,000.

## Frozen reading (F1, weighted)

- ROUTE = R(grpo, dc) - R(grpo, df) = -0.013 [-0.022, -0.005]: **not_positive**
- EXEC = R(dc, dc) - R(df, dc) = -0.040 [-0.058, -0.024]: **damaged**
- Reading: **state selection not accurate enough**. EXEC (damaged) is also present and is reported separately.

## F1: R(executor, router)

| executor \| router | answer | search | near-tie | weighted |
|---|---|---|---|---|
| grpo|grpo | 0.435 | 0.778 | 0.232 | 0.444 |
| grpo|dc | 0.500 | 0.745 | 0.221 | 0.429 |
| grpo|df | 0.437 | 0.773 | 0.231 | 0.442 |
| grpo|label | 0.734 | 0.778 | 0.232 | 0.458 |
| grpo|always_search | 0.435 | 0.778 | 0.232 | 0.444 |
| grpo|always_answer | 0.734 | 0.100 | 0.110 | 0.136 |
| grpo|dc_greedy | 0.472 | 0.758 | 0.226 | 0.435 |
| grpo|df_greedy | 0.435 | 0.778 | 0.232 | 0.444 |
| grpo|grpo_greedy | 0.435 | 0.778 | 0.232 | 0.444 |
| dc|grpo | 0.401 | 0.742 | 0.180 | 0.399 |
| dc|dc | 0.463 | 0.711 | 0.170 | 0.384 |
| dc|df | 0.403 | 0.737 | 0.179 | 0.397 |
| dc|label | 0.687 | 0.742 | 0.180 | 0.412 |
| dc|always_search | 0.401 | 0.742 | 0.180 | 0.399 |
| dc|always_answer | 0.687 | 0.077 | 0.090 | 0.114 |
| dc|dc_greedy | 0.436 | 0.724 | 0.176 | 0.391 |
| dc|df_greedy | 0.401 | 0.742 | 0.180 | 0.399 |
| dc|grpo_greedy | 0.401 | 0.742 | 0.180 | 0.399 |
| df|grpo | 0.431 | 0.780 | 0.228 | 0.442 |
| df|dc | 0.493 | 0.747 | 0.214 | 0.425 |
| df|df | 0.433 | 0.775 | 0.227 | 0.440 |
| df|label | 0.749 | 0.780 | 0.228 | 0.457 |
| df|always_search | 0.431 | 0.780 | 0.228 | 0.442 |
| df|always_answer | 0.749 | 0.090 | 0.097 | 0.125 |
| df|dc_greedy | 0.461 | 0.761 | 0.220 | 0.432 |
| df|df_greedy | 0.431 | 0.780 | 0.228 | 0.442 |
| df|grpo_greedy | 0.431 | 0.780 | 0.228 | 0.442 |

## F1: contrasts

| contrast | answer | search | near-tie | weighted |
|---|---|---|---|---|
| ROUTE | +0.063 [+0.034, +0.096] | -0.028 [-0.042, -0.016] | -0.010 [-0.022, +0.002] | -0.013 [-0.022, -0.005] |
| EXEC | -0.030 [-0.075, +0.018] | -0.036 [-0.070, -0.004] | -0.044 [-0.064, -0.025] | -0.040 [-0.058, -0.024] |
| self_dc-df | +0.030 [-0.026, +0.086] | -0.064 [-0.100, -0.030] | -0.057 [-0.083, -0.033] | -0.056 [-0.076, -0.037] |
| route_dc-grpo|grpo | +0.065 [+0.035, +0.098] | -0.033 [-0.048, -0.021] | -0.010 [-0.023, +0.002] | -0.015 [-0.024, -0.007] |
| route_df-grpo|grpo | +0.002 [+0.001, +0.002] | -0.005 [-0.006, -0.004] | -0.001 [-0.001, -0.000] | -0.002 [-0.003, -0.002] |
| route_label-df|grpo | +0.297 [+0.185, +0.405] | +0.005 [+0.004, +0.006] | +0.001 [+0.000, +0.001] | +0.016 [+0.011, +0.021] |
| route_dc_greedy-df|grpo | +0.035 [+0.005, +0.072] | -0.015 [-0.036, +0.001] | -0.005 [-0.021, +0.008] | -0.007 [-0.018, +0.003] |
| exec_dc-grpo|dc | -0.037 [-0.088, +0.018] | -0.034 [-0.072, +0.003] | -0.051 [-0.079, -0.027] | -0.044 [-0.066, -0.024] |
| exec_df-grpo|df | -0.004 [-0.054, +0.044] | +0.002 [-0.017, +0.022] | -0.004 [-0.024, +0.016] | -0.001 [-0.015, +0.013] |
| exec_dc-df|df | -0.030 [-0.085, +0.024] | -0.038 [-0.071, -0.004] | -0.048 [-0.071, -0.027] | -0.043 [-0.062, -0.026] |
| self_dc-grpo | +0.028 [-0.032, +0.088] | -0.067 [-0.107, -0.028] | -0.062 [-0.095, -0.032] | -0.059 [-0.084, -0.037] |
| self_df-grpo | -0.002 [-0.052, +0.046] | -0.003 [-0.022, +0.017] | -0.004 [-0.025, +0.015] | -0.004 [-0.018, +0.010] |

## F1: executor difference by forced type

| pair | type \| stratum | diff [95% CI] | n |
|---|---|---|---|
| dc-df | answer|answer | -0.062 [-0.115, -0.015] | 47 |
| dc-df | answer|search | -0.013 [-0.031, +0.004] | 150 |
| dc-df | answer|near_tie | -0.007 [-0.020, +0.005] | 150 |
| dc-df | search|answer | -0.030 [-0.086, +0.024] | 47 |
| dc-df | search|search | -0.038 [-0.071, -0.005] | 150 |
| dc-df | search|near_tie | -0.049 [-0.071, -0.027] | 150 |
| dc-grpo | answer|answer | -0.047 [-0.115, +0.024] | 47 |
| dc-grpo | answer|search | -0.023 [-0.045, -0.002] | 150 |
| dc-grpo | answer|near_tie | -0.020 [-0.037, -0.006] | 150 |
| dc-grpo | search|answer | -0.034 [-0.096, +0.028] | 47 |
| dc-grpo | search|search | -0.035 [-0.073, +0.003] | 150 |
| dc-grpo | search|near_tie | -0.052 [-0.082, -0.025] | 150 |
| df-grpo | answer|answer | +0.015 [-0.032, +0.071] | 47 |
| df-grpo | answer|search | -0.010 [-0.021, -0.000] | 150 |
| df-grpo | answer|near_tie | -0.014 [-0.024, -0.003] | 150 |
| df-grpo | search|answer | -0.004 [-0.054, +0.045] | 47 |
| df-grpo | search|search | +0.002 [-0.016, +0.022] | 150 |
| df-grpo | search|near_tie | -0.004 [-0.023, +0.016] | 150 |

## EM: R(executor, router)

| executor \| router | answer | search | near-tie | weighted |
|---|---|---|---|---|
| grpo|grpo | 0.340 | 0.639 | 0.147 | 0.338 |
| grpo|dc | 0.393 | 0.610 | 0.142 | 0.328 |
| grpo|df | 0.342 | 0.634 | 0.146 | 0.337 |
| grpo|label | 0.592 | 0.639 | 0.147 | 0.350 |
| grpo|always_search | 0.340 | 0.639 | 0.147 | 0.338 |
| grpo|always_answer | 0.592 | 0.056 | 0.073 | 0.091 |
| grpo|dc_greedy | 0.358 | 0.622 | 0.144 | 0.332 |
| grpo|df_greedy | 0.340 | 0.639 | 0.147 | 0.338 |
| grpo|grpo_greedy | 0.340 | 0.639 | 0.147 | 0.338 |
| dc|grpo | 0.298 | 0.597 | 0.100 | 0.294 |
| dc|dc | 0.361 | 0.569 | 0.094 | 0.283 |
| dc|df | 0.300 | 0.592 | 0.100 | 0.292 |
| dc|label | 0.564 | 0.597 | 0.100 | 0.306 |
| dc|always_search | 0.298 | 0.597 | 0.100 | 0.294 |
| dc|always_answer | 0.564 | 0.042 | 0.056 | 0.074 |
| dc|dc_greedy | 0.326 | 0.580 | 0.098 | 0.287 |
| dc|df_greedy | 0.298 | 0.597 | 0.100 | 0.294 |
| dc|grpo_greedy | 0.298 | 0.597 | 0.100 | 0.294 |
| df|grpo | 0.344 | 0.650 | 0.141 | 0.339 |
| df|dc | 0.405 | 0.621 | 0.131 | 0.325 |
| df|df | 0.345 | 0.645 | 0.141 | 0.338 |
| df|label | 0.613 | 0.650 | 0.141 | 0.352 |
| df|always_search | 0.344 | 0.650 | 0.141 | 0.339 |
| df|always_answer | 0.613 | 0.049 | 0.061 | 0.083 |
| df|dc_greedy | 0.369 | 0.633 | 0.133 | 0.330 |
| df|df_greedy | 0.344 | 0.650 | 0.141 | 0.339 |
| df|grpo_greedy | 0.344 | 0.650 | 0.141 | 0.339 |

## EM: contrasts

| contrast | answer | search | near-tie | weighted |
|---|---|---|---|---|
| ROUTE | +0.051 [+0.015, +0.092] | -0.024 [-0.037, -0.014] | -0.004 [-0.014, +0.006] | -0.009 [-0.017, -0.001] |
| EXEC | -0.045 [-0.092, +0.004] | -0.052 [-0.090, -0.015] | -0.037 [-0.058, -0.017] | -0.043 [-0.062, -0.024] |
| self_dc-df | +0.015 [-0.051, +0.082] | -0.076 [-0.116, -0.039] | -0.047 [-0.074, -0.023] | -0.055 [-0.077, -0.034] |
| route_dc-grpo|grpo | +0.052 [+0.016, +0.093] | -0.029 [-0.042, -0.018] | -0.004 [-0.015, +0.006] | -0.011 [-0.018, -0.003] |
| route_df-grpo|grpo | +0.001 [+0.001, +0.002] | -0.004 [-0.005, -0.004] | -0.000 [-0.001, -0.000] | -0.002 [-0.002, -0.002] |
| route_label-df|grpo | +0.250 [+0.130, +0.374] | +0.005 [+0.004, +0.005] | +0.000 [+0.000, +0.001] | +0.014 [+0.008, +0.019] |
| route_dc_greedy-df|grpo | +0.016 [-0.018, +0.058] | -0.012 [-0.033, +0.003] | -0.002 [-0.016, +0.010] | -0.005 [-0.016, +0.004] |
| exec_dc-grpo|dc | -0.032 [-0.095, +0.032] | -0.041 [-0.083, -0.000] | -0.048 [-0.077, -0.022] | -0.045 [-0.068, -0.023] |
| exec_df-grpo|df | +0.004 [-0.049, +0.056] | +0.011 [-0.010, +0.034] | -0.006 [-0.026, +0.014] | +0.001 [-0.013, +0.016] |
| exec_dc-df|df | -0.046 [-0.106, +0.011] | -0.053 [-0.092, -0.016] | -0.041 [-0.065, -0.019] | -0.046 [-0.067, -0.026] |
| self_dc-grpo | +0.020 [-0.058, +0.097] | -0.070 [-0.112, -0.027] | -0.053 [-0.086, -0.023] | -0.056 [-0.080, -0.032] |
| self_df-grpo | +0.005 [-0.048, +0.058] | +0.007 [-0.015, +0.030] | -0.006 [-0.026, +0.014] | -0.001 [-0.015, +0.014] |

## EM: executor difference by forced type

| pair | type \| stratum | diff [95% CI] | n |
|---|---|---|---|
| dc-df | answer|answer | -0.050 [-0.113, +0.007] | 47 |
| dc-df | answer|search | -0.007 [-0.023, +0.009] | 150 |
| dc-df | answer|near_tie | -0.006 [-0.018, +0.004] | 150 |
| dc-df | search|answer | -0.046 [-0.106, +0.011] | 47 |
| dc-df | search|search | -0.053 [-0.093, -0.016] | 150 |
| dc-df | search|near_tie | -0.041 [-0.067, -0.018] | 150 |
| dc-grpo | answer|answer | -0.028 [-0.103, +0.046] | 47 |
| dc-grpo | answer|search | -0.013 [-0.033, +0.004] | 150 |
| dc-grpo | answer|near_tie | -0.018 [-0.034, -0.004] | 150 |
| dc-grpo | search|answer | -0.043 [-0.124, +0.032] | 47 |
| dc-grpo | search|search | -0.042 [-0.084, -0.001] | 150 |
| dc-grpo | search|near_tie | -0.047 [-0.078, -0.019] | 150 |
| df-grpo | answer|answer | +0.021 [-0.028, +0.074] | 47 |
| df-grpo | answer|search | -0.007 [-0.014, +0.001] | 150 |
| df-grpo | answer|near_tie | -0.012 [-0.022, -0.003] | 150 |
| df-grpo | search|answer | +0.004 [-0.050, +0.057] | 47 |
| df-grpo | search|search | +0.011 [-0.010, +0.034] | 150 |
| df-grpo | search|near_tie | -0.006 [-0.026, +0.013] | 150 |

## Self-consistency (F1, R(e, e) vs the observed held-out F1 of the earlier evaluation)

| executor | answer | search | near-tie |
|---|---|---|---|
| grpo | 0.435 / 0.443 | 0.778 / 0.772 | 0.232 / 0.225 |
| dc | 0.463 / 0.448 | 0.711 / 0.712 | 0.170 / 0.166 |
| df | 0.433 / 0.448 | 0.775 / 0.778 | 0.227 / 0.211 |

type_ok (forced type taken, of 2,082 per type): {"grpo": {"answer": 2082, "search": 2082}, "dc": {"answer": 2080, "search": 2082}, "df": {"answer": 2080, "search": 2082}}

## Adapters

| executor | adapter | id in this job | sha256 (first 16) | sha256 of the probability file |
|---|---|---|---|---|
| grpo | cf1b_grpo_s17/final/actor | 1000000 | 3f2664463aab1b75 | 3f2664463aab1b75 |
| dc | cf5_distill_correct_s17/final/actor | 1000001 | 3674bd94d6deca29 | 3674bd94d6deca29 |
| df | cf5_distill_fixed_s17/final/actor | 1000002 | 86691ff61e757e5c | 86691ff61e757e5c |

## Scope

- Mechanism diagnosis on already-opened held-out data; not an independent confirmation.
- One seed per Actor; the CIs are over states only.
- No training, beta sweep, extra seeds or writer work started; the next step is the user's decision.
