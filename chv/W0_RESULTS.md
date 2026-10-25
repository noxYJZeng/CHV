# W0 results: direct-use guidance at L1, frozen Group-1 grpo s17 executor (chv/WRITER_PLAN.md)

Code frozen at commit 207d338. Job 6521044, 1:07:48 (sacct), completed, no resubmission. Outputs in `results/w0/`
(the phase files bank / states / exec are kept locally and on ICE, not in git).

## Frozen decision

- D-text - none (F1): +0.0096 [-0.0002, +0.0196]: lower bound not > 0
- D-text - generic (F1): +0.0126 [+0.0024, +0.0234]: lower bound > 0
- **W0_passed = false.** Under the frozen rule, stop before writer training. The rule is not changed below.

## F1

Levels: none 0.5029, dtext 0.5125, generic 0.4999, shuffled 0.4932, dact 0.5579

| comparison | all | best_search | best_answer | hotpotqa | nq |
|---|---|---|---|---|---|
| dtext-none | +0.0096 [-0.0002, +0.0196] | +0.0110 [-0.0031, +0.0252] | +0.0061 [-0.0026, +0.0155] | +0.0137 [-0.0020, +0.0296] | +0.0054 [-0.0069, +0.0172] |
| dtext-generic | +0.0126 [+0.0024, +0.0234] | +0.0159 [+0.0017, +0.0303] | +0.0058 [-0.0056, +0.0180] | +0.0198 [+0.0045, +0.0356] | +0.0054 [-0.0086, +0.0194] |
| dtext-shuffled | +0.0192 [+0.0102, +0.0288] | +0.0253 [+0.0128, +0.0386] | +0.0066 [-0.0023, +0.0166] | +0.0272 [+0.0122, +0.0427] | +0.0112 [+0.0011, +0.0218] |
| dact-none | +0.0545 [+0.0443, +0.0657] | +0.0607 [+0.0478, +0.0745] | +0.0416 [+0.0252, +0.0591] | +0.0552 [+0.0409, +0.0708] | +0.0539 [+0.0394, +0.0692] |
| generic-none | -0.0030 [-0.0095, +0.0035] | -0.0049 [-0.0134, +0.0035] | +0.0004 [-0.0090, +0.0099] | -0.0061 [-0.0161, +0.0037] | +0.0000 [-0.0086, +0.0088] |
| shuffled-none | -0.0097 [-0.0183, -0.0012] | -0.0143 [-0.0262, -0.0026] | -0.0005 [-0.0107, +0.0098] | -0.0135 [-0.0280, +0.0007] | -0.0059 [-0.0162, +0.0040] |
| dact-dtext | +0.0451 [+0.0347, +0.0560] | +0.0497 [+0.0368, +0.0633] | +0.0355 [+0.0187, +0.0531] | +0.0415 [+0.0276, +0.0557] | +0.0488 [+0.0330, +0.0656] |

## EM

Levels: none 0.4061, dtext 0.4124, generic 0.4025, shuffled 0.3961, dact 0.4562

| comparison | all | best_search | best_answer | hotpotqa | nq |
|---|---|---|---|---|---|
| dtext-none | +0.0063 [-0.0040, +0.0170] | +0.0065 [-0.0078, +0.0205] | +0.0058 [-0.0047, +0.0175] | +0.0070 [-0.0090, +0.0232] | +0.0055 [-0.0077, +0.0182] |
| dtext-generic | +0.0099 [-0.0008, +0.0213] | +0.0114 [-0.0033, +0.0262] | +0.0066 [-0.0062, +0.0202] | +0.0145 [-0.0015, +0.0307] | +0.0053 [-0.0095, +0.0200] |
| dtext-shuffled | +0.0163 [+0.0070, +0.0260] | +0.0203 [+0.0074, +0.0338] | +0.0078 [+0.0000, +0.0171] | +0.0227 [+0.0075, +0.0385] | +0.0097 [-0.0005, +0.0203] |
| dact-none | +0.0497 [+0.0388, +0.0611] | +0.0526 [+0.0399, +0.0663] | +0.0435 [+0.0237, +0.0648] | +0.0485 [+0.0340, +0.0638] | +0.0509 [+0.0351, +0.0676] |
| generic-none | -0.0036 [-0.0106, +0.0032] | -0.0050 [-0.0137, +0.0035] | -0.0008 [-0.0124, +0.0109] | -0.0075 [-0.0178, +0.0025] | +0.0003 [-0.0095, +0.0097] |
| shuffled-none | -0.0100 [-0.0191, -0.0011] | -0.0138 [-0.0262, -0.0020] | -0.0019 [-0.0136, +0.0097] | -0.0158 [-0.0305, -0.0015] | -0.0043 [-0.0158, +0.0067] |
| dact-dtext | +0.0434 [+0.0325, +0.0551] | +0.0462 [+0.0327, +0.0604] | +0.0377 [+0.0182, +0.0582] | +0.0415 [+0.0272, +0.0563] | +0.0453 [+0.0283, +0.0634] |

n per subset: all 1000 (D-act 999), best_search 677, best_answer 322, hotpotqa 500, nq 500.

## Behaviour and integrity

| condition | next action search | answer | invalid |
|---|---|---|---|
| none | 0.677 | 0.322 | 0.0010 |
| dtext | 0.411 | 0.589 | 0.0001 |
| generic | 0.707 | 0.293 | 0.0000 |
| shuffled | 0.510 | 0.490 | 0.0000 |

- Sibling type mix: search 0.6775, answer 0.3215.
- A/B split-half correlation of sibling mean F1: 0.9949. It is high partly because an
  answer sibling ends the episode, so its A and B returns are identical.
- D-text sources: {'template': 998, 'leak': 1, 'empty_query': 0, 'no_valid_sibling': 1}; best type: search 677, answer 322, none 1.
- States: 1000, unavailable 0.
- Executor: runs/stage2_grpo_s17/final/actor (= update_100), sha256 6dbe154bac76f136c3462d7135dd629f516787bb74e3368d687ee8314721e47d, LoRA id 1000000;
  retriever E5 top-3 (job-local server), max 4 turns, temperature 1.

## Reading

- The frozen rule fails: D-text - none has its 95% CI lower bound at -0.0002. Writer training (W1) does not start.
- D-text changes behaviour strongly (answer share 0.32 -> 0.59) but gains little return (+0.010 F1).
- D-act (executing the best A-half sibling, scored on B) gains +0.055 over none, +0.045 over D-text: the branch
  results contain selection value that the executor does not realise from the text guidance.
- Limits:
  - D-text contains the best query, so even a pass would not have shown use of abstract skills.
  - The A table is privileged information (F1 against the gold answer).

## Post-hoc diagnosis (2026-10-24/25; the W0 decision is unchanged)

Log analysis (`chv/scripts/w0_diag.py`, `results/w0/diag.json`; CPU, no new generations):
- D-act - none (+0.0545) splits into sibling sampling noise -0.0026, type selection +0.0051 [+0.0027, +0.0080] and
  within-type content selection +0.0520 [+0.0427, +0.0621] (all on B returns of the K = 8 natural siblings). The
  type part describes only this decomposition over these 8 natural siblings. It is not an upper bound on the value
  of search/answer choice in general.
- On best-answer states, answer siblings have identical A and B returns and 1.30 distinct answer strings on
  average, so D-act there picks an answer string by gold F1. D-act is a privileged reference, not an upper bound
  for masked abstract guidance.
- On best-search states, D-text raised the answer share from 0.076 to 0.407 (+0.331 [+0.302, +0.359]).
- Guidance does not persist: continuations rebuild the prompt from the projected actions and observations only.

Next-action replay (`chv/scripts/w0_replay.py`, job 6531539, 0:10; a NEW replay sample: the original executed
responses were not logged, and the same seeds do not prove that the original actions are recovered). Best-search
states (677; 5,416 executions; 1 state without a target query because of the leak fallback):

| | value [95% CI, state bootstrap] |
|---|---|
| replay search share | 0.596 [0.565, 0.627] (original record 0.593) |
| same-seed type agreement with the original record | 0.981 |
| target-query match, all executions (raw / case+space) | 0.435 [0.407, 0.464] / 0.436 |
| target-query match, search executions (raw / case+space) | 0.732 [0.701, 0.762] / 0.732 |
| reference: natural siblings (no guidance, other 7 siblings) matching the target, all / search | 0.475 / 0.512 |

No retrieval, continuation or new return was computed, so matched executions cannot be tied to F1.

Narrowed reading:
- The earlier wording "the template mainly pushes towards answering, regardless of content" is withdrawn. Both
  effects are present: the content changed the query (search executions match the target 73% vs about 51% for
  natural siblings), and the template strongly raised the answer share.
- The executor can take up a concrete query given in text. The current D-text template did not reliably make it
  search.
