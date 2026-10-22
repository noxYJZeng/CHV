# CF step 1a-L0 confirmation results (chv/CF_PLAN.md, Step 1a-L0)

Run: job 6420259, H200 (atl1-1-03-017-9-0), elapsed 0:29:38 (h:mm:ss, sacct), 2026-10-20, code at commit 53b56f8. One submission,
no resubmission.

Raw outputs: `results/cf_l0_confirm/` (phase `.jsonl` files are kept locally and on ICE, not in git;
`report.json` and `decision.json` are committed). The `splits_cf_l0.json` sha256 is de6f47b3….

## Integrity

- Pool `cf_l0_confirm`: 500 NQ + 500 HotpotQA, all 1,000 used.
  - 0 overlap with `cf_actor_dev`, the step-1a questions, the other existing pools and the new train.
- 1,000 L0 states for pi_0, 418 of them decisive.
- Type forcing failed in 48 of 24,000 repetitions (0.2%).
- Paired evaluation:
  - 371 search-labelled decisive states reuse the fixed executions, and correct - fixed is exactly 0
    on all of them;
  - the G1 and G2 denominators are both 418 (all decisive states).

## Primary analysis: pi_0 | L0 | NQ+HotpotQA, F1, decisive states with equal weight (frozen rule)

| Quantity | Value |
|---|---|
| Labels over all 1,000 states: search / answer / near-tie | 37.1% / 4.7% / 58.2% |
| Answer-labelled decisive states | 47 (expected about 40) |
| **G1 = correct - none** | **+0.053 [+0.035, +0.072]** gate passed |
| **G2 = correct - fixed** | **+0.017 [+0.008, +0.027]** gate passed |
| Outcome | **conditional** |

Fixed wording: on the decisive L0 states judged by the A half, correct guidance beats both no guidance
and the fixed search text. The extra gain over the fixed text comes, by construction, only from the 47
answer-labelled states.

Reported, not gated (F1):

| Quantity | Value |
|---|---|
| correct - fixed, answer-labelled states | +0.149 [+0.076, +0.224], n = 47 |
| correct - shuffled | +0.071 [+0.050, +0.093] |
| correct - shuffled, shuffled-differs subset | +0.299 [+0.229, +0.367], n = 86 |
| fixed - none, decisive states | +0.037 [+0.020, +0.053] |
| fixed - none, all states | +0.017 [+0.009, +0.025], n = 1,000 |
| Selection gain | +0.036 [+0.027, +0.045], n = 1,000 |
| Next action matches the label: none / correct / shuffled / fixed | 0.85 / 0.97 / 0.80 / 0.88 |

Per source (F1):

| Source | dec | G1 | G2 | correct - fixed, answer-labelled |
|---|---|---|---|---|
| NQ | 246 | +0.053 [+0.031, +0.077] | +0.020 [+0.008, +0.035] | +0.219 [+0.104, +0.345], n = 23 |
| HotpotQA | 172 | +0.053 [+0.024, +0.083] | +0.012 [-0.000, +0.024] | +0.082 [+0.000, +0.160], n = 24 |

EM, pooled: G1 +0.048 [+0.029, +0.068]; G2 +0.018 [+0.009, +0.028]. In HotpotQA the EM G2 CI is
[+0.009, +0.034].

Diagnostics: split-half correlation of D 0.91; sign agreement on decisive states 0.97.

## Scope

- **What the result shows:**
  - At the episode start, on states where the A half finds a clear type difference, pi_0's return
    rises when it is told the better action type.
  - Part of the gain is available from a fixed "search first" text: fixed - none is +0.037 on
    decisive states.
  - The state-specific part is the answer-labelled states, where telling pi_0 to answer without
    retrieval beats telling it to search: +0.149.
- **What it does not show:**
  - It does not cover L1 or later states: at pi_0 L1, step 1a detected no guidance gain.
  - It does not cover near-tie states (58% of L0 states).
  - It says nothing about a trained writer. The labels come from type-forced rollouts, not from CHV.
  - It does not show that training retains the behaviour; that is step 1b.
- The HotpotQA G2 CI touches 0 in F1. The pooled analysis is the frozen one, so this is reported, not
  used as a gate.
- Per the frozen table, outcome "conditional" means the next step would be 1b on this L0
  distribution. 1b is not started; the user decides.
