# CHV writer experiment: redesign (DRAFT, 2026-10-24; not frozen, no job submitted)

## Hypothesis
At decision states with a retrieval observation, the outcomes of contrasting branches at the same state can
train a writer. The writer produces local skills that improve query rewriting, evidence checking or the next
operation. The gain holds in independent continuations by a frozen executor, and it exceeds an SFT writer with
the same information input.

This differs from the failed L1 "search or answer" guidance of step 1a, so the evidence must be built again.
Actor distillation comes later and is not part of this plan.

## What earlier results imply for the design
- 1a, L1: selection from the branch outcomes gained (+0.026 F1), but type-only text guidance did not
  (correct - shuffled -0.013). Whether the frozen executor follows richer local guidance at retrieval states is
  the first risk, and it is tested before any writer training (W0).
- v2_dev, pi_0 at L1: 138 / 150 states had no search sibling. Under pi_0 the L1 decision is mostly which
  answer to give. A second search or a query rewrite must come from forced siblings or from an executor
  that searches more.
- v2_dev outcome check: SFT / CHV writers trained with the old cross-question reward were at or below no
  skill. The label-leaking ctrl_best was +0.067 at L1, so outcome room exists, but it leaks the answer.

## Components
- Executor: frozen for the whole plan. It writes every concrete action and continuation. (Open decision 1.)
- States: L1 and L2+ states (after >= 1 retrieval) from the executor's natural rollouts. One state per question.
- Branch bank at each state, built with `chv/fork.py`:
  - K = 8 concrete siblings: natural samples plus forced alternatives (a different query, answering now, a
    second-entity search);
  - each sibling has an A half (R = 8 continuations: writer input and selection) and a disjoint B half
    (R = 8: evaluation only). Return = F1; EM co-reported.
- Contrast table, the writer input: state h plus the A-half siblings with their returns. Answer strings are
  masked as [ANSWER_k].
- Skill: at most 64 tokens. A skill containing a sibling answer, a continuation answer or a gold alias is
  discarded and counted.
- Execution of guidance: the skill is inserted as SEED's teacher prompt for the next action only. The
  episode is then continued by the executor without guidance. Continuation seeds are disjoint from A and B.
  Executed gain = return with guidance - return with no guidance, paired per state.

## Arms (all get the same input: h + A-half table)
1. no guidance;
2. **direct use of the same branch results, without a writer** (required control):
   - D-act: execute the best A-half sibling itself (pure selection; scored on B);
   - D-text: a fixed template from the A-half table, e.g. "A search for '<best query>' did better than
     answering now" or "The evidence retrieved is sufficient; answer now". The answer is never shown;
3. shuffled D-text (from another state of the same source) and a fixed generic text (controls);
4. initial writer (pi_0 prompted, no training);
5. SFT writer (open decision 2);
6. CHV writer: pi_0 + LoRA, GRPO on executed gain, with continuations independent of its input.

## Stages
- **W0, no training (gate):** on a development pool, arms 1-3.
  - Gate: D-text - shuffled D-text, executed gain, 95% CI lower bound > 0.
  - If it fails, local text guidance from these branches is not executable by this executor, and the writer
    cannot be tested cleanly. Stop before training.
  - Reported: D-act selection gain, by decision type (rewrite / second entity / answer now / evidence check)
    and layer.
- **W1, writer training (only if W0 passes):**
  - arms 4-6, 3 writer seeds (17 / 29 / 43), trained on v2_writer_train states;
  - development checks on the W0 pool.
- **W2, confirmation once on v2_confirm (never opened):**
  - primary: CHV writer - SFT writer, executed gain;
  - required, reported separately: CHV writer - D-text and - D-act ("does a writer add anything beyond using
    the branch results directly"), and CHV - initial writer;
  - paired by state; seed-level interval (n = 3) next to the state bootstrap.

## Data
- Training states: v2_writer_train (used before to train writers, not for evaluation).
- W0 / development: v2_reserve (no use found in code or docs; to be checked on ICE before freezing). v2_dev was opened and is used only for smoke tests.
- Confirmation: v2_confirm (1,200 questions, never opened), used once in W2.

## Rough cost (from Amendment 7: about 60k rollouts in 30 min on one H200)
- W0, 300 states: banks 8 x 16 x 300 = 38k rollouts, guidance executions about 10k: under 1 GPU-h.
- W1: dominated by the executed-gain reward, roughly 50-100 GPU-h for 3 seeds. Estimated after W0.

## Open decisions (for the user)
1. Executor:
   - (a) pi_0: the later Actor start, but its L1 decisions are mostly "which answer";
   - (b) a multi-search Actor (Group-1 grpo s17, 2.87 turns), where second searches occur naturally.
2. SFT writer target with the same input:
   - (a) skills written from the same table by the local Qwen3-8B annotator;
   - (b) imitation of the best-sibling template.
3. Primary layer: L1 only, or L1 + L2+.
