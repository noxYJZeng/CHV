# Paper kit: CHV final report (CSE 8803, due 2026-12-03 23:59 ET)

Everything needed to write the final report, generated from the committed results (`results/`) by
`chv/scripts/paper_kit.py`. Do not edit the generated files; change the script and rerun:

```
python -m chv.scripts.stage1_tables && python -m chv.scripts.scale_tables && python -m chv.scripts.paper_kit
```

Repository URL for page 1 of the report: **https://github.com/noxYJZeng/CHV** (default branch `project`).

## 1. The story in five sentences

1. Hindsight self-distillation (SEED) writes a skill from a finished trajectory and assumes that a higher
   skill-conditioned likelihood means a better action; this assumption is rarely tested against action outcomes
   (cf. Nguyen et al., `nguyen2026privileged`).
2. CHV trains the skill writer with counterfactual evidence: the returns of sibling actions sampled at the same
   decision state, so a skill is rewarded only if it shifts pi_0 toward the siblings that actually did better.
3. We measure this with hindsight alignment (HA, 0.5 = chance) on 300 held-out audit states, preregistered,
   opened once: CHV vs the SFT writer gives Delta_HA = -0.016 [-0.035, -0.0001], **evidence of harm** (small),
   replicated on a corrected training bank (-0.017 [-0.031, -0.004]).
4. HA can detect a signal (label-leaking control +0.083), but the CHV reward stayed near 0 for all 100 updates in
   every seed, so the writer never learned the quantity it was trained on; ablations (likelihood gain,
   same-question, trajectory) and a stronger Qwen3-8B writer do not do better.
5. Rerunning Stage 1 with Qwen3-4B / 8B as pi_0 did not give a usable test (4B: positive control fails; 8B: pi_0
   emits no parsable action for 77% of siblings), because pi_0 is an SFT on writer targets only and is then used
   as the actor; the scale question stays open.

Claim to make: *under this design and budget, a CHV-trained writer did not learn a transferable ranking signal at
1.7B.* Claim **not** to make: "counterfactual verification does not work" or "CHV is worse at larger scale".

## 2. Rubric -> where the material is

| Rubric item | Material | Source documents |
|---|---|---|
| Abstract, Introduction (2-3 bulleted contributions) | Sec. 1 above; contributions suggested in Sec. 4 below | `chv/docs/report_stage1.tex` (11-02 draft), `proposal_chv/proposal_final.tex` |
| Related Work by theme | `refs.bib` (8 proposal references) | proposal Sec. 3 |
| Method with math | CHV reward, HA definition, decision rule | proposal Sec. 4 and preregistration; draft Sec. 2 |
| Datasets and preprocessing | `tables/hyperparameters.*` rows Data, Banks, Warm-start data, Returns | `chv/README.md`, `PREREG_AMENDMENTS.md` |
| Baselines | SFT writer (primary), likelihood-gain writer (secondary) | preregistration Sec. 2 |
| Implementation details | `tables/hyperparameters.*` | `results/writer_runs/*/config.json` |
| Main results with sd over seeds | `tables/main_results.*`, `tables/main_contrasts.*`, `figures/fig_delta_ha`, `figures/fig_ha_writers` | `chv/AUDIT_RESULTS.md` |
| Ablations | `tables/ablations.*`, `tables/controls.*`, `figures/fig_training` | `chv/STAGE1_RESULTS.md` Sec. 3-5 |
| Analysis: qualitative / error analysis | `qualitative_examples.md`, `figures/fig_return_gaps`, `figures/fig_power` | Sec. 3 below |
| Analysis: scaling behaviour | `tables/scaling.*`, `figures/fig_scale_validity` | `chv/scale/PLAN.md` A3, `results/scale_8b/engineering/pi0_action_checks_20261110.md` |
| Conclusion, limitations | Sec. 5 below | `chv/STAGE1_RESULTS.md` Sec. 7 |
| Reproducibility: hyperparameters, seeds, compute, software, preprocessing | `tables/hyperparameters.*`, `tables/compute.*`, `tables/software.*` | `results/compute/stage1_jobs.tsv`, `chv/scale/versions/` |
| Appendix (every Stage-1 table) | `tables/all_stage1/*` | `results/STAGE1_TABLES.md` |
| Code, README, checkpoints | repo; `chv/README.md`; HF [writers](https://huggingface.co/YJZENG/chv-stage1-writers-qwen3-1.7b) and [pi_0](https://huggingface.co/YJZENG/chv-stage1-pi0-qwen3-1.7b) (bf16, 3.8 GB); fp32 originals in GitHub release `stage1-weights` | top of `README.md`, `results/weights_manifest.json` |

Every table exists as `.tex` (booktabs, `\label{tab:<name>}`) and `.csv`; `tables/_preview.md` shows the curated
ones in Markdown. Figures are PDF (for LaTeX) and PNG (for slides and the video). `key_numbers.json` holds the
headline numbers at full precision.

## 3. Analysis points the data support

- **The writer did not learn its objective.** CHV training signal first -> last 10 updates: +0.0023 -> +0.0019,
  +0.0011 -> -0.0002, +0.0011 -> 0.0000; the likelihood-gain writer does raise its own reward, with 77% of GRPO
  groups carrying zero advantage (`fig_training`, `tables/ablations`).
- **The labels are noisy and the gaps small.** Half of the unequal-return pairs HA scores differ by < 0.073 mean F1
  (about one continuation in 16); identical sibling actions receive returns 0.19 / 0.06 / 0.00 in the first
  qualitative example. R = 16 never reached the preregistered reliability (split-half 0.778 < 0.8).
- **The measurement works.** Label-leaking skills move HA by +0.083 (best) and -0.186 (worst) on audit, so the null
  is not an insensitive metric at 1.7B.
- **Skills are generic advice.** Writers produce 24-31-word procedures ("ensure the answer directly addresses the
  question ..."), almost never copy the source (0.8-2.3%) or mention its answer; in the first example the CHV skill
  raises the likelihood of a premature wrong `<answer>No</answer>` (+0.72) while SFT's lowers it.
- **Power.** The preregistered 0.08 threshold could be met only about half the time even with a true gain of 0.08
  (`fig_power`); the observed result is far below it under any interval width.
- **296 / 300 audit states are first search decisions**: the result concerns the first query, not the use of
  experience after retrieval.

## 4. Suggested contributions (Introduction)

- A preregistered, outcome-grounded test of the hindsight-skill assumption: hindsight alignment over sibling
  actions with independent Monte-Carlo returns, a sealed audit set and a fixed decision rule.
- CHV, a writer objective that rewards skills by their covariance with counterfactual sibling returns, with
  likelihood-gain, same-question and trajectory-level ablations.
- A negative result with diagnostics: CHV does not improve (small harm) over the SFT writer at 1.7B; the reward
  gives the writer almost no learning signal; and the SEED-style shared actor/writer warm start breaks the actor at
  larger scale.

## 5. Limitations that must be stated

1. pi_0 (actor, scorer, writer base) is a full-parameter SFT on writer targets only, as in SEED's warm start; at
   1.7B it still acts (99% of siblings are actions) but is a weaker actor than the base model (full-test EM 20.8 vs
   24.9, exploratory). Result holds for this pi_0.
2. Training bank of the preregistered run was HotpotQA-only (bug); corrected-bank replication gives the same result.
3. F1 instead of EM returns (Amendment 1, before writer training); EM sensitivity agrees in sign.
4. Answer-masking diagnostic and power simulation were run after the audit.
5. Dev was opened many times; only audit numbers are confirmatory.
6. Writer hyperparameters were not tuned for larger models; the scale runs are not usable tests (Sec. 1, item 5).
7. HA measures action ordering under a frozen pi_0, not downstream QA accuracy; Stage 2 (policy training) did not
   run because the preregistered dev gate (>= 0.05) was not met (+0.004).

## 6. Still to make

- **Method diagram** (rubric and video ask for diagrams): source episode -> writer -> skill -> pi_0 scores sibling
  actions at a target state -> CHV reward = Cov(gate, sibling return). Not in the repo yet.
- NeurIPS 2026 template conversion of `chv/docs/report_stage1.tex` (currently 11pt article, 8 pages).

## 7. Video (10 min, all three speak) -> material

| Segment | Time | Material |
|---|---|---|
| Motivation | 1.5 min | Sec. 1 items 1-2 |
| Background | 1.5 min | SEED hindsight skills, Search-R1 setting, HA definition |
| Method | 3 min | method diagram (to make), CHV reward, banks, preregistration |
| Results | 2.5 min | `fig_delta_ha`, `main_results`, `fig_training` |
| Analysis & conclusion | 1.5 min | Sec. 3, `fig_scale_validity`, limitations, future work |
