# Qwen3-8B Stage 1 results

The one-time F1 audit compared CHV with the SFT baseline over 95 retained states. The preregistered decision was **inconclusive**. The mean CHV minus SFT HA difference was +0.00062 with 95% CI [−0.05120, +0.05276] and 90% CI [−0.04378, +0.04331]. Seed differences for 17, 29 and 43 were +0.00247, −0.00021 and −0.00039. [Primary audit report](audit/primary/report_primary_f1.json)

## Reliability and coverage

The pilot fell back to R=16 and marked its reliability insufficient. In the audit, F1 was eligible for 65 of 95 retained states. F1 split-half agreement was 0.66229 with coverage 0.60. Coverage met the 0.50 criterion and agreement fell below the 0.80 criterion. The 90% interval also extended beyond the practical-equivalence bounds of (−0.03, +0.03). [Pilot choice](banks/r_choice.json) · [Audit reliability](audit/primary/reliability.json)

| Bank | Candidates | Retained NQ / HotpotQA | Excluded NQ / HotpotQA |
| --- | ---: | ---: | ---: |
| Train | 640 | 96 / 115 | 224 / 205 |
| Dev | 128 | 20 / 19 | 44 / 45 |
| Audit | 300 | 41 / 54 | 109 / 96 |

Amendment A1 applies the fixed four-try fork-state rule and retains the original candidate pools. The audit reused the 1.7B question IDs. The 8B actor generated new states, siblings and returns, and the retained subsets differ by model. Comparisons across scales are descriptive. [Verified counts](audit/verification.json) · [Train exclusions](banks/train.exclusions.json) · [Dev exclusions](banks/dev.exclusions.json) · [Audit exclusions](banks/audit.exclusions.json)

## Secondary and diagnostic analyses

| Audit comparison | Difference | 95% CI |
| --- | ---: | --- |
| CHV minus likelihood seed 17, F1 HA | +0.01005 | [−0.04480, +0.06728] |
| CHV minus likelihood seed 29, F1 HA | +0.01613 | [−0.04363, +0.06625] |
| CHV minus likelihood seed 43, F1 HA | +0.00148 | [−0.05036, +0.05054] |
| CHV minus SFT, EM HA sensitivity | +0.00079 | [−0.06003, +0.07718] |
| Best minus shuffled control, F1 HA | −0.01389 | [−0.07269, +0.06005] |
| Worst minus shuffled control, F1 HA | −0.07265 | [−0.13751, +0.00005] |
| Answer minus shuffled control, F1 HA | +0.04786 | [−0.01133, +0.11158] |
| SFT minus no skill, F1 HA | +0.01098 | [−0.03891, +0.06859] |

The independent F1 outcome check found CHV minus SFT differences of +0.01043, +0.00395 and +0.01036 for seeds 17, 29 and 43. All three 95% intervals crossed zero. [Outcome check](audit/primary/outcome.json) · [Primary and secondary reports](audit/primary) · [Audit control reports](audit/controls)

Dev F1 HA was −0.00017 [−0.06071, +0.04489] for CHV minus SFT. The answer-masked comparison was +0.03062 [−0.01317, +0.07754]. Both were inconclusive. The dev threshold of +0.05 was unmet. Stage 2 was outside the planned run. [Dev report](dev/report_f1.json) · [Masked report](stage1_completion/masked/report_masked_chv_vs_sft.json) · [Power simulation](stage1_completion/power/power_dev_f1.json)

## Run provenance

Six primary writers completed 100 optimizer updates each. The same-question and trajectory diagnostics completed 50 each. The engineering smoke run used a wider candidate pool and produced no optimizer updates because its EM returns were all tied. The formal run used the fixed Stage 1 pools. [Writer verification](dev/run_verification.json) · [Warm-start verification](profile/warmstart_verification.json)

The dev results were pushed at commit `d84d02c5b54f8314a85251fb4a9b9a1ece9022d1` before the audit job was submitted. The audit ran once as Slurm job 6889145 and took 15m44s on one H200. Total usage was 43.906 GPU hours, including the earlier failed smoke attempt, against a 200 GPU-hour budget. Model and optimizer weights remain on ICE. [Audit provenance](audit/verification.json) · [Slurm accounting](compute/jobs.tsv)
