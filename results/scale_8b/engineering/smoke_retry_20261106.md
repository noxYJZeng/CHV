# Engineering smoke retry, 2026-11-06

The run owner approved increasing only the engineering smoke candidate counts to
64 pilot questions and 64 dev target questions. The original smoke (Slurm 6825988,
code 22ad381) failed after 22m24s when Transformers attempted an offline Hub
metadata query. It also retained only 1/16 pilot forks and 0/8 dev forks, all
exclusions being `no non-final search decision`. It did not complete a writer
update or validate dev scoring.

The original outputs, logs, environment, commit ID, Slurm accounting and checksums
are preserved on ICE under `../attempts/smoke-6825988`, outside the smoke output
directory that the script replaces. The failed attempt remains part of compute
accounting.

Commit 9a33d19 adds optional local model path overrides. This retry uses the same
Qwen3-8B snapshot, b968826d9c46dd6066d109eabc6255188de91218. CPU job 6849046 passed
offline tokenizer loading and native-template token comparisons, making zero
remote `model_info` calls. No package or tokenizer content changed.

Only the two smoke candidate limits change. K/R, selection and sampling seeds,
max_tries=4, writer settings and the one-update smoke remain unchanged. Exclusions
are retained without topping up. The formal warm start, pools, banks, R pilot,
writer runs and evaluation settings remain those in PLAN.md and README_8B.md.

The five pending descendants of the failed smoke must be recorded and replaced
because they captured the old Hub-ID environment. The new wsdata job is held
until actual smoke artifacts are inspected; `SMOKE_OK` alone is insufficient
because the existing script ignores HA analysis errors. Validation must inspect
the retained/excluded counts, usable cross-question training targets, actual
writer checkpoint and update log, paired sources, both writers' complete score
coverage and finite reported metrics. Positive HA or a beneficial update is not
a pass criterion. No formal audit labels are inspected during this check.
