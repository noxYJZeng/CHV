# The experiment at Qwen3-8B: runbook

Owner: Guohuan Feng. Questions and anything unexpected: Xilu Zeng.

You run the complete experiment with Qwen3-8B in place of Qwen3-1.7B, on your own ICE account. The design is fixed in
`chv/scale/PLAN.md`; read it once before starting. You change no setting: every command below is complete. The 4B
run (`README_4B.md`) is the same procedure on another account.

Expected cost (projected precisely in step 4): about 90-160 GPU-hours, 5-8 days including queueing. At most two of
your jobs run at a time, so you can leave it running.

Rules (PLAN.md Sec. 5, 7):
- Never delete or rerun `$DATA/chv/eval/scale_audit`. The audit runs once.
- Resubmit a failed job only for an infrastructure failure: node, OOM, retriever or vLLM start-up, time limit of a
  writer link. For anything else, stop and tell Xilu.
- Do not edit files under `chv/` on ICE. The audit job refuses to run with uncommitted changes there.

## 0. Prerequisites

- GitHub access to `noxYJZeng/CHV` (private; Xilu adds you), and `git` on ICE with an SSH key or `gh auth login`.
- About 110 GiB free in `~/scratch` at the peak (about 90 GiB with the shared environments of step 1), plus 79 GB if you download the retrieval index and corpus (an
  existing copy with the sizes of step 1 can be reused: point `SEARCHR1_DIR` at it). Check with `pace-quota`; the
  quota is 300 GiB and cannot be raised.
  That covers the environments 20 GB, Qwen3-8B 16 GB (base model and annotator are the same model here), the SFT
  checkpoints at most 66 GB (two fp32 epochs; the last one is pi_0, earlier ones are deleted during the job) and the
  banks and runs (a few GB).
  The peak is during the SFT job; a full quota makes the checkpoint write fail.

## 1. Code and environments

```bash
cd ~/scratch && git clone git@github.com:noxYJZeng/CHV.git CHV_scale && cd CHV_scale
git checkout project && git switch -c scale-8b
```

Everything runs in your own account: your own environments, retrieval index and models.

Shared environments (8B, decided 2026-11-05 because of the scratch quota): Xilu's `sdar` and `retriever`
environments, the ones of the 1.7B run, are readable by `gfeng46`. Use them instead of building your own: set
`ENVS=/storage/ice1/2/8/xzeng97/conda-envs` in `~/.bashrc` below, skip the `build_envs.sh` job and run only
`bash chv/ice/setup_envs.sh`. Do not install anything into them (they are read-only for you). This saves 20 GB.

Environments, only if you build your own (one CPU job, about 1-2 hours, about 20 GB in `~/scratch/conda-envs`). They get the exact package
versions of the 1.7B run from `chv/scale/versions/`:

```bash
sbatch -p ice-cpu -c 8 --mem=32G -t 03:00:00 -o slurm-envs-%j.out --wrap "bash chv/ice/build_envs.sh"
# when the log ends with BUILD_ENVS_DONE:
bash chv/ice/setup_envs.sh          # must print "ok: vllm 0.11.0 ..." and "verl from <this checkout>/verl/..."
```

Retrieval index and corpus (Search-R1's E5 index of wiki-18, 79 GB; login node, about 1 hour; the parts are
appended and deleted one at a time so the peak stays near 100 GB):

```bash
D=$HOME/scratch/data/searchR1 && mkdir -p $D
~/scratch/conda-envs/retriever/bin/python examples/search/searchr1_download.py --local_dir $D
cat $D/part_aa > $D/e5_Flat.index && rm $D/part_aa && cat $D/part_ab >> $D/e5_Flat.index && rm $D/part_ab
gzip -d $D/wiki-18.jsonl.gz
ls -l $D    # e5_Flat.index 64559075373 bytes, wiki-18.jsonl 14393579520 bytes (the sizes of the 1.7B run)
```

Add to `~/.bashrc`, then log in again:

```bash
export ENVS=$HOME/scratch/conda-envs SEARCHR1_DIR=$HOME/scratch/data/searchR1 HF_HOME=$HOME/scratch/.cache/huggingface
```

Download the models once (login node, about 10 minutes):

```bash
$ENVS/sdar/bin/huggingface-cli download Qwen/Qwen3-8B      # base model and warm-start annotator
$ENVS/sdar/bin/huggingface-cli download intfloat/e5-base-v2   # query encoder of the retriever (0.4 GB)
```

If any of this fails and the AI cannot fix it without changing a version, tell Xilu: a different package version is
a disclosed deviation.

## 2. Data and question pools (CPU, 5 minutes)

```bash
export SCALE=8b && source chv/ice/scale.sh && echo $DATA     # ~/scratch/chv_data_8b
sbatch --export=ALL chv/ice/setup_cpu.sbatch                 # Search-R1 parquet + question pools into $DATA
# when it has finished (slurm-chv-data-*.out ends with SETUP_AND_DATA_DONE):
cmp $DATA/chv/splits.json results/banks/splits.json && echo SAME_POOLS
```

`SAME_POOLS` must print. If `cmp` reports a difference, stop and tell Xilu: the question pools must be identical to
the 1.7B run.

## 3. Phase 1: warm start, pi_0, R pilot, training bank, profile (about 12-20 GPU-hours)

```bash
SCALE=8b PHASE=warmstart bash chv/ice/submit_scale.sh
squeue -u $USER                                               # 6 chained jobs: smoke, wsdata, sft, bank-pilot, bank-train, profile
```

Each job writes `slurm-chv8b-<step>-<id>.out` in the repository root. Checks:

| After | Check |
|---|---|
| smoke | the log ends with `SMOKE_OK` |
| wsdata | `$DATA/chv/sft/stats.json` exists (about 900 SFT examples; the annotator Qwen3-8B is also the base model at this scale, fixed in PLAN.md Sec. 2) |
| sft | `$DATA/models/qwen3-8b-chv-sft/config.json` exists |
| bank-pilot | `$DATA/chv/banks/r_choice.json` exists; note R and "reliable" |
| bank-train | `$DATA/chv/banks/train.jsonl` exists; up to 640 lines (`wc -l`). Questions where pi_0 never searches before answering are excluded and listed in `train.exclusions.json` (PLAN.md Amendment A1): expected, not a failure |
| profile | `$DATA/chv/runs/writer_chv_s17_profile/update_5/` exists |

If a job fails, read its log. For an infrastructure failure, resubmit from that step:
`SCALE=8b PHASE=warmstart START_AT=<step> bash chv/ice/submit_scale.sh`, where the steps are smoke, wsdata, sft,
pilot, train and profile. An OOM in `sft` on two H200 is fixed with four GPUs: in `chv/ice/scale.sh` (case `8b`) set
`SFT_NPROC=4` and `SFT_RES=(--gres=gpu:h100:4 -t 04:00:00 --mem=200G)`. That is an infrastructure change; commit it and tell Xilu.

The SFT job keeps only the last epoch checkpoint, and pi_0 is a hard link to it. Once pi_0 exists, remove the
checkpoint directory (frees nothing while the hard link exists, but leaves one copy):

```bash
ls $DATA/models/outputs/sft/ && rm -rf $DATA/models/outputs/sft/*/global_step_*
```

## 4. Budget check (PLAN.md Sec. 3), then commit

```bash
SCALE=8b STEP=warmstart bash chv/ice/collect_scale.sh       # copies into results/scale_8b/ and prints the projection
```

The table ends with `GO` or `OVER BUDGET OR JOB LIMIT`. It also prints `WRITER_LINKS=<n>`, the links each writer
run needs. Then:

```bash
echo "GO $(date -I) WRITER_LINKS=<n> fallback=none" > $DATA/chv/scale_go.txt
git add results/scale_8b && git commit -m "Scale 8B: warm start, pilot, training bank, profile" && git push -u origin scale-8b
```

If it says OVER BUDGET, do not continue. Send the table to Xilu: the fallback order is fixed in PLAN.md Sec. 3 and
is recorded in `scale_go.txt`.

## 5. Phase 2: dev and audit banks, 8 writer runs, dev analyses (most of the compute)

```bash
SCALE=8b PHASE=main WRITER_LINKS=<n from step 4> bash chv/ice/submit_scale.sh
```

This submits, chained, with at most two jobs at a time:
1. the dev and audit banks;
2. the writers in four pairs: CHV s17 + s29; CHV s43 + likelihood s17; likelihood s29 + s43; same-question +
   trajectory. Each run is a chain of links that resumes from its checkpoint;
3. then the dev HA report, the controls, the answer-masked diagnostic and the power simulation.

Progress (updates done per run; 100, or 50 for same_question and trajectory):

```bash
for r in $DATA/chv/runs/writer_*; do echo "$(basename $r) $(tail -1 $r/log.jsonl 2>/dev/null | cut -c1-14)"; done
```

Do not open `$DATA/chv/banks/audit.jsonl` or compute anything from it. Its labels are only used by the audit job.

The links of a run are chained with `afterany`: if one link fails for an infrastructure reason, the next one
resumes from the checkpoint (every 5 updates). If a run is still unfinished after its last link (its last log line
shows fewer than 100 or 50 updates), do two things:
1. submit more links, which resume: `SCALE=8b PHASE=writer MODE=<mode> SEED=<seed> bash chv/ice/submit_scale.sh`.
2. once all eight runs are finished, cancel the pending analyses (`squeue -u $USER` then `scancel <ids of
   eval-dev, controls, masked, power>`) and resubmit them: `SCALE=8b PHASE=main START_AT=dev bash chv/ice/submit_scale.sh`.

## 6. Collect and commit the dev results (before the audit)

When `$DATA/chv/eval/post_audit_power/power_dev_f1.json` exists:

```bash
SCALE=8b STEP=dev bash chv/ice/collect_scale.sh
$ENVS/sdar/bin/python -m chv.scripts.scale_tables --results results --out /tmp/$USER-scale.md && cat /tmp/$USER-scale.md   # look, do not commit
git add results/scale_8b && git commit -m "Scale 8B: writers and dev analyses (before audit)" && git push
```

## 7. Phase 3: the audit (once)

Only after step 6 is pushed:

```bash
echo "audit go $(date -I) after commit $(git rev-parse --short HEAD)" > $DATA/chv/scale_audit_go.txt
SCALE=8b PHASE=audit bash chv/ice/submit_scale.sh
```

When `$DATA/chv/eval/scale_audit/DONE` exists:

```bash
SCALE=8b STEP=audit bash chv/ice/collect_scale.sh
$ENVS/sdar/bin/python -m chv.scripts.scale_tables --results results --out /tmp/$USER-scale.md && cat /tmp/$USER-scale.md
git add results/scale_8b && git commit -m "Scale 8B: audit" && git push
```

Then open a pull request from `scale-8b` into `project` on GitHub and tell Xilu.

If the audit job fails before writing any report, tell Xilu before resubmitting. It refuses to start while
`$DATA/chv/eval/scale_audit` exists, and only Xilu decides whether a failed attempt may be removed.

## 8. Reference

| | |
|---|---|
| Settings of this scale | `chv/ice/scale.sh` (`SCALE=8b`): base Qwen/Qwen3-8B, `DATA=~/scratch/chv_data_8b`, writers 1 x H200 with 12 h links, SFT 2 x H200 (FSDP) |
| All job ids | `$DATA/logs/scale_jobs.txt` |
| Committed results | `results/scale_8b/` (layout of the 1.7B `results/`). `results/SCALE_TABLES.md` is regenerated by Xilu after both branches are merged |
| Weights | stay in `$DATA/models` and `$DATA/chv/runs`; Xilu archives them later |
