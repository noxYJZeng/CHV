# Counterfactually Verified Hindsight (CHV)

**Learning skills for search agents from the returns of alternative actions.**
CSE 8803 LLM Agents course project, Georgia Tech, Fall 2026. Xilu Zeng, Jiawen Chen, Guohuan Feng.

Hindsight self-distillation methods such as [SEED](https://github.com/jinyangwu/SEED) let a writer model turn a
finished episode into a short *skill*, then treat "the skill makes this action more likely" as "this action is
better". CHV tests that assumption directly. We train the skill writer with a counterfactual reward: at a decision
state we sample sibling actions, measure each one's return by rolling it out, and reward a skill when it shifts the
frozen policy toward the siblings that actually did better. A preregistered audit on held-out questions then asks
whether the trained writer's skills rank actions better than the untrained (SFT) writer's.

## Submission

| Deliverable | Link |
|---|---|
| Final report (PDF) | submitted on Canvas (Final Project Submission) |
| Video presentation (10 min) | [Watch on Georgia Tech MediaSpace](https://mediaspace.gatech.edu/media/Group+8+Video/1_yhyd5q5b) |
| Code (this repository, public) | https://github.com/noxYJZeng/CHV (default branch `project`) |
| Trained writer adapters (14 LoRA runs, 0.9 GB) | [YJZENG/chv-writers-qwen3-1.7b](https://huggingface.co/YJZENG/chv-writers-qwen3-1.7b) |
| Warm-start policy pi_0 (bf16, 3.8 GB) | [YJZENG/chv-pi0-qwen3-1.7b](https://huggingface.co/YJZENG/chv-pi0-qwen3-1.7b) |
| Original fp32 weights with SHA-256 manifest (8.5 GB) | GitHub release [`weights`](https://github.com/noxYJZeng/CHV/releases/tag/weights) |
| Setup and exact commands, including the headline number | [Reproduce](#reproduce) below |
| All links on one page (PDF) | [`chv/docs/submission_links.pdf`](chv/docs/submission_links.pdf) |

![Method overview: (a) fork and roll out, (b) train the writer, (c) audit the ordering](paper/figures/fig_method.png)

## Result

| | Hindsight alignment, CHV minus SFT writer |
|---|---|
| Preregistered audit (Qwen3-1.7B, 300 held-out states, opened once) | **−0.016**, 95% CI [−0.035, −0.0001]: evidence of harm (small) |
| Replication with a corrected training bank | −0.017 [−0.031, −0.004]: same decision |
| Label-leaking positive control (can the measure detect an effect?) | +0.083 [+0.024, +0.112]: yes |
| CHV training reward over 100 updates | about 0 in every seed |

Training the writer on counterfactual returns did not make its skills rank actions better. The writer never learned
its reward, while the measurement itself can detect effects of the hypothesised size. Reruns with Qwen3-4B and
Qwen3-8B were not usable tests (the positive control fails at 4B; the 8B warm-start policy emits no parsable action
for 77% of siblings). Policy training, the proposal's conditional follow-up, was not run because the preregistered
dev gate was not met. Full write-up: [`chv/RESULTS.md`](chv/RESULTS.md).

## Documentation and results

| What | Where |
|---|---|
| Setup, every job, and how each number was produced | [`chv/README.md`](chv/README.md) |
| Complete results and generated tables | [`chv/RESULTS.md`](chv/RESULTS.md), [`results/TABLES.md`](results/TABLES.md), scale runs [`results/SCALE_TABLES.md`](results/SCALE_TABLES.md) |
| Report tables, figures and examples | [`paper/`](paper/README.md) |

## Reproduce

All commands run from the top-level folder of the extracted zip (or a clone of this repository). The steps below
need only a CPU and no external data: the fork banks with their rolled-out returns and every writer's per-sibling
scores are included in `results/`.

**1. Setup** (Python 3.14.2 was used to verify these steps in a fresh virtual environment):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-cpu.txt
```

**2. Headline number** (preregistered audit, 300 held-out states, CHV writers vs SFT writer; about 15 seconds):

```bash
python -m chv.scripts.analyze_ha --bank results/banks/audit.jsonl \
    --deltas results/audit_final/primary/deltas.jsonl \
    --chv chv_s17 chv_s29 chv_s43 --baseline sft --returns f1 --out headline.json
python -c "import json; d=json.load(open('headline.json')); print(round(d['delta_ha'], 4), [round(x, 4) for x in d['ci95']], d['decision'])"
```

Expected output: `-0.0161 [-0.0346, -0.0001] evidence_of_harm`, i.e. ΔHA = −0.016, 95% CI [−0.035, −0.0001].

**3. Every other reported number** (calibration, secondary and sensitivity analyses, diagnostics, dev, the
replication −0.017 and the positive control +0.083), each recomputed and compared with the committed report, then
all tables and figures regenerated (about 10–20 minutes; prints `same <file>` or `DIFF <file>` for each report):

```bash
bash chv/reproduce_analysis.sh
```

In a fresh environment built from `requirements-cpu.txt`, 73 of 74 reports and `results/TABLES.md` match exactly.
The one exception is `results/audit_final/knn/report_audit.json`, an exploratory kNN skill-selection diagnostic that
is not part of the headline or the report's tables: its values move in the third decimal across software
environments (the committed file is from the cluster environment), its conclusions do not change, and the script
therefore ends with `SOME REPORTS DIFFER`.

**4. Tests:** `python -m pytest tests_chv -q` (the `need_space` tests are skipped off Linux).

### Models

Checkpoints are not in the zip; they are on the Hugging Face Hub (links in [Submission](#submission)):

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel  # pip install peft

base = AutoModelForCausalLM.from_pretrained("YJZENG/chv-pi0-qwen3-1.7b", torch_dtype="bfloat16")
writer = PeftModel.from_pretrained(base, "YJZENG/chv-writers-qwen3-1.7b", subfolder="writer_chv_s17")
```

Writer subfolders: `writer_chv_s{17,29,43}` (CHV), `writer_likelihood_s{17,29,43}` (likelihood gain),
`writer_same_question_s17` and `writer_trajectory_s17` (ablations), and the same six CHV / likelihood writers
retrained on the corrected bank with suffix `_fixbank` (replication).

### Full pipeline with GPUs (external data)

Regenerating the fork banks and retraining the writers needs GPUs, a retriever and external data. We ran it on
Georgia Tech's ICE cluster (Slurm, one H100 or H200 per job, 40 GPU-hours in total).

1. **Environments** (SEED's, see [`SEED_README.md`](SEED_README.md), "Installation" and "Search-Based QA"):
   a training environment (Python 3.12, `vllm==0.11.0`, `pip install -e .`, plus `peft`) and a separate retriever
   environment (`faiss-gpu==1.8.0`, `torch==2.6.0`, `pyserini`, `fastapi`, `uvicorn`). Exact versions are in
   `paper/tables/software.csv`.
2. **Retrieval corpus and index** (Search-R1 wiki-18 with an E5 flat index; the E5 encoder
   `intfloat/e5-base-v2` downloads from the Hub on first use):
   ```bash
   python examples/search/searchr1_download.py --local_dir $SEARCHR1_DIR
   cat $SEARCHR1_DIR/part_* > $SEARCHR1_DIR/e5_Flat.index
   gzip -d $SEARCHR1_DIR/wiki-18.jsonl.gz
   ```
3. **Questions** (NQ + HotpotQA from Search-R1, then our disjoint train / dev / audit pools):
   `bash chv/ice/prepare_data.sh` (runs `examples/data_preprocess/preprocess_search_r1_dataset.py` and `chv.splits`;
   the resulting split is committed as `results/banks/splits.json`).
4. **Paths:** set `DATA`, `SEARCHR1_DIR`, `PY_CHV`, `PY_RET` and `PI0` in `chv/ice/config.sh` (`PI0` can point to a
   download of `YJZENG/chv-pi0-qwen3-1.7b` to skip the warm start).
5. **Jobs:** the ordered list of Slurm jobs (warm start, fork banks, writer training, dev, the one-time audit, the
   replication), with what each writes and where the committed copy is, is in
   [`chv/README.md`](chv/README.md), section "B. Full pipeline".

## Repository layout

| Path | Content |
|---|---|
| `chv/` | Our code: fork banks, the CHV writer trainer, scoring, hindsight alignment, analyses, Slurm jobs (`chv/ice/`), plans and result documents |
| `results/` | Raw results: banks with continuation returns, per-sibling scores, every report, figures, compute accounting |
| `paper/` | Tables (LaTeX and CSV), figures and qualitative examples for the report |
| `tests_chv/` | Tests of our code |
| everything else | SEED's code (search environment, prompts, SFT recipe, verl), unchanged except one launcher line in `scripts/sft/_common/trainer.sh` (`torchrun` → `python -m torch.distributed.run`) |

## Acknowledgements and license

Built on [SEED](https://github.com/jinyangwu/SEED) (Wu et al., arXiv 2607.14777, commit `2cf2fad`), whose
original README is kept in [`SEED_README.md`](SEED_README.md). SEED is released under the MIT license
([`LICENSE`](LICENSE)) and includes code from verl under Apache-2.0 ([`Notice.txt`](Notice.txt)). We use the
Search-R1 retrieval setting and Qwen3 models. AI assistance (Claude) was used to write this code and is disclosed in
the report.
