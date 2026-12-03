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
| Video presentation (10 min) | link on page 1 of the report |
| Code (this repository, public) | https://github.com/noxYJZeng/CHV (default branch `project`) |
| Trained writer adapters (14 LoRA runs, 0.9 GB) | [YJZENG/chv-writers-qwen3-1.7b](https://huggingface.co/YJZENG/chv-writers-qwen3-1.7b) |
| Warm-start policy pi_0 (bf16, 3.8 GB) | [YJZENG/chv-pi0-qwen3-1.7b](https://huggingface.co/YJZENG/chv-pi0-qwen3-1.7b) |
| Original fp32 weights with SHA-256 manifest (8.5 GB) | GitHub release [`weights`](https://github.com/noxYJZeng/CHV/releases/tag/weights) |
| How to reproduce every number | [Reproduce](#reproduce) below and [`chv/README.md`](chv/README.md) |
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

Every reported analysis, recomputed on CPU from the committed fork banks and per-sibling scores and compared with
the committed reports (about 10–20 minutes):

```bash
git clone https://github.com/noxYJZeng/CHV && cd CHV
pip install numpy torch transformers omegaconf pandas
bash chv/reproduce_analysis.sh
```

Tests: `python -m pytest tests_chv -q`. The full GPU pipeline (warm start, fork banks, writer training, dev, the
one-time audit) is a chain of Slurm jobs in `chv/ice/`, listed in order in [`chv/README.md`](chv/README.md).

Loading a trained writer:

```python
from transformers import AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("YJZENG/chv-pi0-qwen3-1.7b", torch_dtype="bfloat16")
writer = PeftModel.from_pretrained(base, "YJZENG/chv-writers-qwen3-1.7b", subfolder="writer_chv_s17")
```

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
