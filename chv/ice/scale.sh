# Settings of the model-scale extension (chv/scale/PLAN.md). Sourced by chv/ice/submit_scale.sh and
# chv/ice/collect_scale.sh with SCALE=4b|8b; the exported variables reach every job (sbatch exports the environment)
# and take precedence over the defaults in chv/ice/config.sh. Only the base model, the data directory and the
# GPU resources differ between scales; every experimental setting is the one of the 1.7B experiment.
case "${SCALE:?set SCALE=4b or 8b}" in
  4b) export BASE_MODEL=Qwen/Qwen3-4B
      SFT_RES=(--gres=gpu:h200:1 -t 06:00:00); export SFT_NPROC=1
      WRITER_RES=(--gres=gpu:h100:1 -t 08:00:00); WRITER_LINKS=${WRITER_LINKS:-2}
      EVAL_RES=(--gres=gpu:h100:1 -t 08:00:00)
      BANK_RES=(-t 12:00:00) ;;
  8b) export BASE_MODEL=${SCALE_BASE_MODEL:-Qwen/Qwen3-8B}
      SFT_RES=(--gres=gpu:h200:2 -t 06:00:00 --mem=200G); export SFT_NPROC=2
      WRITER_RES=(--gres=gpu:h200:1 -t 12:00:00 --mem=160G); WRITER_LINKS=${WRITER_LINKS:-3}
      EVAL_RES=(--gres=gpu:h200:1 -t 12:00:00 --mem=160G)
      BANK_RES=(-t 16:00:00) ;;
  *) echo "SCALE must be 4b or 8b"; return 1 2>/dev/null || exit 1 ;;
esac
export DATA=${SCALE_DATA:-$HOME/scratch/chv_data_$SCALE}
export PI0=$DATA/models/qwen3-$SCALE-chv-sft
export RETURNS=f1                   # Amendment 1, as in the 1.7B experiment
export ANNOTATOR_MODEL=${SCALE_ANNOTATOR_MODEL:-Qwen/Qwen3-8B}  # warm-start annotator, the same for every scale
# Nodes that failed CHV jobs before (infrastructure); excluded for every job.
EXCLUDE=(--exclude=atl1-1-03-013-3-0,atl1-1-03-017-16-0,atl1-1-03-018-2-0)
