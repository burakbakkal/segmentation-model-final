#!/usr/bin/env bash
set -euo pipefail

ROOT="${1:-/tmp/bcss_hybrid_current_19class_union_dn5_attn09770_ent01057_tumor00001_cap25_context224_20260929}"
REPO=/tmp/experimentalThesisRepo
PYTHON=/tmp/segmentation_env/bin/python
PROMPTS=/tmp/bcss_conch_only_19class_20x_224px_zero_overlap_20260922/prompt_set.json
CONCH=/tmp/experimentalThesisRepo/checkpoints/conch/pytorch_model.bin
VISTA_REPO=/tmp/experimentalThesisRepo/external/VISTA-PATH
VISTA_CHECKPOINT=/tmp/vistapath_current_checkpoints/pytorch_model.bin
IMAGES=/tmp/datasets/BCSS/raw/bcss_0p5mpp/images

if [[ -e "$ROOT" ]]; then
  echo "Refusing to overwrite existing output: $ROOT" >&2
  exit 2
fi
mkdir -p "$ROOT"
date +%s > "$ROOT/started_unix.txt"

cd "$REPO"
set +e
PYTHONPATH="$REPO" "$PYTHON" -u -m SegmentationModel.inference.infer \
  --patch_encoder_ckpt_path "$CONCH" \
  --prompt-set-path "$PROMPTS" \
  --vistapath-checkpoint "$VISTA_CHECKPOINT" \
  --vistapath-repository "$VISTA_REPO" \
  --vistapath-execution-mode batched-official \
  --vistapath-source-context-size 224 \
  --wsi_dir "$IMAGES" \
  --wsi_ext .png \
  --reader_type image \
  --assumed-source-mpp 0.5 \
  --gpus 0 1 2 3 \
  --batch_size 64 \
  --seg_batch_size 64 \
  --feat_batch_size 64 \
  --vistapath-batch-size 1 \
  --segmenter hest \
  --seg_conf_thresh 0.4 \
  --overlap 0 \
  --candidate-min-softmax-probability 0 \
  --candidate-max-classes 19 \
  --general-routing-rule-combination union \
  --disagreeing-neighbors-lower-threshold 5 \
  --attention-entropy-upper-threshold 0.9770 \
  --softmax-probabilities-entropy-lower-threshold 0.1057 \
  --target-class-probability-lower-threshold tumor 0.0001 \
  --maximum-number-for-fine-segmentation 25 \
  --fine-segmentation-empty-area-label 0 \
  --mask-output-format png \
  --tif-mask-output 20x \
  --job_dir "$ROOT" \
  > "$ROOT/inference.log" 2>&1
rc=$?
set -e

date +%s > "$ROOT/finished_unix.txt"
printf '%s\n' "$rc" > "$ROOT/exit_code.txt"
start=$(<"$ROOT/started_unix.txt")
end=$(<"$ROOT/finished_unix.txt")
printf '%s\n' "$((end-start))" > "$ROOT/wall_seconds.txt"
exit "$rc"
