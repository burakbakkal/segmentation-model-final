#!/usr/bin/env bash
set -uo pipefail

ROOT="${1:-/tmp/bcss_vistapath_current_official_40x_2048_overlap256_19class_spaces_nobbox_20260922}"
PYTHON=/tmp/vistapath_current_env/bin/python
REPO=/tmp/experimentalThesisRepo/external/VISTA-PATH
CHECKPOINT=/tmp/vistapath_current_checkpoints/pytorch_model.bin
IMAGE_DIR=/tmp/datasets/BCSS/raw/bcss_0p25mpp/images
OUTPUT_DIR="$ROOT/official_40x"

classes=(
  "tumor"
  "stroma"
  "lymphocytic infiltrate"
  "necrosis or debris"
  "glandular secretions"
  "blood"
  "metaplasia NOS"
  "fat"
  "plasma cells"
  "other immune infiltrate"
  "mucoid material"
  "normal acinus or duct"
  "lymphatics"
  "nerve"
  "skin adnexa"
  "blood vessel"
  "angioinvasion"
  "dcis"
  "other tissue"
)

ranges=("0:0:38" "1:38:76" "2:76:114" "3:114:151")
mkdir -p "$OUTPUT_DIR" "$ROOT/logs"

if find "$OUTPUT_DIR" -maxdepth 1 -type f | grep -q .; then
  echo "Refusing to start: output directory is not empty: $OUTPUT_DIR" >&2
  exit 2
fi

start_unix=$(date +%s)
printf '%s\n' "$start_unix" > "$ROOT/started_unix.txt"

pids=()
gpus=()
for spec in "${ranges[@]}"; do
  IFS=: read -r gpu start end <<< "$spec"
  (
    cd "$REPO" || exit 1
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -u inference.py \
      --image_dir "$IMAGE_DIR" \
      --infer_vis_dir "$OUTPUT_DIR" \
      --checkpoint_file "$CHECKPOINT" \
      --class_names "${classes[@]}" \
      --crop_size 2048 \
      --overlap 256 \
      --bbx_random 1 \
      --batch_size 16 \
      --num_workers 8 \
      --start_index "$start" \
      --end_index "$end" \
      --save_mask
  ) > "$ROOT/logs/gpu${gpu}.log" 2>&1 &
  pids+=("$!")
  gpus+=("$gpu")
  printf 'GPU %s PID %s images [%s, %s)\n' "$gpu" "$!" "$start" "$end"
done

overall_rc=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    rc=0
  else
    rc=$?
    overall_rc=1
  fi
  printf '%s\n' "$rc" > "$ROOT/gpu${gpus[$i]}.exit"
done

end_unix=$(date +%s)
printf '%s\n' "$end_unix" > "$ROOT/finished_unix.txt"
printf '%s\n' "$((end_unix - start_unix))" > "$ROOT/wall_seconds.txt"
printf 'Finished with rc=%s in %s seconds\n' "$overall_rc" "$((end_unix - start_unix))"
exit "$overall_rc"
