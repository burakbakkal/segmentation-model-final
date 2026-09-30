#!/usr/bin/env bash
set -u

ROOT="${1:-/tmp/camelyon17_hybrid_fullram_png_median_patient016_20260923}"
REPOSITORY="${REPOSITORY:-/tmp/experimentalThesisRepo}"
PYTHON="${PYTHON:-/tmp/segmentation_env/bin/python}"
SOURCE_WSI="${SOURCE_WSI:-/tmp/datasets/CAMELYON17/raw/images/patient_016_node_1.tif}"
INPUT="$ROOT/input"
JOB="$ROOT/CAMELYON17"

mkdir -p "$INPUT"
ln -sfn "$SOURCE_WSI" "$INPUT/patient_016_node_1.tif"
cd "$REPOSITORY"

if [[ -f /sys/fs/cgroup/memory.current ]]; then
  cgroup_memory_file=/sys/fs/cgroup/memory.current
else
  cgroup_memory_file=/sys/fs/cgroup/memory/memory.usage_in_bytes
fi
baseline_cgroup=$(cat "$cgroup_memory_file")
baseline_available_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
start_nanoseconds=$(date +%s%N)

"$PYTHON" -m SegmentationModel.inference.infer \
  --patch_encoder_ckpt_path "$REPOSITORY/checkpoints/conch/pytorch_model.bin" \
  --prompt-set-path "$REPOSITORY/SegmentationModel/input/prompt_sets/dataset_prompt_sets/CAMELYON17_prompt_set.json" \
  --wsi_dir "$INPUT" \
  --wsi_ext .tif \
  --segmenter hest \
  --seg_conf_thresh 0.4 \
  --overlap 0 \
  --gpu 0 \
  --batch_size 64 \
  --seg_batch_size 64 \
  --feat_batch_size 64 \
  --max_workers 4 \
  --vistapath-checkpoint /tmp/vistapath_current_checkpoints/pytorch_model.bin \
  --vistapath-repository "$REPOSITORY/external/VISTA-PATH" \
  --vistapath-execution-mode batched-official \
  --vistapath-batch-size 16 \
  --fine-segmentation-target-classes "normal tissue" tumor \
  --general-routing-rule-combination union \
  --disagreeing-neighbors-lower-threshold 1 \
  --target-class-probability-lower-threshold tumor 0.5 \
  --maximum-percentage-for-fine-segmentation 1 \
  --maximum-number-for-fine-segmentation 500 \
  --fine-segmentation-empty-area-label 0 \
  --mask-output-format png \
  --tif-mask-output 20x 40x \
  --job_dir "$JOB" > "$ROOT/inference.log" 2>&1 &

pid=$!
peak_cgroup=$baseline_cgroup
peak_tree_kib=0
peak_used_from_meminfo_kib=0
samples=0

while kill -0 "$pid" 2>/dev/null; do
  current=$(cat "$cgroup_memory_file")
  if (( current > peak_cgroup )); then
    peak_cgroup=$current
  fi
  tree_kib=$(ps -eo pid=,ppid=,rss= | awk -v root="$pid" '
    { parent[$1]=$2; rss[$1]=$3 }
    END {
      total=0
      for (process in parent) {
        ancestor=process
        while (ancestor != "" && ancestor != 0 && ancestor != 1) {
          if (ancestor == root) {
            total += rss[process]
            break
          }
          ancestor=parent[ancestor]
        }
      }
      print total+0
    }
  ')
  if (( tree_kib > peak_tree_kib )); then
    peak_tree_kib=$tree_kib
  fi
  available_kib=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
  used_delta_kib=$((baseline_available_kib - available_kib))
  if (( used_delta_kib > peak_used_from_meminfo_kib )); then
    peak_used_from_meminfo_kib=$used_delta_kib
  fi
  samples=$((samples + 1))
  sleep 0.25
done

wait "$pid"
status=$?
end_nanoseconds=$(date +%s%N)
end_cgroup=$(cat "$cgroup_memory_file")
wall_seconds=$(awk -v start="$start_nanoseconds" -v end="$end_nanoseconds" \
  'BEGIN {printf "%.6f", (end-start)/1000000000}')
{
  echo "exit_code=$status"
  echo "wall_seconds=$wall_seconds"
  echo "sample_interval_seconds=0.25"
  echo "samples=$samples"
  echo "baseline_cgroup_bytes=$baseline_cgroup"
  echo "cgroup_memory_file=$cgroup_memory_file"
  echo "peak_cgroup_bytes=$peak_cgroup"
  echo "peak_cgroup_increase_bytes=$((peak_cgroup - baseline_cgroup))"
  echo "end_cgroup_bytes=$end_cgroup"
  echo "peak_process_tree_rss_kib=$peak_tree_kib"
  echo "baseline_memavailable_kib=$baseline_available_kib"
  echo "maximum_memavailable_drop_kib=$peak_used_from_meminfo_kib"
} > "$ROOT/ram_summary.txt"

exit "$status"
