#!/usr/bin/env bash
: <<'DOCUMENTATION'
Download the 50 annotated CAMELYON17 WSIs and their official raster masks.

The default output layout is:

  SegmentationModel/datasets/CAMELYON17/
  ├── annotated_slide_stems.txt
  └── raw/
      ├── images/<slide>.tif
      └── masks/<slide>_mask.tif

The public AWS bucket requires no AWS account or credentials. Existing files
with matching S3 size and timestamp are skipped by ``aws s3 sync``.
DOCUMENTATION

set -euo pipefail

SCRIPT_DIRECTORY="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd -- "$SCRIPT_DIRECTORY/../../.." && pwd)"
DEFAULT_DATASET_ROOT="$REPOSITORY_ROOT/SegmentationModel/datasets/CAMELYON17"
DATASET_ROOT="$DEFAULT_DATASET_ROOT"
S3_ROOT="s3://camelyon-dataset/CAMELYON17"
AWS_REGION="us-west-2"
DRY_RUN=0
VERIFY_MD5=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Download the 50 CAMELYON17 WSIs with official polygon annotations and their
corresponding raster masks from the public CAMELYON AWS bucket.

Options:
  --destination PATH  Dataset root. Default:
                      $DEFAULT_DATASET_ROOT
  --dry-run           Show which S3 objects would be downloaded.
  --verify-md5        Verify all downloaded WSIs and masks using the official
                      CAMELYON17 checksum manifest. This rereads every file.
  -h, --help          Show this help message.
EOF
}

while (($#)); do
    case "$1" in
        --destination)
            if (($# < 2)); then
                echo "Error: --destination requires a path." >&2
                exit 2
            fi
            DATASET_ROOT="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --verify-md5)
            VERIFY_MD5=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if ! command -v aws >/dev/null 2>&1; then
    echo "Error: AWS CLI v2 is required but 'aws' was not found on PATH." >&2
    echo "Installation instructions: https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html" >&2
    exit 1
fi

readarray -t SLIDE_STEMS <<'EOF'
patient_004_node_4
patient_009_node_1
patient_010_node_4
patient_012_node_0
patient_015_node_1
patient_015_node_2
patient_016_node_1
patient_017_node_1
patient_017_node_2
patient_017_node_4
patient_020_node_2
patient_020_node_4
patient_021_node_3
patient_022_node_4
patient_024_node_1
patient_024_node_2
patient_034_node_3
patient_036_node_3
patient_038_node_2
patient_039_node_1
patient_040_node_2
patient_041_node_0
patient_042_node_3
patient_044_node_4
patient_045_node_1
patient_046_node_3
patient_046_node_4
patient_048_node_1
patient_051_node_2
patient_052_node_1
patient_060_node_3
patient_061_node_4
patient_062_node_2
patient_064_node_0
patient_066_node_2
patient_067_node_4
patient_068_node_1
patient_072_node_0
patient_073_node_1
patient_075_node_4
patient_080_node_1
patient_081_node_4
patient_086_node_0
patient_086_node_4
patient_087_node_0
patient_088_node_1
patient_089_node_3
patient_092_node_1
patient_096_node_0
patient_099_node_4
EOF

if ((${#SLIDE_STEMS[@]} != 50)); then
    echo "Internal error: expected 50 annotated slide stems, found ${#SLIDE_STEMS[@]}." >&2
    exit 1
fi

RAW_ROOT="$DATASET_ROOT/raw"
IMAGES_DIRECTORY="$RAW_ROOT/images"
MASKS_DIRECTORY="$RAW_ROOT/masks"
MANIFEST_PATH="$DATASET_ROOT/annotated_slide_stems.txt"
mkdir -p "$IMAGES_DIRECTORY" "$MASKS_DIRECTORY"
printf '%s\n' "${SLIDE_STEMS[@]}" > "$MANIFEST_PATH"

IMAGE_FILTERS=(--exclude "*")
MASK_FILTERS=(--exclude "*")
for stem in "${SLIDE_STEMS[@]}"; do
    IMAGE_FILTERS+=(--include "${stem}.tif")
    MASK_FILTERS+=(--include "${stem}_mask.tif")
done

AWS_OPTIONS=(--no-sign-request --region "$AWS_REGION")
if ((DRY_RUN)); then
    AWS_OPTIONS+=(--dryrun)
fi

echo "CAMELYON17 annotated-slide downloader"
echo "Source:      $S3_ROOT"
echo "Destination: $DATASET_ROOT"
echo "Slides:      ${#SLIDE_STEMS[@]}"
echo
echo "Downloading WSIs..."
aws s3 sync \
    "$S3_ROOT/images/" \
    "$IMAGES_DIRECTORY/" \
    "${IMAGE_FILTERS[@]}" \
    "${AWS_OPTIONS[@]}"

echo
echo "Downloading masks..."
aws s3 sync \
    "$S3_ROOT/masks/" \
    "$MASKS_DIRECTORY/" \
    "${MASK_FILTERS[@]}" \
    "${AWS_OPTIONS[@]}"

if ((DRY_RUN)); then
    echo
    echo "Dry run complete; no dataset files were downloaded."
    exit 0
fi

missing=0
for stem in "${SLIDE_STEMS[@]}"; do
    image="$IMAGES_DIRECTORY/${stem}.tif"
    mask="$MASKS_DIRECTORY/${stem}_mask.tif"
    if [[ ! -s "$image" ]]; then
        echo "Missing or empty WSI: $image" >&2
        missing=$((missing + 1))
    fi
    if [[ ! -s "$mask" ]]; then
        echo "Missing or empty mask: $mask" >&2
        missing=$((missing + 1))
    fi
done
