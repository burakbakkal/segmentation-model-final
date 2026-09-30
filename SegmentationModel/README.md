# Selective CONCH + VISTA-Path WSI Segmentation

This repository provides an inference-only, coarse-to-fine pathology segmentation pipeline for whole-slide images (WSIs). It combines:

1. the repository-owned modified TRIDENT code for WSI reading, HEST tissue detection, and 20x tiling;
2. CONCH v1 for zero-shot classification of retained 224 x 224 patches;
3. deterministic routing rules that select patches requiring finer segmentation; and
4. the current VISTA-Path Swin/Mask2Former model for pixel-level segmentation of the selected regions.

The main command is:

```bash
python -m SegmentationModel.inference.infer
```

This package is intended for research use. Review the licenses and access conditions of CONCH, VISTA-Path, TRIDENT, and every dataset before using or distributing their code, checkpoints, or outputs.

## 1. Pipeline overview

In normal hybrid inference, the pipeline performs the following operations for every WSI:

1. TRIDENT opens the WSI and standardizes extraction to 20x, or 0.5 microns per pixel.
2. HEST detects tissue. The default confidence threshold is `0.4`.
3. The retained tissue is divided into 224 x 224 CONCH patches. The default overlap is zero.
4. CONCH embeds every patch and the configured text prompts. The highest target-class softmax probability becomes the coarse patch label.
5. The pipeline calculates routing evidence, including maximum softmax probability, normalized attention entropy, disagreeing neighbors, normalized softmax entropy, and optional target-class probability.
6. Enabled routing rules select a bounded subset of patches.
7. For each selected patch, VISTA-Path receives a centered source context, 1024 x 1024 at 20x by default. No bounding box is used.
8. VISTA-Path applies its per-class adaptive Otsu thresholds and official categorical merging behavior. Pixels for which no class passes its threshold remain background.
9. Coarse CONCH labels are written first, and successful VISTA-Path masks overwrite their corresponding regions.
10. The pipeline writes per-WSI evidence, masks, visualizations, run metadata, and timing reports.

Two additional modes are available:

- `--coarse-segmentation-only`: run HEST, tiling, and CONCH without routing or VISTA-Path.
- `--fine-segmentation-only`: bypass CONCH and routing, then run VISTA-Path with every configured class on every HEST-retained crop.

## 2. Repository layout

The important paths are:

```text
segmentation-model-final/
├── checkpoints/                  # Downloaded model weights; ignored by Git
│   ├── CONCH/
│   └── VISTA-PATH/
├── external/
│   ├── CONCH/                    # Official CONCH Git submodule
│   ├── VISTA-PATH/               # Official current VISTA-Path Git submodule
│   └── modifiedTRIDENT/          # Repository-owned TRIDENT modifications
└── SegmentationModel/
    ├── common/                   # Shared data/model utilities
    ├── inference/                # Main pipeline implementation
    ├── input/prompt_sets/        # Prompt-set JSON files
    ├── scripts/                  # Dataset and evaluation utilities
    └── requirements.txt
```

`external/OriginalTrident` is retained for comparison with upstream TRIDENT, but inference imports `external/modifiedTRIDENT`. Do not replace `modifiedTRIDENT` with the upstream repository.

## 3. System requirements

Recommended setup:

- Linux;
- Python 3.11;
- an NVIDIA GPU with a compatible CUDA-enabled PyTorch build;
- Git and Git LFS;
- the OpenSlide runtime library; and
- enough local storage for WSIs, checkpoints, intermediate HDF5 files, and output masks.

On Ubuntu or Debian, install the basic system packages with:

```bash
sudo apt update
sudo apt install -y git git-lfs python3-venv libopenslide0 openslide-tools
git lfs install
```

When already logged in as `root`, such as in many RunPod containers, omit `sudo`.

## 4. Clone the project and external model repositories

Clone the main repository:

```bash
cd /path/where/you/want/the/project
git clone https://github.com/burakbakkal/segmentation-model-final.git
cd segmentation-model-final
```

CONCH and VISTA-Path are registered as Git submodules. Initialize only the two repositories required by inference:

```bash
GIT_LFS_SKIP_SMUDGE=1 git submodule update --init --recursive \
  external/CONCH \
  external/VISTA-PATH
```

`GIT_LFS_SKIP_SMUDGE=1` avoids downloading a second VISTA-Path checkpoint into the submodule. Step 6 downloads both checkpoints into the root-level `checkpoints/` directory used by the examples below.

Verify the source checkouts:

```bash
test -f external/CONCH/conch/__init__.py
test -f external/VISTA-PATH/inference.py
test -f external/modifiedTRIDENT/trident/__init__.py
```

If the main project was obtained without Git submodule metadata, the equivalent manual downloads are:

```bash
git clone https://github.com/mahmoodlab/CONCH.git external/CONCH
GIT_LFS_SKIP_SMUDGE=1 \
  git clone https://github.com/zhihuanglab/VISTA-PATH.git external/VISTA-PATH
```

Use either the submodule method or the manual-clone method, not both. The submodule method is preferred because it reproduces the revisions recorded by this repository.

## 5. Create the Python environment and install requirements

Create an isolated virtual environment. This also avoids the `externally-managed-environment` error produced by recent Ubuntu Python installations:

```bash
cd /path/to/segmentation-model-final

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

Install a PyTorch wheel compatible with the machine's GPU driver before installing the remaining requirements. For example, for a machine supported by the official CUDA 12.8 wheels:

```bash
python -m pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128
```

Do not copy that CUDA choice blindly to every machine. Select the appropriate command using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/). A CUDA wheel must support both the installed driver and the GPU architecture.

Now install the project requirements from the repository root:

```bash
python -m pip install -r SegmentationModel/requirements.txt
```

Running this command from the repository root is important: the requirements file installs `external/CONCH` as an editable Python package. VISTA-Path and modified TRIDENT are loaded directly from their repository paths and do not need separate editable installations.

Verify the environment:

```bash
python -c "import torch, openslide, conch; print('torch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print('OpenSlide:', openslide.__library_version__)"
python -m SegmentationModel.inference.infer --help
```

## 6. Download the CONCH and VISTA-Path checkpoints

Create the checkpoint directories:

```bash
mkdir -p checkpoints/CONCH checkpoints/VISTA-PATH
```

The CONCH checkpoint is access-controlled. Sign in to Hugging Face, open the [MahmoodLab/CONCH model page](https://huggingface.co/MahmoodLab/CONCH), and accept its terms before downloading it.

The `huggingface_hub` package is included in `requirements.txt`. Authenticate and download both files with:

```bash
hf auth login

hf download MahmoodLab/CONCH \
  pytorch_model.bin \
  --local-dir checkpoints/CONCH

hf download zhihuanglab/VISTA-PATH \
  pytorch_model.bin \
  --local-dir checkpoints/VISTA-PATH
```

If the `hf` command is unavailable after activating the environment, update its package and retry:

```bash
python -m pip install --upgrade huggingface_hub
```

Verify the downloaded files:

```bash
ls -lh \
  checkpoints/CONCH/pytorch_model.bin \
  checkpoints/VISTA-PATH/pytorch_model.bin

sha256sum \
  checkpoints/CONCH/pytorch_model.bin \
  checkpoints/VISTA-PATH/pytorch_model.bin
```

The checkpoints used when this README was written have these SHA-256 values:

```text
40a9644b9ba0e83a74576e0a5e5f7313599fa9c9cdaf3c20f8a3e271b0e9ae7c  checkpoints/CONCH/pytorch_model.bin
d263cf07ab2ab37deaec54317cd462a5136b7c3807c155417dcfbe9c33e17f19  checkpoints/VISTA-PATH/pytorch_model.bin
```

The first VISTA-Path run also resolves the PLIP, Mask2Former, and SAM base-model assets named by the official VISTA-Path source. Internet access or a populated Hugging Face cache is therefore needed for the first model construction.

## 7. Prepare input WSIs

Place input slides in one directory, for example:

```text
/data/my_slides/
├── case_001.svs
├── case_002.tif
└── case_003.ndpi
```

By default, only top-level files are discovered. Use `--search_nested` for subdirectories. Use `--wsi_ext` with leading dots to restrict formats, for example:

```bash
--wsi_ext .svs .tif .tiff .ndpi
```

The WSI metadata must identify its physical resolution so TRIDENT can extract at 20x/0.5 MPP. If metadata is genuinely absent, provide a correct fallback such as `--assumed-source-mpp 0.25`. Do not guess this value: an incorrect MPP changes the physical field of view seen by both models.

To process only selected slides, provide a CSV through `--custom_list_of_wsis`. It must contain a `wsi` column with paths relative to `--wsi_dir`; an optional `mpp` column can supply per-slide resolution.

## 8. Configure target classes

Exactly one of the following methods must be used:

- provide a complete prompt JSON with `--prompt-set-path`; or
- provide class names, colors, and optional mask values directly on the command line.

### Use an existing prompt set

For CAMELYON17:

```bash
--prompt-set-path SegmentationModel/input/prompt_sets/dataset_prompt_sets/CAMELYON17_prompt_set.json
```

The prompt-set schema is:

```json
{
  "classnames": {
    "normal tissue": {
      "aliases": ["normal tissue"]
    },
    "tumor": {
      "aliases": ["tumor"]
    }
  },
  "templates": [
    "CLASSNAME.",
    "an H&E stained image showing CLASSNAME."
  ],
  "output_mask": {
    "value_to_class": {
      "0": "background",
      "1": "normal tissue",
      "2": "tumor"
    }
  },
  "visualization": {
    "class_colors_rgb": {
      "normal tissue": [60, 133, 194],
      "tumor": [217, 30, 30]
    }
  }
}
```

`aliases` enables prompt ensembling within a class. CONCH combines every alias with every template. Class names must use spaces rather than underscores in JSON. Output values must be unique uint8 integers, and exactly one value must be assigned to `background`.

For meaningful CONCH softmax probabilities and uncertainty routing, configure at least two explicit competing target classes.

### Provide classes directly

The equivalent two-class configuration can be supplied without a JSON file:

```bash
--target-classes "normal tissue" tumor \
--visualization_colors_of_classes 60,133,194 217,30,30 \
--mask_values_of_classes 1 2
```

When mask values are omitted, target classes receive `1, 2, ...` in the given order and background receives `0`. Underscores in command-line class names are converted to spaces. The generated prompt set is saved inside the run output for reproducibility.

## 9. Run the hybrid CONCH + VISTA-Path pipeline

The following CAMELYON17 example implements this selection rule:

> Route patches where disagreeing neighbors >= 1 OR tumor probability >= 0.5, limited to 500 patches per WSI.

It runs both `normal tissue` and `tumor` prompts on every routed VISTA-Path crop, uses HEST 0.4, zero CONCH overlap, CONCH batch size 64, VISTA-Path crop batch size 16, 1024 x 1024 VISTA-Path context, no bounding boxes, and produces a disk-streamed 40x BigTIFF mask.

```bash
cd /path/to/segmentation-model-final
source .venv/bin/activate

python -m SegmentationModel.inference.infer \
  --wsi_dir /data/CAMELYON17/raw/images \
  --wsi_ext .tif \
  --job_dir output/CAMELYON17_hybrid \
  --prompt-set-path SegmentationModel/input/prompt_sets/dataset_prompt_sets/CAMELYON17_prompt_set.json \
  --patch_encoder_ckpt_path checkpoints/CONCH/pytorch_model.bin \
  --vistapath-repository external/VISTA-PATH \
  --vistapath-checkpoint checkpoints/VISTA-PATH/pytorch_model.bin \
  --vistapath-execution-mode batched-official \
  --gpu 0 \
  --segmenter hest \
  --seg_conf_thresh 0.4 \
  --overlap 0 \
  --batch_size 64 \
  --feat_batch_size 64 \
  --vistapath-batch-size 16 \
  --vistapath-source-context-size 1024 \
  --disagreeing-neighbors-lower-threshold 1 \
  --target-class-probability-lower-threshold tumor 0.5 \
  --general-routing-rule-combination union \
  --maximum-number-for-fine-segmentation 500 \
  --fine-segmentation-target-classes "normal tissue" tumor \
  --tif-mask-output 40x \
  --mask-output-format bigtiff \
  --skip_errors
```

Important details:

- `--fine-segmentation-target-classes` forces the named prompts to run for every routed crop, independently of CONCH candidate filtering.
- Without that option, the candidate probability floor defaults to zero and all configured classes are retained unless `--candidate-max-classes` restricts them.
- `batched-official` keeps one VISTA-Path model loaded and batches complete crops while reproducing the official per-crop tissue gate, adaptive thresholding, and categorical merge.
- `official-script` starts the unchanged VISTA-Path `inference.py` separately for every crop. It is substantially slower and cannot use the in-process crop batching optimization.
- No CLI option enables bounding boxes in this pipeline.
- `--skip_errors` records a failed WSI and continues. Omit it if the run should stop on the first failure.

Run `python -m SegmentationModel.inference.infer --help` for every available option.

## 10. Run CONCH only

Use `--coarse-segmentation-only`. VISTA-Path is not loaded, so its checkpoint and repository options may be omitted:

```bash
python -m SegmentationModel.inference.infer \
  --wsi_dir /data/CAMELYON17/raw/images \
  --wsi_ext .tif \
  --job_dir output/CAMELYON17_conch_only \
  --prompt-set-path SegmentationModel/input/prompt_sets/dataset_prompt_sets/CAMELYON17_prompt_set.json \
  --patch_encoder_ckpt_path checkpoints/CONCH/pytorch_model.bin \
  --gpu 0 \
  --segmenter hest \
  --seg_conf_thresh 0.4 \
  --overlap 0 \
  --feat_batch_size 64 \
  --coarse-segmentation-only \
  --tif-mask-output 40x \
  --mask-output-format bigtiff
```

## 11. Run VISTA-Path only

Use `--fine-segmentation-only`. CONCH is not loaded, so `--patch_encoder_ckpt_path` is not required. Every configured text prompt is run for every HEST-retained crop:

```bash
python -m SegmentationModel.inference.infer \
  --wsi_dir /data/CAMELYON17/raw/images \
  --wsi_ext .tif \
  --job_dir output/CAMELYON17_vistapath_only \
  --prompt-set-path SegmentationModel/input/prompt_sets/dataset_prompt_sets/CAMELYON17_prompt_set.json \
  --vistapath-repository external/VISTA-PATH \
  --vistapath-checkpoint checkpoints/VISTA-PATH/pytorch_model.bin \
  --vistapath-execution-mode batched-official \
  --gpu 0 \
  --segmenter hest \
  --seg_conf_thresh 0.4 \
  --fine-segmentation-only \
  --fine-segmentation-only-patch-size 1024 \
  --batch_size 16 \
  --vistapath-batch-size 16 \
  --tif-mask-output 40x \
  --mask-output-format bigtiff
```

Fine-only patch sizes can be `224`, `512`, or `1024` at 20x. The grid always has zero overlap in this mode, and each crop is resized to the VISTA-Path model input resolution of 512 x 512.

## 12. Routing rules and limits

Hybrid inference supports five routing measurements:

| Rule | CLI option | Patch is eligible when | Strength used for ranking |
|---|---|---|---|
| Low highest probability | `--max-probability-upper-threshold T [N]` | highest target probability <= `T` | `1 - highest probability` |
| Narrow attention | `--attention-entropy-upper-threshold T [N]` | normalized attention entropy <= `T` | `1 - normalized attention entropy` |
| Neighbor disagreement | `--disagreeing-neighbors-lower-threshold T [N]` | disagreeing available neighbors >= `T` | disagreeing neighbors / 8 |
| High softmax entropy | `--softmax-probabilities-entropy-lower-threshold T [N]` | normalized class entropy >= `T` | normalized softmax entropy |
| Target-class probability | `--target-class-probability-lower-threshold CLASS T` | that class probability >= `T` | that class probability |

The optional `N` after the first four thresholds is a per-rule cap. It is different from the overall per-WSI cap.

General rules use `union` by default, so satisfying any enabled rule makes a patch eligible. With `intersection`, a patch must satisfy every enabled rule and per-rule caps are ignored.

Overall limits are applied with:

```text
--maximum-number-for-fine-segmentation N
--maximum-percentage-for-fine-segmentation FRACTION
```

If both are provided, the smaller resulting count is used. Under an overall cap, patches are ranked by:

1. number of fulfilled enabled rules, descending;
2. sum of the strengths of only those fulfilled rules, descending; and
3. stored patch order for exact ties.

The selected patch indices are restored to spatial/stored order before processing, while `routing_rank` in the output HDF5 preserves their original priority.

## 13. Batch sizes and multiple GPUs

`--batch_size` defaults to 64 and is inherited by stages without a specific override:

- `--seg_batch_size`: tissue-segmenter batch size;
- `--feat_batch_size`: CONCH crop batch size; and
- `--vistapath-batch-size`: number of complete VISTA-Path crops per forward batch.

All class prompts belonging to one VISTA-Path crop remain together. For the hardware used during development, CONCH 64 and VISTA-Path 16 were practical starting values. Reduce stage-specific batch sizes if CUDA runs out of memory.

For multiple GPUs, replace `--gpu 0` with, for example:

```bash
--gpus 0 1 2 3
```

Complete WSIs are assigned to GPU workers in deterministic round-robin order. A single WSI is not split across GPUs. `--max_workers` is a per-GPU-worker CPU limit, so consider the product of CPU workers and GPU workers.

`--gpu -1` selects CPU execution, but full model inference is generally impractical without a GPU.

## 14. Mask format and memory usage

Select output magnification with:

```bash
--tif-mask-output 20x
--tif-mask-output 40x
--tif-mask-output 20x 40x
```

Despite the historical option name, the file backend is controlled separately:

- `--mask-output-format png` creates one full-resolution uint8 array in RAM and writes a lossless PNG. This is the default, requires zero CONCH overlap, and can need hundreds of gigabytes for very large 40x WSIs.
- `--mask-output-format bigtiff` writes a tiled, compressed BigTIFF incrementally and keeps memory bounded. This is recommended for large slides, overlap, and the provided CAMELYON17 TIFF evaluator.

Both formats are categorical and lossless: pixel values are the integer labels defined by the prompt set, not RGB visualization colors.

## 15. Output structure

For the normal 224-pixel, zero-overlap mode, outputs are written below:

```text
<job_dir>/20x_224px_0px_overlap/segmentation_pipeline_outputs/
```

Fine-only mode uses its selected patch size in that directory name. Important output folders are:

```text
segmentation_pipeline_outputs/
├── h5_files_per_wsi/             # Coordinates, CONCH evidence, routing, and fine masks
├── tif_masks_20x/                # Present when 20x BigTIFF was requested
├── tif_masks_40x/                # Present when 40x BigTIFF was requested
├── png_masks_20x/                # Present when 20x PNG was requested
├── png_masks_40x/                # Present when 40x PNG was requested
├── visualizations_only_colors/   # Compact class-color overview
├── visualizations_overlay/       # Prediction over the WSI thumbnail
├── visualizations_all_merged/    # Combined overview panels
├── timings_per_parent/           # Per-WSI JSON timing reports
├── metadata/run.json             # Run configuration and provenance
└── errors.txt                    # Present when failures were recorded
```

Additional TRIDENT artifacts, including contours, thumbnails, coordinates, features, state, and run summaries, are stored elsewhere under `<job_dir>`.

Each timing JSON separates tissue detection, tiling, CONCH encoding, coarse processing, VISTA-Path processing, mask generation, output writing, and total processing time. The directory contains its own README with exact field definitions.

## 16. Evaluate 40x output masks

### CAMELYON17

The CAMELYON17 evaluator expects categorical TIFF/BigTIFF predictions and references with `0=background`, `1=normal tissue`, and `2=tumor`:

```bash
python SegmentationModel/scripts/dataset_output_evaluation_scripts/CAMELYON17_evaluation/evaluate_camelyon17_40x_predictions.py \
  --predicted-masks output/CAMELYON17_hybrid/20x_224px_0px_overlap/segmentation_pipeline_outputs/tif_masks_40x \
  --ground-truth-masks SegmentationModel/datasets/CAMELYON17/raw/masks \
  --workers 4
```

It pools confusion counts over all matched slides, reports the macro average of pooled normal-tissue and tumor metrics, and separately reports pooled tumor-only Dice, IoU, precision, and recall. It writes:

```text
SegmentationModel/scripts/dataset_output_evaluation_scripts/CAMELYON17_evaluation/performance_summaries/performance_summary.txt
```

Prediction and reference dimensions must match; this evaluator never resizes masks.

### BCSS

```bash
python SegmentationModel/scripts/dataset_output_evaluation_scripts/BCSS_evaluation/evaluate_bcss_40x_predictions.py \
  --predicted-masks /path/to/predicted_40x_masks \
  --ground-truth-masks SegmentationModel/datasets/BCSS_40X/masks
```

This evaluator reports the macro average of the 19 pooled BCSS target-class results and pooled tumor-only results. Ground-truth values `0`, `7`, and `15` are excluded. The prediction prompt set must use the original BCSS output values expected by the evaluator; do not evaluate a differently remapped label space without first making the mappings consistent.

## 17. Optional dataset download helpers

### CAMELYON17 annotated slides

Install AWS CLI v2, then download the 50 annotated WSIs and their official raster masks from the public CAMELYON bucket:

```bash
bash SegmentationModel/scripts/dataset_download_scripts/download_camelyon17_annotated.sh
```

The default destination is:

```text
SegmentationModel/datasets/CAMELYON17/raw/images
SegmentationModel/datasets/CAMELYON17/raw/masks
```

Use `--dry-run`, `--verify-md5`, or `--destination PATH` as needed.

### BCSS at 20x and 40x

Download all 151 official BCSS ROIs and masks at both resolutions with:

```bash
python SegmentationModel/scripts/dataset_download_scripts/download_bcss_20x_40x.py
```

The default destinations are:

```text
SegmentationModel/datasets/BCSS_20X
SegmentationModel/datasets/BCSS_40X
```

Use `--only 20x`, `--only 40x`, `--workers N`, or custom `--bcss-20x-root` and `--bcss-40x-root` paths when needed.

## 18. Common problems

### `externally-managed-environment`

Activate the project virtual environment before installing packages:

```bash
source .venv/bin/activate
```

Do not install the project into the operating system's managed Python environment.

### CONCH access denied

Accept the model terms on Hugging Face, run `hf auth login`, and confirm the active account with:

```bash
hf auth whoami
```

### Checkpoint is a Git LFS pointer or incomplete

Download the model with `hf download` as shown above. The pipeline rejects implausibly small VISTA-Path checkpoint files.

### OpenSlide import or shared-library error

Install `libopenslide0`/`openslide-tools`, reactivate the environment, and rerun the import verification command from Step 5.

### CUDA out of memory

Reduce `--vistapath-batch-size`, then `--feat_batch_size`, then `--seg_batch_size`. BigTIFF output reduces CPU RAM pressure but does not reduce the model's GPU-memory requirement.

### Excessive RAM use during 40x mask generation

Use:

```bash
--mask-output-format bigtiff
```

The PNG backend intentionally constructs the complete uint8 WSI mask in RAM.

### WSI physical resolution cannot be determined

Inspect the slide metadata first. Supply the verified value with `--assumed-source-mpp`, or use `--custom_list_of_wsis` with an `mpp` column.

### A previous run left stale locks

After confirming that no other process is working on the same job directory, add:

```bash
--clear_dead_locks
```

The default conservative stale-lock age is 24 hours and can be changed with `--dead_lock_max_age_hours`.

## 19. Reproducibility checklist

For every reported experiment, retain:

- the Git commit of this repository and its CONCH/VISTA-Path submodules;
- SHA-256 hashes of both checkpoints;
- the exact prompt-set JSON;
- `metadata/run.json`;
- every per-WSI timing JSON;
- the source WSI and reference-mask provenance;
- target magnification, overlap, HEST threshold, and batch sizes;
- every routing threshold and cap; and
- the categorical output-mask mapping used during evaluation.

This information is necessary to distinguish model changes from changes in prompts, tiling, routing, mask reconstruction, or evaluation policy.
