# Context-Aware Selective Coarse-to-Fine WSI Segmentation

This package implements a selective CONCH coarse-segmentation pipeline with current VISTA-Path fine segmentation. Every retained tissue patch receives a raw-CONCH coarse target label, and deterministic general or class-specific rules can route selected patches through VISTA-Path.

The code under `external/` is imported but never modified.

## Environment

```bash
cd /home/burakubuntu/pythonProjects/experimentalThesisRepo

python3.11 -m venv SegmentationModel/segmentationEnv
source SegmentationModel/segmentationEnv/bin/activate

# Install the PyTorch wheel appropriate for the RunPod CUDA version first.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

pip install -e './SegmentationModel[models,test,wsi]'
pip install -e external/CONCH
```

CUDA wheels must match the hardware. The CUDA 12.8 example supports Blackwell
(`sm_120`); select the appropriate official PyTorch wheel on other machines.

## Checkpoints

Supply the local CONCH ViT-B/16 checkpoint with the original-TRIDENT-compatible
`--patch_encoder_ckpt_path` option. The matching `conch_ViT-B-16` architecture
is fixed internally and cannot drift from the trained pipeline contract.

The pipeline now uses the current official Swin/Mask2Former VISTA-Path source
in `external/VISTA-PATH`. Install its dependencies using that repository's
README. Download the matching current Git LFS checkpoint:

```bash
mkdir -p /tmp/vistapath_current_checkpoints
curl -L --fail \
  -o /tmp/vistapath_current_checkpoints/pytorch_model.bin \
  https://media.githubusercontent.com/media/zhihuanglab/VISTA-PATH/88c0305af8593ed72d4641d7dc87822ec463035d/checkpoints/pytorch_model.bin
sha256sum /tmp/vistapath_current_checkpoints/pytorch_model.bin
```

The current checkpoint is 530,927,319 bytes, SHA-256
`d263cf07ab2ab37deaec54317cd462a5136b7c3807c155417dcfbe9c33e17f19`.
The old paper-era source and checkpoint remain preserved separately; they are
not compatible with the current backend and are no longer inference defaults.

Relative checkpoint paths are resolved from the repository root.

## Target classes

`input/prompt_sets/histoselect_prompt_set.json` is the default target prompt set and uses
the same unified prompt schema as every other project prompt file:
`classnames` with `aliases`, `templates`, `output_mask.value_to_class`, and
`visualization.class_colors_rgb`. Additional target classes may be added
without changing model dimensions.

Inference prompt sets directly contain `{"classnames": ..., "templates": ...}`
without requiring CONCH's legacy `"0"` wrapper. They come from either
`--prompt-set-path` or the prompt set generated from `--target-classes`.
Text prototypes are produced by CONCH's own
`conch.downstream.zeroshot_path.zero_shot_classifier`; the project only loads
the JSON, orders the requested class lists, and transposes CONCH's
`[512, classes]` output into the row-oriented form used by the pipeline.

The modified TRIDENT batch entry point can pair multiple WSI folders with
multiple prompt files in positional order:

```bash
--wsi_input_folder_paths /data/CAMELYON16 , /data/CAMELYON17 \
--prompt_set_paths /prompts/CAMELYON16.json , /prompts/CAMELYON17.json
```

Each prompt file represents one prompt set and directly contains `classnames`
and `templates`. These ordered list arguments are required even when processing
only one WSI folder and one prompt file.

Stored dataset prompt files live under
`input/prompt_sets/dataset_prompt_sets/`. Every
stored prompt now follows the same inference-ready schema: `classnames` entries
use `aliases`, `output_mask.value_to_class` reserves 0 for background and maps
one unique output value to every target, and `visualization.class_colors_rgb`
defines every target color. Dataset-native source-mask remapping remains in the
dataset YAML configuration rather than the prompt file. For CAMELYON16 and
CAMELYON17, the separately named prompt files contain only `normal tissue` and
`tumor`, each with its own name as its alias; the separate files preserve
dataset-specific prompt provenance.

CAMELYON16 uses source mask value `1` for normal tissue and `2` for tumor;
value `0` remains unlabeled/ignored. Configure both mapped values so per-patch
ratios are available for both targets, then pass
`--seg_png_export_mask_values 2` so only tumor-containing patches receive image
and original-value mask PNGs. The full CAMELYON16 preprocessing run uses
`--overlap 0`; this is a dataset-run choice and does not change other pipeline
defaults. Passing `--seg_attribution_target_class tumor` additionally stores a
sparse positive 14x14 token-gradient tumor attribution map for ground-truth
tumor-containing patches. Each spatial value is the nonnegative part of the
net token-times-gradient evidence that increases tumor cosine similarity, and
each nonzero map is normalized to sum to one. These selected patches receive a second CONCH trunk pass followed by
backpropagation through the contrastive pooler; non-tumor patches do not.
`tumor_attribution_h5_indices` records their HDF5 indices, while the
general attention map remains available for every retained patch.
The general map also receives row-aligned `attention_summaries` with ordered
columns in `attention_summary_names`. These use the same six spatial features
as tumor attribution: normalized entropy, center x/y, sigma x/y, and spatial
spread. Unlike sparse tumor attribution summaries, dense attention summaries
contain one row for every coordinate.
Existing feature files do not require another CONCH pass: run
`dataset/dataset_processing_scripts/CAMELYON17/add_attention_summaries_to_features.py`
against their `features_conch_v1` directory to derive and append both datasets
directly from the stored `attention_maps`.

### CAMELYON+ corrected ground truth

For new CAMELYON16/17 analysis, prefer the cleaned CAMELYON+ V3 labels and
pixel annotations (DOI `10.57760/sciencedb.16442`) over the original benchmark
metadata. Download `Camelyon+(2-classes).xlsx`,
`Camelyon+(4-classes).xlsx`, `name-convert.xlsx`, and
`pxiel-annotations.zip` from ScienceDB. Place the spreadsheets in
`<camelyon-plus-root>/source/` and extract the archive so its XML files are in
`<camelyon-plus-root>/annotations/pxiel-annotations/`. The preparation utility
reads the XLSX files directly and needs no `openpyxl` dependency:

```bash
python SegmentationModel/scripts/prepare_camelyon_plus_ground_truth.py \
  --camelyon-plus-root /data/CAMELYON_PLUS \
  --camelyon16-root /data/CAMELYON16/raw/CAMELYON16 \
  --camelyon17-root /data/CAMELYON17/raw \
  --output-root /data/CAMELYON_PLUS/prepared \
  --write-masks \
  --write-20x \
  --workers 8
```

The utility never changes the original datasets. It emits included/excluded
slide status, corrected two-class and four-class labels, source-name mapping,
annotation provenance, polygon-change counts, and per-slide processing time in
CSV and JSON manifests. Separate `masks_40x/` and `masks_20x/` directories use
the pipeline's categorical convention: 0 for background/outside retained
tissue, 1 for normal tissue, and 2 for tumor. Unchanged 40x references are
hard-linked when possible; changed masks and all explicit 20x masks are
streamed tile by tile without allocating a complete WSI array in RAM. Slides
removed by CAMELYON+ quality control are documented but receive no corrected
mask. A positive slide missing from the CAMELYON+ XML archive is retained only
when its original XML exists, and that fallback is identified in the manifest.
CAMELYON16 annotation groups `_0` and `_1` are rasterized as tumor, whereas
`_2` is rasterized afterward as a non-tumor cut-out. The equivalent descriptive
cut-out names `Exclusion` (CAMELYON16) and `normal` (CAMELYON17) are handled the
same way.

Prepared datasets use TRIDENT's patch-configuration hierarchy. For a native
20x, 224-pixel, zero-overlap run, coordinate HDF5 files live in
`20x_224px_0px_overlap/patches/` and CONCH files live in
`20x_224px_0px_overlap/features_conch_v1/`. RGB patch dumps use TRIDENT's
`target_patch_images/<parent>/` directory. Dataset-specific masks,
Parquet manifests, and processing metadata are extensions stored alongside
those two directories inside the same configuration directory. The migration
script `dataset/dataset_processing_scripts/migrate_processed_trident_layout.py`
converts older flat packages without re-encoding patches.
`--seg_attribution_batch_size` controls this sparse pass and defaults to 32.
The maps are stored as `tumor_attribution_maps`.
When a revised tissue filter produces a partly overlapping coordinate set,
`--reuse_patch_features_from /path/to/old/features_conch_v1` avoids encoding
the overlap again. For each WSI, modified TRIDENT matches exact level-0 `(x, y)`
coordinates against the prior `<wsi>.h5`, reuses its CONCH features, projected
features, attention maps, CLS attention weights, and compatible tumor
attribution maps, and reads/encodes only unmatched coordinates. When the target
class order, mask-value mapping, and PNG-export values also match, it reuses
level-0 target ratios and creates hard links to existing image/mask PNGs under
their new HDF5-index names. Only unmatched or incompatible rows reread the
ground-truth mask and WSI. Class evidence and sparse attribution HDF5 indices
are rebuilt in the new row order. Reuse assumes the prior files were produced
with the same CONCH model and checkpoint; output attributes record feature and
annotation reuse counts.
Mask-first coordinate HDF5 files may instead provide row-aligned
`target_classes_names` and `ratios_of_target_classes_per_patch` datasets. When
their mask-value mapping, class order, row count, and `mask_level = 0` metadata
match the active dataset configuration, feature extraction copies these exact
level-0 ratios rather than reading every mask region again. Mask-first
coordinate generation can also save original-value mask PNGs for explicitly
requested target values. Feature extraction reuses those PNGs, reads no source
mask when all requested exports are present, and derives tumor-attribution
membership directly from the precomputed tumor ratio.
TRIDENT stores the same six spatial summaries used for attention in
`tumor_attribution_summaries` and their ordered names in
`tumor_attribution_summary_names`. A map without positive attribution mass
receives six zero summary values. The ordered summaries are normalized entropy,
center x/y, sigma x/y, and spatial spread. Effective-area fraction and maximum
normalized value are not stored as summaries. Spatial coordinates use literal
14x14 visual-token cell centers, `(index + 0.5) / 14`, so their normalized
positions range from approximately `0.0357` to `0.9643` rather than placing
token centers on the patch edges.

Inference computes evidence only for the configured target classes. It does
not encode or score the 13 auxiliary HistoSelect classes and does not write
HistoSelect fields to inference HDF5 outputs. `other` is the only
non-JSON coarse assignment.

## Reading the implementation

Public modules, classes, and functions include Python docstrings describing
their tensor shapes, supervision assumptions, fallback behavior, and outputs.
The real implementation is divided by operating mode:

There is no longer a nested `SegmentationModel/segmentation_model/` package.

The normalized record preserves three coordinate systems when a processor
provides them: level-0 pixel coordinates for HDF5/provenance, read-level
coordinates for reconstruction, and integer grid coordinates for exact
adjacency. This is required for level-1 CAMELYON patches, whose adjacent
224-pixel patch images are 448 level-0 pixels apart.

Interactive API documentation can be read directly in the terminal:

Or start the standard-library documentation browser:

```bash
python -m pydoc -b
```

## Commands

There is no umbrella command and no subcommand syntax. Each mode has an
independent CLI that accepts its arguments directly:

```text
SegmentationModel-infer
SegmentationModel-evaluate
```

For example, inference begins directly with `SegmentationModel-infer`; do not add a
parent command or an `infer` subcommand before its arguments.

The same commands can be invoked as organized Python modules from the
repository root:

```bash
python -m SegmentationModel.inference.infer --help
python -m SegmentationModel.evaluation.evaluate --help
```

Do not append `.py` when invoking a module with `python -m`. These modules are
the canonical command implementations referenced by the installed
executables, so both invocation styles have identical behavior.

### Inference

Fine routing is opt-in:

- `rule_based_manual` uses any enabled
  combination of uncertainty, narrow-attention, neighbor-disagreement, and
  target-softmax-entropy rules, then applies the optional manual per-WSI limits.
- With neither a general threshold nor a special rule,
  routing is `none` and no patch is sent to VISTA-Path.
- Repeatable `--special-rule-for-fine-segmentation` rules independently route
  patches using the intersection of any supplied class-probability, attention-
  entropy, neighbor-disagreement, and target-softmax-entropy bounds. The named
  class is forced into VISTA-Path's prompt candidates.

For deterministic routing, select one or more general or special rules:

General rules use ``union`` by default, preserving their independent per-rule
caps. To require every enabled general rule, add
``--general-routing-rule-combination intersection``. Intersection mode evaluates
the uncapped threshold matches first and uses only the optional overall
``--maximum-percentage-for-fine-segmentation`` and
``--maximum-number-for-fine-segmentation`` limits.

A class-specific special rule starts with its target class, followed by any
subset of optional inclusive lower and upper bounds:

```bash
SegmentationModel-infer \
  --patch_encoder_ckpt_path /path/to/conch/pytorch_model.bin \
  --target-classes "normal tissue" "tumor" \
  --visualization_colors_of_classes 0,255,0 255,0,0 \
  --special-rule-for-fine-segmentation "tumor" \
  --min-cosine-similarity-of-target-class 0.10 \
  --max-softmax-probability-of-target-class 0.25 \
  --max-attention-entropy 0.5 \
  --min-neighbor-disagreement 3 \
  --max-number-of-selected-patches-with-this-rule 100 \
  --job_dir SegmentationModel/output/trident_processed_special
```

This routes the intersection of patches whose raw-CONCH `tumor` cosine
similarity is at least 0.10, raw-CONCH `tumor` probability is at most 0.25,
normalized CONCH-attention entropy is at most 0.5, and number of disagreeing
neighbors is at least 3. It keeps the first 100 matching rows in
each WSI's stored patch order and guarantees that `tumor` is sent to VISTA-Path
for those patches. Omitted bounds are ignored. The available bound options are
`--min-cosine-similarity-of-target-class`,
`--max-cosine-similarity-of-target-class`,
`--min-softmax-probability-of-target-class`,
`--max-softmax-probability-of-target-class`, `--min-attention-entropy`,
`--max-attention-entropy`, `--min-neighbor-disagreement`,
`--max-neighbor-disagreement`, `--min-softmax-probability-entropy`, and
`--max-softmax-probability-entropy`. Repeat the rule-start option for additional
class-specific intersections. Special-rule
selections are unioned with automatic or ordinary manual routing. By default,
the fine-stage probability floor is 0 and the class cap covers all configured
targets, so every routed crop receives every configured target prompt, including
crops selected only by a special rule. A positive
`--candidate-min-softmax-probability` or a smaller `--candidate-max-classes`
can restrict ordinary candidates; matched special-rule classes remain forced.
Per-patch decisions,
forced class names, configured rules, and per-rule selected counts are stored
in the final HDF5 outputs.

The per-WSI cap defaults to 1,000. Set
`--max-number-of-selected-patches-with-this-rule unlimited` to retain every
matching patch for that rule.

The ordinary manual rules are:

1. **Uncertainty:** maximum raw target softmax probability is less than or
   equal to the user-configurable `max_probability_upper_threshold`. The
   probabilities use frozen CONCH's learned logit scale before softmax. For an
   enabled rule, routing strength is `1 - maximum_probability`; the threshold
   determines eligibility but does not rescale strength.
2. **Focused attention:** the CONCH attention map's `normalized_entropy` is
   less than or equal to `attention_entropy_upper_threshold`. Entropy near zero is
   focused; entropy near one is
   broadly distributed. Missing or invalid attention never satisfies this
   metric. For an enabled focused-attention rule, routing strength is calculated
   as `1 - normalized_entropy`; the threshold determines eligibility but does
   not rescale this strength. An unavailable attention map has strength zero.
3. **Neighbor disagreement:** compare the center patch's raw-CONCH top-1
   softmax class against each of its eight available neighbors. Persist
   `number_of_disagreeing_neighbors` for every patch and route when that count
   is greater than or equal to `disagreeing_neighbors_lower_threshold`.
4. **Softmax-probability entropy:** compute normalized Shannon entropy from the
   complete raw-CONCH target-class softmax vector. Zero means one class
   dominates; one means the probability mass is uniformly distributed. Route
   when this value is greater than or equal to
   `softmax_probabilities_entropy_lower_threshold`. For an enabled rule, its
   routing strength is the normalized softmax-entropy value itself; the
   threshold determines eligibility but does not rescale strength.

A rule is active only when its threshold is explicitly supplied on the CLI or
set explicitly. The CLI options may be written without
a number to activate their standard values: `0.75` for maximum probability,
`0.25` for attention entropy, `2` for disagreeing neighbors, and `0.25` for
softmax-probability entropy. Each option accepts
`[THRESHOLD [MAXIMUM_NUMBER]]`. General rules have no per-rule cap by default.
The optional second value sets an explicit cap before
its selected patches are combined with the other rules. It keeps the patches
that fulfill the rule most strongly: lowest maximum probability, lowest
attention entropy, highest disagreeing-neighbor count, or highest softmax
entropy. Exact ties retain ascending patch order. Because the
comparison is inclusive, this standard disagreement value requires at least
two disagreeing available neighbors. A patch becomes a manual
candidate when it satisfies at least one active rule.

When the union of manual-rule candidates exceeds an overall percentage or
count limit, patches that fulfill more enabled rules are retained first. Among
patches fulfilling the same number of rules, the larger sum of the strengths
of those fulfilled rules ranks first. Exact ties retain ascending stored HDF5
row order. Each individual rule still applies its own strongest-first
maximum-number cap before the rule results are combined.

The final inference HDF5 stores this general-routing priority as
`routing_rank`: `0` means the patch is not a general-routing candidate, `1` is
the highest-priority general-routing candidate, and larger positive integers
indicate progressively lower priority. It is an ordinal rank, not a
probability or normalized score. Special rules are independent: their patches
bypass the general overall cap and do not participate in or alter
`routing_rank`. A special-rule-only patch therefore has `routing_rank = 0` and
is identified by `indices_of_patches_routed_by_special_rules` plus
`target_classes_of_special_rules_that_routed_this_patch`.

`maximum_percentage_for_fine_segmentation` and
`maximum_number_for_fine_segmentation` are both optional. The percentage limit
is floored to a whole patch count. When both are present, the smaller implied
limit is used. When neither is present, all manual candidates are routed.

Thresholds and limits are supplied through their dedicated CLI arguments. HDF5 outputs
record the selected mode, raw target probabilities, all
four metric decisions and strengths, manual candidacy, and the actual
fine-routing decision for auditing.

By default (`--vistapath-execution-mode batched-official`), one loaded current
VISTA-Path model batches `(routed crop, class prompt)` pairs **across crops**.
For each centered source crop at 20x, the surrounding wrapper reproduces
the unchanged official `inference.py` behavior: its HSV/Otsu tissue gate,
bilinear resize to the 512x512 model input, no-box inference, zeroing class
probabilities outside detected tissue, per-class Otsu on every second pixel,
and largest-mask-first categorical merge. The source context defaults to
1024x1024 and can be set to 224x224, 512x512, or 1024x1024 with
`--vistapath-source-context-size`. A value of 224 sends exactly the selected
CONCH patch without surrounding context. The wrapper writes the full configured
source-crop result at the crop's WSI coordinates; under the default this is the
full 1024x1024 result rather than only its center 224x224. An optional real-checkpoint parity test
compares these categorical masks pixel-for-pixel against the official script.
Official label `0` stays the configured background label by default; set
`--fine-segmentation-empty-area-label` to override it. At 40x, the categorical
mask is enlarged with nearest-neighbor interpolation, not re-thresholded.

Inference always starts from original raw WSIs:

The inference command also exposes the original-TRIDENT controls that do not
change the fixed learned feature contract:

* `--custom_mpp_keys` and `--reader_type` customize physical-resolution
  discovery and the WSI backend. Reader selection remains automatic by
  default.
* `--wsi_cache` stages inputs in a run-owned local-cache directory, in batches
  of `--cache_batch_size` (default 32). Each batch remains cached through the
  VISTA-Path second pass and is then removed; the user-owned cache root itself
  is never deleted.
* A failed WSI stops the run by default, matching original TRIDENT. Supply
  `--skip_errors` to log the failure and continue with remaining WSIs.
* `--clear_dead_locks` performs TRIDENT's conservative stale-lock cleanup using
  `--dead_lock_max_age_hours` (default 24).
* `--max_workers` controls supported TRIDENT CPU data-loading work.
  `--batch_size` defaults to 64; `--seg_batch_size` and `--feat_batch_size`
  default to `None` and therefore inherit `--batch_size`, matching original
  TRIDENT.
* `--gpu` retains original TRIDENT's deprecated single-device interface and
  defaults to GPU 0. `--gpus` is preferred for WSI-level parallelism. For
  example, `--gpus 0 1 2 3` starts four fresh spawned processes and assigns
  complete WSIs to them in round-robin order. A WSI is never split across
  devices. Positive duplicate GPU IDs are ignored; `-1` requests a CPU worker.
  `--max_workers` applies to every spawned worker, so its aggregate CPU demand
  is approximately `max_workers * worker_count`.
* `--remove_holes`, `--remove_artifacts`, `--remove_penmarks`, and
  `--min_tissue_proportion` alter retained-tissue coverage. Their defaults are
  respectively false, false, false, and 0.0.
* `--dump_patches` optionally writes retained RGB patches below the active
  configuration directory's `patch_images/<wsi>/`. They are 224×224 normally
  and 512×512 with `--fine-segmentation-only`. Its defaults are unlimited PNG;
  use `--dump_patches_max`, `--dump_patches_format`, and
  `--dump_patches_jpeg_quality` to bound or change the export.

These controls do not expose `--mag`, `--patch_size`, or the patch encoder:
magnification remains 20x and the encoder is CONCH v1; patch size is selected
only by the pipeline mode. `--overlap` is exposed in the same absolute-pixel
form as Original TRIDENT and defaults to 0; use 168 for faithful CONCH overlap.

Raw-WSI output filenames follow Original TRIDENT and use the source filename
stem. For example, `hospital_a/case_001.svs` produces outputs named
`case_001.*`. Output artifact directories are flat, as in Original TRIDENT;
input subdirectories are not mirrored into them. Consequently, same-stem WSIs
from different input subdirectories target the same output names. The original
relative path remains recorded in the final per-WSI HDF5.

Intermediate patch PNGs are not retained during tiling. Patches routed to
VISTA-Path are reread by their stored level-0 coordinate through the same
modified TRIDENT patcher. The second pass opens each WSI once and reads routed
coordinates in crop-loading groups. By default their VISTA-Path model inputs
are batched across crops; only `--vistapath-execution-mode official-script`
starts a separate `inference.py` process for every crop. OOM retries reuse the
same open reader. Pass
``--keep-images-and-masks-of-fine-segmented-patches`` to save every
successfully fine-segmented patch with its colored mask and class legend under
``segmentation_pipeline_outputs/fine_segmented_patches_images/<wsi>/``. When
the option is omitted, that directory is not created. When enabled, the RGB
patches already read during the optimized second pass are retained only until
their audit PNGs are written, so the WSI is not read a third time.

Outputs record level-0 pixel coordinates, level-0 X/Y MPP, requested and
actual effective MPP, fixed magnification, configured overlap/stride, the selected
tissue segmenter and its applicable HEST threshold,
TRIDENT coordinate provenance, WSI pixel dimensions, and patch dimensions.
Timing separately includes selected tissue detection, modified-TRIDENT tiling, and
CONCH-v1 encoding.

The raw-input arguments match original TRIDENT: `--wsi_dir` supplies one root
directory, `--search_nested` enables recursive discovery, `--wsi_ext` filters
extensions, and `--custom_list_of_wsis` selects relative paths from a CSV with
a required `wsi` column and optional `mpp` column. If a slide lacks MPP
metadata, stop rather than guessing; pass `--assumed-source-mpp` only when its
scanner resolution is known. A failed slide is logged to `errors.txt`, printed,
and stops the run by default. Supply `--skip_errors` to continue processing the
remaining slides.

## Outputs

The additive segmentation output below
``<configuration-directory>/segmentation_pipeline_outputs/`` contains:

```text
prompt_sets/
└── generated_target_prompt_set.json
fine_segmented_patches_images/              # only with the explicit keep flag
└── <wsi>/
    └── <row>_level0_x<X>_y<Y>_fine_segmentation.png
h5_files_per_wsi/
├── README.md
└── <wsi>.h5
visualizations_only_colors/
visualizations_overlay/
visualizations_all_merged/
tif_masks_20x/
tif_masks_40x/
timings_per_parent/
├── README.md
└── <wsi-relative-path>.json
metadata/
├── README.md
└── run.json
errors.txt
```

Each fine-patch PNG is a self-contained audit image containing the central
224x224 RGB output region, its colored multiclass mask, patch coordinates,
and a legend mapping every displayed color and output-mask value to its target
class. Only patches whose fine segmentation completed successfully appear in
this folder; failed attempts retain coarse fallback outputs and their status in
the per-WSI HDF5.

Exported masks use the configured background value outside tissue retained by
the selected TRIDENT segmenter (HEST by default). A user-supplied inference
prompt JSON assigns background and every target a distinct uint8 integer in
`output_mask.value_to_class`; generated prompt sets assign ordered values in prompt
order. These same values are used consistently by coarse patches, fine masks,
TIFFs, PNG colors, and HDF5. Inside successfully fine-segmented crops, pixels
where no VISTA-Path class passes its probability threshold keep the official
background label by default in batched-official and official-script modes. The legacy model-wrapper
mode instead retains the routed patch's raw CONCH top-1 label by default.
`--fine-segmentation-empty-area-label LABEL` chooses a fixed configured output
label in either mode. In model-wrapper fine-segmentation-only mode, the
omitted-label default is the class with the largest thresholded VISTA-Path
mask area.
`--tif-mask-output 20x` selects only 20x output; `--tif-mask-output 40x`
selects only 40x output; and `--tif-mask-output 20x 40x` selects both. The
default magnification is 20x. With `--mask-output-format bigtiff`, these are
written as `tif_masks_<magnification>/<stem>.tif`. Normally, a
coarse patch paints a 224×224 block at 20x and a 448×448 block at 40x. In
fine-segmentation-only mode, each native patch is 224×224, 512×512, or 1024×1024
at 20x and maps to twice that width and height at 40x.

In normal selective mode, fine segmentation uses a larger field of view: for
every routed 224×224 tile, modified TRIDENT rereads the centered 1024×1024 area
at 20x, supplies each candidate class without a bounding box,
and writes the full 1024×1024 fine output. Fine-segmentation-only mode
instead rereads each native 224×224,
512×512, or 1024×1024 grid tile at its own unshifted top-left coordinate. Current VISTA-Path
performs preprocessing and inference at 512×512. Following
VISTA-Path's continuous-mask approach, each candidate-class probability map is
restored with bilinear interpolation and thresholded over the full context
before the full result is placed at its WSI coordinates. In batched-official
and official-script modes, the categorical mask is used directly and label `0`
stays background by default. In legacy model-wrapper mode, saved full-context
thresholds are reused when generating masks at another magnification. There,
pixels for which no class reaches the threshold receive the routed patch's
raw CONCH top-1 label in hybrid mode and the largest-predicted-area class in
fine-only mode, unless `--fine-segmentation-empty-area-label` selects a fixed label or
`--fine-segmentation-empty-area-use-highest-probability` selects the locally
highest-probability candidate instead. The explicit
`--fine-segmentation-empty-area-use-largest-predicted-area` option uses the
candidate whose thresholded mask has the largest area in either mode. When two
fine fields overlap, patches are applied in ascending source-HDF5 row order
and the later crop overwrites the earlier crop at every overlap pixel, including
with its mode-specific fallback label. The final integer class-label mask is never
bilinearly interpolated.

Because each routed fine result now covers a 1024×1024 area, it may also
overwrite neighboring coarse patches and HEST-background pixels inside that
area. The full probability maps and masks in HDF5 use more disk space and
memory than the former center-only 224×224 outputs.

Full-resolution masks are streamed as DEFLATE-compressed, 512×512 tiled
BigTIFF files instead of allocating a full multi-gigabyte WSI canvas in RAM.
The TIFF resolution metadata records 0.5 mpp for 20x and 0.25 mpp for 40x.
For zero-overlap current hybrid inference, the default
`--mask-output-format png`
allocates one complete `uint8` WSI canvas in RAM. It directly paints every
224×224 CONCH top-1 patch label first, then overwrites the corresponding full
1024×1024 regions with the final categorical VISTA-Path masks in stored patch
order, and finally writes `png_masks_<magnification>/<stem>.png`. A 40x output
uses exact level-0 coordinates and nearest-neighbor enlargement of categorical
labels. The PNG is lossless; compression level 1 favors output speed. Temporary
float32 VISTA-Path probability maps are not retained. This backend requires at
least `width * height` bytes of contiguous free RAM for the mask, plus Python,
model, patch-mask, and PNG-encoder overhead. The streamed BigTIFF backend
remains available for overlapping CONCH grids and memory-constrained runs.
All compact segmentation PNG visualizations use `--visualization_max_dimension`
(default `1000` pixels for the longest side, matching original TRIDENT). The
same value is passed to modified TRIDENT when it creates the WSI thumbnail,
tissue-contour image, and retained-patch-grid image, so every merged panel is
generated at a consistent resolution. Choosing a very large value may
substantially increase RAM use, visualization rendering time, PNG file size,
and the dimensions of the five-panel merged image. The
downsampled categorical map is kept only
in memory while those PNGs are rendered and is not written as a redundant
`.npy` file. Raw
VISTA-Path candidate probabilities and final sparse patch masks remain in the
parent inference HDF5.

## Verification

The lightweight suite does not download checkpoints:

```bash
cd SegmentationModel
python -m unittest discover -s tests -v
```

