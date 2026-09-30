"""Run raw-WSI coarse-to-fine pathology segmentation inference.

The :command:`python -m SegmentationModel.inference.infer` module coordinates modified TRIDENT
tissue detection and tiling, frozen CONCH-v1 evidence,
general/special/automatic routing, and current
VISTA-Path fine segmentation. It supports one device or WSI-level
multiprocessing across a supplied GPU list; a WSI is never split across workers.

Normal inference uses 224-by-224, 20x tiles with user-selectable overlap and
rereads a centered 1024-by-1024 field only for patches routed to VISTA-Path.
Fine-only inference uses a configurable native 224-, 512-, or 1024-pixel TRIDENT grid,
bypasses CONCH and routing, and applies every configured target prompt. Outputs
include standard TRIDENT artifacts plus
segmentation HDF5, optional full-WSI TIFF masks, PNG visualizations, timings,
and auditable run metadata.
"""

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import time

from ..common.config import target_names, tissue_output_values
from ..common.utils.reproducibility import write_json_atomic
from .command_line import (
    DEFAULT_VISTAPATH_CHECKPOINT,
    REPOSITORY_ROOT,
    _SetSpecialFineSegmentationRuleField,
    _StartSpecialFineSegmentationRule,
    _add_candidate_count_argument,
    _add_candidate_probability_argument,
    _candidate_class_count,
    _candidate_probability,
    _cosine_similarity,
    _maximum_candidate_classes,
    _nonnegative_integer_or_unlimited,
    _positive_integer,
    _probability,
    _resolve_inference_routing_mode,
    _resolve_routing_rule_arguments,
    _resolve_special_fine_segmentation_rules,
    _resolve_tif_mask_outputs,
    _rgb_color,
    _write_run_metadata_readme,
    add_inference_base_arguments,
    load_inference_model_config,
    run_standalone_command,
)


def _resolve_fine_segmentation_empty_area_label(
    requested_label: int | None,
    tissues,
    background_output_value: int,
) -> int:
    """Resolve and validate the label used for threshold-empty fine pixels."""

    label = (
        int(background_output_value)
        if requested_label is None
        else int(requested_label)
    )
    if not 0 <= label <= 255:
        raise ValueError(
            "--fine-segmentation-empty-area-label must be an integer between "
            "0 and 255"
        )
    valid_labels = {
        int(background_output_value),
        *map(int, tissue_output_values(tissues)),
    }
    if label not in valid_labels:
        raise ValueError(
            "--fine-segmentation-empty-area-label must equal the configured "
            "tissue-segmenter background label or one of the target-class mask "
            f"values; valid labels are {sorted(valid_labels)}"
        )
    return label


def _fine_segmentation_empty_area_uses_coarse_label(
    requested_label: int | None,
    *,
    fine_segmentation_only: bool,
    use_highest_probability: bool,
    use_largest_predicted_area: bool = False,
) -> bool:
    """Return whether threshold-empty fine pixels retain coarse labels.

    An omitted fixed label means "keep the underlying coarse prediction" in
    normal coarse-to-fine inference. Fine-only inference has no CONCH result to
    retain, so its omitted-label fallback remains the configured background.
    """

    return (
        requested_label is None
        and not fine_segmentation_only
        and not use_highest_probability
        and not use_largest_predicted_area
    )


def _fine_segmentation_empty_area_uses_largest_predicted_area(
    requested_label: int | None,
    *,
    fine_segmentation_only: bool,
    use_highest_probability: bool,
    use_largest_predicted_area: bool = False,
) -> bool:
    """Return whether empty pixels use the largest thresholded predicted class."""

    return (
        requested_label is None
        and not use_highest_probability
        and (fine_segmentation_only or use_largest_predicted_area)
    )


def _validate_fine_segmentation_empty_area_options(args: argparse.Namespace) -> None:
    """Reject ambiguous explicit empty-area fallback configurations."""

    explicit_options = sum(
        (
            args.fine_segmentation_empty_area_label is not None,
            bool(args.fine_segmentation_empty_area_use_highest_probability),
            bool(args.fine_segmentation_empty_area_use_largest_predicted_area),
        )
    )
    if explicit_options > 1:
        raise ValueError(
            "--fine-segmentation-empty-area-label, "
            "--fine-segmentation-empty-area-use-highest-probability, and "
            "--fine-segmentation-empty-area-use-largest-predicted-area are "
            "mutually exclusive"
        )


def _command_infer_single(args: argparse.Namespace) -> int:
    """Process the WSI shard assigned to one device and serialize its outputs."""
    from .output import save_parent_inference
    from .targets import resolve_inference_targets
    from .timing import (
        WSIProcessingTiming,
        inspect_parent_size,
        write_wsi_timing,
    )
    from ..common.data.raw_wsi import (
        RAW_INFERENCE_DATASET_NAME,
        TRIDENT_PATCH_SIZE,
        clear_trident_dead_locks,
        discover_raw_wsis,
        finalize_trident_inference_run,
        prepare_raw_wsi,
        stable_wsi_identifier,
        start_trident_inference_run,
        trident_configuration_directory,
        update_trident_wsi_state,
    )
    from ..common.models.factory import build_pipeline
    from ..common.errors import record_error
    job_root = Path(args.job_dir)
    inference_patch_size = (
        int(args.fine_segmentation_only_patch_size)
        if args.fine_segmentation_only
        else TRIDENT_PATCH_SIZE
    )
    inference_overlap = 0 if args.fine_segmentation_only else int(args.overlap)
    if inference_overlap < 0 or inference_overlap >= inference_patch_size:
        raise ValueError(
            "--overlap must be at least zero and smaller than the patch size"
        )
    configuration_directory = trident_configuration_directory(
        inference_patch_size, inference_overlap
    )
    segmentation_root = (
        job_root
        / configuration_directory
        / "segmentation_pipeline_outputs"
    )
    manage_shared_run = bool(getattr(args, "_manage_shared_run", True))
    worker_index = getattr(args, "_inference_worker_index", None)
    errors_path = (
        segmentation_root / "errors.txt"
        if worker_index is None
        else segmentation_root
        / "worker_errors"
        / f"worker_{int(worker_index):03d}_errors.txt"
    )
    if not args.wsi_dir:
        raise ValueError("--wsi_dir is required for inference")
    if not args.fine_segmentation_only and not args.patch_encoder_ckpt_path:
        raise ValueError(
            "--patch_encoder_ckpt_path is required unless "
            "--fine-segmentation-only is enabled; provide the local CONCH v1 "
            "pytorch_model.bin checkpoint"
        )
    if args.cache_batch_size <= 0:
        raise ValueError("--cache_batch_size must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.dead_lock_max_age_hours <= 0:
        raise ValueError("--dead_lock_max_age_hours must be positive")
    if args.max_workers is not None and args.max_workers < 0:
        raise ValueError("--max_workers must be non-negative")
    if args.seg_batch_size is not None and args.seg_batch_size <= 0:
        raise ValueError("--seg_batch_size must be positive")
    if args.feat_batch_size is not None and args.feat_batch_size <= 0:
        raise ValueError("--feat_batch_size must be positive")
    if args.dump_patches_max < 0:
        raise ValueError("--dump_patches_max must be non-negative")
    if not 1 <= args.dump_patches_jpeg_quality <= 100:
        raise ValueError("--dump_patches_jpeg_quality must be between 1 and 100")
    effective_seg_batch_size = (
        args.seg_batch_size
        if args.seg_batch_size is not None
        else args.batch_size
    )
    effective_feat_batch_size = (
        args.feat_batch_size
        if args.feat_batch_size is not None
        else args.batch_size
    )
    effective_vistapath_batch_size = (
        args.vistapath_batch_size
        if args.vistapath_batch_size is not None
        else args.batch_size
    )
    if args.clear_dead_locks and manage_shared_run:
        lock_result = clear_trident_dead_locks(
            job_root,
            max_age_hours=args.dead_lock_max_age_hours,
        )
        print(f"TRIDENT stale-lock cleanup: {lock_result}", flush=True)
    prompt_set_path, tissues, background_output_value = resolve_inference_targets(
        target_classes=args.target_classes,
        prompt_set_path=args.prompt_set_path,
        generated_prompt_path=(
            segmentation_root
            / "prompt_sets"
            / "generated_target_prompt_set.json"
        ),
        visualization_colors=args.visualization_colors_of_classes,
        mask_values=args.mask_values_of_classes,
        background_output_value=(
            args.mask_value_for_areas_excluded_by_tissue_segmenter
        ),
    )
    if args.vistapath_execution_mode in {"official-script", "batched-official"}:
        if args.vistapath_probability_threshold is not None:
            raise ValueError(
                "Official-equivalent VISTA-Path only provides adaptive Otsu "
                "thresholding; use --vistapath-execution-mode model-wrapper "
                "for a fixed threshold"
            )
        if (
            args.fine_segmentation_empty_area_label is None
            and not args.fine_segmentation_empty_area_use_highest_probability
            and not args.fine_segmentation_empty_area_use_largest_predicted_area
        ):
            # Preserve the official categorical PNG: class 0 remains background
            # where none of the requested classes passes its adaptive threshold.
            args.fine_segmentation_empty_area_label = background_output_value
    _validate_fine_segmentation_empty_area_options(args)
    fine_segmentation_empty_area_label = (
        _resolve_fine_segmentation_empty_area_label(
            args.fine_segmentation_empty_area_label,
            tissues,
            background_output_value,
        )
    )
    fine_segmentation_empty_area_use_coarse_label = (
        _fine_segmentation_empty_area_uses_coarse_label(
            args.fine_segmentation_empty_area_label,
            fine_segmentation_only=args.fine_segmentation_only,
            use_highest_probability=(
                args.fine_segmentation_empty_area_use_highest_probability
            ),
            use_largest_predicted_area=(
                args.fine_segmentation_empty_area_use_largest_predicted_area
            ),
        )
    )
    fine_segmentation_empty_area_use_largest_predicted_area = (
        _fine_segmentation_empty_area_uses_largest_predicted_area(
            args.fine_segmentation_empty_area_label,
            fine_segmentation_only=args.fine_segmentation_only,
            use_highest_probability=(
                args.fine_segmentation_empty_area_use_highest_probability
            ),
            use_largest_predicted_area=(
                args.fine_segmentation_empty_area_use_largest_predicted_area
            ),
        )
    )
    print(f"Inference prompt set: {prompt_set_path}", flush=True)
    print(f"Target classes: {list(target_names(tissues))}", flush=True)
    print(
        "Fine-segmentation empty-area policy: "
        + (
            "per-pixel highest VISTA-Path candidate probability"
            if args.fine_segmentation_empty_area_use_highest_probability
            else (
                "routed patch's CONCH coarse label"
                if fine_segmentation_empty_area_use_coarse_label
                else (
                    "label whose VISTA-Path mask has the largest predicted area"
                    if fine_segmentation_empty_area_use_largest_predicted_area
                    else f"fixed output label {fine_segmentation_empty_area_label}"
                )
            )
        ),
        flush=True,
    )
    tif_mask_outputs = _resolve_tif_mask_outputs(args.tif_mask_output)
    print(
        f"WSI mask outputs: format={args.mask_output_format}, "
        f"magnifications={list(tif_mask_outputs)}",
        flush=True,
    )
    special_rules_for_fine_segmentation = (
        _resolve_special_fine_segmentation_rules(
            args.special_rule_for_fine_segmentation,
            list(target_names(tissues)),
        )
    )
    model_cfg = load_inference_model_config(args)
    candidate_min_probability = _candidate_probability(args, model_cfg)
    candidate_max_classes = _maximum_candidate_classes(
        args, model_cfg, len(tissues)
    )
    (
        max_probability_upper_threshold,
        max_probability_maximum_number,
    ) = _resolve_routing_rule_arguments(
        args.max_probability_upper_threshold,
        configured_threshold=model_cfg.max_probability_upper_threshold,
        configured_maximum_number=model_cfg.max_probability_maximum_number,
        standard_threshold=0.75,
        option_name="--max-probability-upper-threshold",
    )
    (
        attention_entropy_upper_threshold,
        attention_entropy_maximum_number,
    ) = _resolve_routing_rule_arguments(
        args.attention_entropy_upper_threshold,
        configured_threshold=model_cfg.attention_entropy_upper_threshold,
        configured_maximum_number=model_cfg.attention_entropy_maximum_number,
        standard_threshold=0.25,
        option_name="--attention-entropy-upper-threshold",
    )
    (
        disagreeing_neighbors_lower_threshold,
        disagreeing_neighbors_maximum_number,
    ) = _resolve_routing_rule_arguments(
        args.disagreeing_neighbors_lower_threshold,
        configured_threshold=model_cfg.disagreeing_neighbors_lower_threshold,
        configured_maximum_number=model_cfg.disagreeing_neighbors_maximum_number,
        standard_threshold=2,
        integer_threshold=True,
        option_name="--disagreeing-neighbors-lower-threshold",
    )
    (
        softmax_probabilities_entropy_lower_threshold,
        softmax_probabilities_entropy_maximum_number,
    ) = _resolve_routing_rule_arguments(
        args.softmax_probabilities_entropy_lower_threshold,
        configured_threshold=(
            model_cfg.softmax_probabilities_entropy_lower_threshold
        ),
        configured_maximum_number=(
            model_cfg.softmax_probabilities_entropy_maximum_number
        ),
        standard_threshold=0.25,
        option_name="--softmax-probabilities-entropy-lower-threshold",
    )
    if args.general_routing_rule_combination == "intersection":
        # Intersection is formed from every raw threshold match. Per-rule caps
        # would make the AND depend on unrelated single-rule rankings, so only
        # the overall percentage/count limits remain effective in this mode.
        max_probability_maximum_number = None
        attention_entropy_maximum_number = None
        disagreeing_neighbors_maximum_number = None
        softmax_probabilities_entropy_maximum_number = None
    maximum_percentage_for_fine_segmentation = (
        args.maximum_percentage_for_fine_segmentation
        if args.maximum_percentage_for_fine_segmentation is not None
        else model_cfg.maximum_percentage_for_fine_segmentation
    )
    maximum_number_for_fine_segmentation = (
        args.maximum_number_for_fine_segmentation
        if args.maximum_number_for_fine_segmentation is not None
        else model_cfg.maximum_number_for_fine_segmentation
    )
    manual_thresholds = (
        max_probability_upper_threshold,
        attention_entropy_upper_threshold,
        disagreeing_neighbors_lower_threshold,
        softmax_probabilities_entropy_lower_threshold,
        (float(args.target_class_probability_lower_threshold[1]) if args.target_class_probability_lower_threshold else None),
    )
    routing_mode = _resolve_inference_routing_mode(
        manual_thresholds,
        bool(special_rules_for_fine_segmentation),
    )
    target_class_probability_rule = None
    if args.target_class_probability_lower_threshold:
        rule_name, rule_value = args.target_class_probability_lower_threshold
        rule_value = _probability(rule_value)
        if rule_name not in [tissue.name for tissue in tissues]:
            raise ValueError(f"Unknown target-class routing name: {rule_name}")
        target_class_probability_rule = (rule_name, rule_value)
    if args.fine_segmentation_target_classes and any(name not in [tissue.name for tissue in tissues] for name in args.fine_segmentation_target_classes):
        raise ValueError("Fine-segmentation target classes must occur in the CONCH prompt set")
    if args.coarse_segmentation_only and args.fine_segmentation_only:
        raise ValueError(
            "--coarse-segmentation-only and --fine-segmentation-only are "
            "mutually exclusive"
        )
    if args.fine_segmentation_only:
        if routing_mode != "none":
            raise ValueError(
                "--fine-segmentation-only cannot be combined with automatic, "
                "manual, or special-rule routing"
            )
        if (
            args.candidate_min_raw_probability is not None
            or args.candidate_max_classes is not None
        ):
            raise ValueError(
                "--fine-segmentation-only evaluates every configured target class; "
                "candidate probability and class-count options do not apply"
            )
        routing_mode = "fine_segmentation_only"
    if (
        max_probability_upper_threshold is not None
        and not 0 <= max_probability_upper_threshold <= 1
    ):
        raise ValueError(
            "--max-probability-upper-threshold must be between zero and one"
        )
    if (
        attention_entropy_upper_threshold is not None
        and not 0 <= attention_entropy_upper_threshold <= 1
    ):
        raise ValueError(
            "--attention-entropy-upper-threshold must be between zero and one"
        )
    if (
        disagreeing_neighbors_lower_threshold is not None
        and not 0 <= disagreeing_neighbors_lower_threshold <= 8
    ):
        raise ValueError(
            "--disagreeing-neighbors-lower-threshold must be between zero and eight"
        )
    if (
        softmax_probabilities_entropy_lower_threshold is not None
        and not 0 <= softmax_probabilities_entropy_lower_threshold <= 1
    ):
        raise ValueError(
            "--softmax-probabilities-entropy-lower-threshold must be between zero and one"
        )
    if (
        maximum_percentage_for_fine_segmentation is not None
        and not 0 <= maximum_percentage_for_fine_segmentation <= 1
    ):
        raise ValueError(
            "--maximum-percentage-for-fine-segmentation must be between zero and one"
        )
    if (
        maximum_number_for_fine_segmentation is not None
        and maximum_number_for_fine_segmentation < 0
    ):
        raise ValueError(
            "--maximum-number-for-fine-segmentation must be non-negative"
        )
    if (
        not args.coarse_segmentation_only
        and routing_mode != "none"
        and not args.vistapath_checkpoint
    ):
        raise ValueError("Enabled fine routing requires --vistapath-checkpoint")
    print(
        "Routing mode: "
        + (
            f"rule_based_manual (combination="
            f"{args.general_routing_rule_combination}; "
            f"max_probability_upper_threshold="
            f"{max_probability_upper_threshold}, maximum_number="
            f"{max_probability_maximum_number}; attention_entropy_upper_threshold="
            f"{attention_entropy_upper_threshold}, maximum_number="
            f"{attention_entropy_maximum_number}; "
            f"disagreeing_neighbors_lower_threshold="
            f"{disagreeing_neighbors_lower_threshold}, maximum_number="
            f"{disagreeing_neighbors_maximum_number}; "
            f"softmax_probabilities_entropy_lower_threshold="
            f"{softmax_probabilities_entropy_lower_threshold}, maximum_number="
            f"{softmax_probabilities_entropy_maximum_number}; "
            f"maximum_fraction={maximum_percentage_for_fine_segmentation}; "
            f"maximum_count={maximum_number_for_fine_segmentation})"
            if routing_mode == "rule_based_manual"
            else (
                "fine_segmentation_only "
                f"(native {inference_patch_size}x{inference_patch_size} "
                "TRIDENT grid; all classes)"
                if routing_mode == "fine_segmentation_only"
                else "none (coarse segmentation only; no patches routed)"
            )
        ),
        flush=True,
    )
    if special_rules_for_fine_segmentation:
        print(
            "Special fine-segmentation rules: "
            + json.dumps(
                [
                    {
                        "target_class": rule.target_class,
                        "minimum_target_cosine_similarity": (
                            rule.minimum_target_cosine_similarity
                        ),
                        "maximum_target_cosine_similarity": (
                            rule.maximum_target_cosine_similarity
                        ),
                        "minimum_target_softmax_probability": (
                            rule.minimum_target_softmax_probability
                        ),
                        "maximum_target_softmax_probability": (
                            rule.maximum_target_softmax_probability
                        ),
                        "minimum_attention_normalized_entropy": (
                            rule.minimum_attention_normalized_entropy
                        ),
                        "maximum_attention_normalized_entropy": (
                            rule.maximum_attention_normalized_entropy
                        ),
                        "minimum_disagreeing_neighbors": (
                            rule.minimum_disagreeing_neighbors
                        ),
                        "maximum_disagreeing_neighbors": (
                            rule.maximum_disagreeing_neighbors
                        ),
                        "minimum_softmax_probabilities_normalized_entropy": (
                            rule.minimum_softmax_probabilities_normalized_entropy
                        ),
                        "maximum_softmax_probabilities_normalized_entropy": (
                            rule.maximum_softmax_probabilities_normalized_entropy
                        ),
                        "maximum_number": rule.maximum_number,
                    }
                    for rule in special_rules_for_fine_segmentation
                ]
            ),
            flush=True,
        )
    if not args.coarse_segmentation_only and routing_mode != "none":
        print(
            "Fine segmentation: VISTA-Path "
            "current Swin/Mask2Former architecture "
            f"(execution={args.vistapath_execution_mode}, "
            f"checkpoint={args.vistapath_checkpoint}, "
            "probability_threshold="
            f"{args.vistapath_probability_threshold})",
            flush=True,
        )
    pipeline = build_pipeline(
        model_config=model_cfg,
        device=args.device,
        vistapath_checkpoint=(
            args.vistapath_checkpoint
            if not args.coarse_segmentation_only and routing_mode != "none"
            else None
        ),
        vistapath_repository=args.vistapath_repository,
        vistapath_execution_mode=args.vistapath_execution_mode,
        include_conch=not args.fine_segmentation_only,
    ).eval()
    if args.fine_segmentation_only:
        target_text = None
    else:
        if pipeline.conch is None:
            raise RuntimeError("CONCH was not constructed for standard inference")
        encoded_names, target_text = pipeline.conch.encode_prompt_config(
            prompt_set_path
        )
        if tuple(encoded_names) != tuple(target_names(tissues)):
            raise RuntimeError(
                "Prompt class order changed while constructing CONCH text embeddings"
            )
        target_text = target_text.detach()
    segmentation_root.mkdir(parents=True, exist_ok=True)
    wsi_failure_count = 0
    trident_run_id = (
        start_trident_inference_run(
            job_root,
            {
            "task": "all+selective_segmentation",
            "wsi_dir": args.wsi_dir,
            "gpu": args.gpu,
            "gpus": args.gpus,
            "wsi_ext": args.wsi_ext,
            "custom_list_of_wsis": args.custom_list_of_wsis,
            "search_nested": bool(args.search_nested),
            "custom_mpp_keys": args.custom_mpp_keys,
            "reader_type": args.reader_type,
            "wsi_cache": args.wsi_cache,
            "cache_batch_size": args.cache_batch_size,
            "skip_errors": bool(args.skip_errors),
            "clear_dead_locks": bool(args.clear_dead_locks),
            "dead_lock_max_age_hours": args.dead_lock_max_age_hours,
            "max_workers": args.max_workers,
            "batch_size": args.batch_size,
            "seg_batch_size": effective_seg_batch_size,
            "feat_batch_size": (
                None if args.fine_segmentation_only else effective_feat_batch_size
            ),
            "mag": 20,
            "patch_size": inference_patch_size,
            "overlap": inference_overlap,
            "patch_encoder": (
                "none" if args.fine_segmentation_only else "conch_v1"
            ),
            "segmenter": args.tissue_segmenter,
            "seg_conf_thresh": args.hest_confidence_threshold,
            "remove_holes": bool(args.remove_holes),
            "remove_artifacts": bool(args.remove_artifacts),
            "remove_penmarks": bool(args.remove_penmarks),
            "min_tissue_proportion": args.min_tissue_proportion,
            "dump_patches": bool(args.dump_patches),
            "dump_patches_max": args.dump_patches_max,
            "dump_patches_format": args.dump_patches_format,
            "dump_patches_jpeg_quality": args.dump_patches_jpeg_quality,
            },
        )
        if manage_shared_run
        else None
    )

    def parent_sources():
        """Tile and encode raw WSIs, yielding one inference batch per WSI."""
        nonlocal wsi_failure_count
        assigned_paths = getattr(args, "_assigned_wsi_paths", None)
        paths = (
            [Path(path).expanduser().resolve() for path in assigned_paths]
            if assigned_paths is not None
            else discover_raw_wsis(
                args.wsi_dir,
                custom_list_of_wsis=args.custom_list_of_wsis,
                wsi_ext=args.wsi_ext,
                search_nested=args.search_nested,
                max_workers=args.max_workers,
            )
        )
        custom_mpp_by_path: dict[Path, float] = {}
        if args.custom_list_of_wsis:
            with Path(args.custom_list_of_wsis).expanduser().open(
                newline="", encoding="utf-8-sig"
            ) as stream:
                for row in csv.DictReader(stream):
                    relative = str(row.get("wsi", "")).strip()
                    mpp_text = str(row.get("mpp", "")).strip()
                    if relative and mpp_text:
                        custom_mpp_by_path[
                            (Path(args.wsi_dir).expanduser() / relative).resolve()
                        ] = float(mpp_text)
        input_root = Path(args.wsi_dir).expanduser().resolve()
        relative_paths: dict[Path, Path] = {}
        identifiers: dict[Path, str] = {}
        for original_path in paths:
            try:
                relative_path = original_path.relative_to(input_root)
            except ValueError:
                relative_path = Path(original_path.name)
            relative_paths[original_path] = relative_path
            identifiers[original_path] = stable_wsi_identifier(relative_path)
        cache_root = (
            Path(args.wsi_cache).expanduser().resolve()
            / f"segmentation_model_inference_{os.getpid()}_{time.time_ns()}"
            if args.wsi_cache
            else None
        )
        batch_size = args.cache_batch_size if cache_root is not None else len(paths)
        if cache_root is not None:
            cache_root.mkdir(parents=True, exist_ok=False)
        try:
            for batch_start in range(0, len(paths), batch_size):
                original_batch = paths[batch_start : batch_start + batch_size]
                staged_batch: list[tuple[Path, Path]] = []
                batch_cache_root = (
                    cache_root / f"batch_{batch_start // batch_size:06d}"
                    if cache_root is not None
                    else None
                )
                if batch_cache_root is not None:
                    batch_cache_root.mkdir(parents=True, exist_ok=False)
                try:
                    for original_path in original_batch:
                        if batch_cache_root is None:
                            staged_batch.append((original_path, original_path))
                            continue
                        relative_path = relative_paths[original_path]
                        staged_path = batch_cache_root / relative_path
                        staged_path.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(original_path, staged_path)
                        # MIRAX uses an index file plus a same-stem companion
                        # directory. Preserve that layout in the local cache.
                        companion = original_path.with_suffix("")
                        if original_path.suffix.lower() == ".mrxs" and companion.is_dir():
                            shutil.copytree(
                                companion,
                                staged_path.with_suffix(""),
                                copy_function=shutil.copy2,
                            )
                        staged_batch.append((original_path, staged_path))
                    for original_path, processing_path in staged_batch:
                        print(
                            f"[raw-wsi] Tiling and encoding {original_path}"
                            + (
                                f" (cached at {processing_path})"
                                if processing_path != original_path
                                else ""
                            ),
                            flush=True,
                        )
                        try:
                            parent = prepare_raw_wsi(
                                processing_path,
                                job_root,
                                pipeline.conch,
                                target_class_names=target_names(tissues),
                                target_text_embeddings=target_text,
                                tissue_segmenter=args.tissue_segmenter,
                                hest_confidence_threshold=args.hest_confidence_threshold,
                                feat_batch_size=effective_feat_batch_size,
                                assumed_source_mpp=custom_mpp_by_path.get(
                                    original_path, args.assumed_source_mpp
                                ),
                                custom_mpp_keys=args.custom_mpp_keys,
                                reader_type=args.reader_type,
                                max_workers=args.max_workers,
                                seg_batch_size=effective_seg_batch_size,
                                remove_holes=args.remove_holes,
                                remove_artifacts=args.remove_artifacts,
                                remove_penmarks=args.remove_penmarks,
                                min_tissue_proportion=args.min_tissue_proportion,
                                dump_patches=args.dump_patches,
                                dump_patches_max=args.dump_patches_max,
                                dump_patches_format=args.dump_patches_format,
                                dump_patches_jpeg_quality=(
                                    args.dump_patches_jpeg_quality
                                ),
                                state_wsi_path=original_path,
                                parent_identifier=identifiers[original_path],
                                wsi_relative_path=relative_paths[original_path],
                                patch_size=inference_patch_size,
                                overlap_pixels=inference_overlap,
                                visualization_max_dimension=(
                                    args.visualization_max_dimension
                                ),
                                device=args.device,
                            )
                            for record in parent.records:
                                record.metadata["original_parent_path"] = str(
                                    original_path
                                )
                                record.metadata["wsi_relative_path"] = str(
                                    relative_paths[original_path]
                                )
                        except Exception as error:
                            wsi_failure_count += 1
                            record_error(
                                errors_path,
                                "raw_wsi_preparation_failure",
                                original_path.stem,
                                error,
                            )
                            update_trident_wsi_state(
                                job_root,
                                original_path,
                                "raw_inference",
                                "error",
                                message=f"{type(error).__name__}: {error}",
                                wsi_identifier=identifiers[original_path],
                            )
                            print(
                                f"[ERROR] Raw WSI {original_path}: "
                                f"{type(error).__name__}: {error}",
                                flush=True,
                            )
                            if not args.skip_errors:
                                raise
                            continue
                        yield RAW_INFERENCE_DATASET_NAME, job_root, parent
                finally:
                    if batch_cache_root is not None:
                        shutil.rmtree(batch_cache_root, ignore_errors=True)
        finally:
            if cache_root is not None:
                shutil.rmtree(cache_root, ignore_errors=True)

    for dataset_name, dataset_root, parent in parent_sources():
        try:
            dataset_output = segmentation_root
            # HDF5 loading is timed inside the registry because it occurs just
            # before the generator yields this parent.  This timer covers the
            # model and output phases that follow the yield.
            post_load_started = time.perf_counter()
            result = pipeline.process_parent(
                parent,
                tissues,
                target_text,
                dataset_root,
                errors_path,
                candidate_min_probability=(
                    candidate_min_probability
                ),
                candidate_max_classes=candidate_max_classes,
                routing_mode=routing_mode,
                general_routing_rule_combination=(
                    args.general_routing_rule_combination
                ),
                target_class_probability_lower_threshold=target_class_probability_rule,
                fine_segmentation_target_classes=args.fine_segmentation_target_classes,
                max_probability_upper_threshold=max_probability_upper_threshold,
                max_probability_maximum_number=max_probability_maximum_number,
                attention_entropy_upper_threshold=attention_entropy_upper_threshold,
                attention_entropy_maximum_number=attention_entropy_maximum_number,
                disagreeing_neighbors_lower_threshold=(
                    disagreeing_neighbors_lower_threshold
                ),
                disagreeing_neighbors_maximum_number=(
                    disagreeing_neighbors_maximum_number
                ),
                softmax_probabilities_entropy_lower_threshold=(
                    softmax_probabilities_entropy_lower_threshold
                ),
                softmax_probabilities_entropy_maximum_number=(
                    softmax_probabilities_entropy_maximum_number
                ),
                maximum_percentage_for_fine_segmentation=(
                    maximum_percentage_for_fine_segmentation
                ),
                maximum_number_for_fine_segmentation=(
                    maximum_number_for_fine_segmentation
                ),
                fine_mask_output_scale=1,
                fine_batch_size=effective_vistapath_batch_size,
                fine_context_size_20x=args.vistapath_source_context_size,
                vistapath_probability_threshold=(
                    args.vistapath_probability_threshold
                ),
                fine_segmentation_empty_area_use_highest_probability=(
                    args.fine_segmentation_empty_area_use_highest_probability
                ),
                fine_segmentation_empty_area_use_largest_predicted_area=(
                    fine_segmentation_empty_area_use_largest_predicted_area
                ),
                special_rules_for_fine_segmentation=(
                    special_rules_for_fine_segmentation
                ),
                retain_fine_patch_images=(
                    args.keep_images_and_masks_of_fine_segmented_patches
                ),
                coarse_only=args.coarse_segmentation_only,
                fine_segmentation_only=args.fine_segmentation_only,
            )
            output_started = time.perf_counter()
            trident_artifact_root = job_root
            patch_count, mask_generation_seconds_by_magnification = save_parent_inference(
                dataset_output,
                parent,
                result,
                tissues,
                background_output_value=background_output_value,
                fine_segmentation_empty_area_label=(
                    fine_segmentation_empty_area_label
                ),
                fine_segmentation_empty_area_use_highest_probability=(
                    args.fine_segmentation_empty_area_use_highest_probability
                ),
                fine_segmentation_empty_area_use_coarse_label=(
                    fine_segmentation_empty_area_use_coarse_label
                ),
                fine_segmentation_empty_area_use_largest_predicted_area=(
                    fine_segmentation_empty_area_use_largest_predicted_area
                ),
                visualization_max_dimension=args.visualization_max_dimension,
                tif_mask_outputs=tif_mask_outputs,
                mask_output_format=args.mask_output_format,
                trident_thumbnail_path=(
                    trident_artifact_root
                    / "thumbnails"
                    / f"{parent.parent_stem}.jpg"
                ),
                trident_contour_path=(
                    trident_artifact_root
                    / "contours"
                    / f"{parent.parent_stem}.jpg"
                ),
                trident_patch_visualization_path=(
                    trident_artifact_root
                    / configuration_directory
                    / "visualization"
                    / f"{parent.parent_stem}.jpg"
                ),
            )
            if parent.records:
                update_trident_wsi_state(
                    job_root,
                    parent.records[0].metadata.get(
                        "original_parent_path",
                        parent.records[0].parent_path,
                    ),
                    "selective_segmentation",
                    "completed",
                    outputs={
                        "inference_h5": str(
                            dataset_output
                            / "h5_files_per_wsi"
                            / f"{parent.parent_stem}.h5"
                        ),
                        "class_color_png": str(
                            dataset_output
                            / "visualizations_only_colors"
                            / (
                                f"{parent.parent_stem}"
                                "_visualization_only_colors.png"
                            )
                        ),
                        "overlay_png": str(
                            dataset_output
                            / "visualizations_overlay"
                            / f"{parent.parent_stem}_visualization_overlay.png"
                        ),
                        "all_merged_png": str(
                            dataset_output
                            / "visualizations_all_merged"
                            / f"{parent.parent_stem}_visualization_all_merged.png"
                        ),
                        **{
                            f"{args.mask_output_format}_mask_{magnification}": str(
                                dataset_output
                                / (
                                    f"png_masks_{magnification}"
                                    if args.mask_output_format == "png"
                                    else f"tif_masks_{magnification}"
                                )
                                / (
                                    f"{parent.parent_stem}.png"
                                    if args.mask_output_format == "png"
                                    else f"{parent.parent_stem}.tif"
                                )
                            )
                            for magnification in tif_mask_outputs
                        },
                    },
                    wsi_identifier=parent.parent_stem,
                )
            output_seconds = time.perf_counter() - output_started
            size = inspect_parent_size(parent, args.wsi_dir)
            timing = WSIProcessingTiming(
                wsi_relative_path=size["wsi_relative_path"],
                wsi_file_size_in_gigabytes=(
                    size["wsi_file_size_in_gigabytes"]
                ),
                wsi_width_pixels=size["wsi_width_pixels"],
                wsi_height_pixels=size["wsi_height_pixels"],
                patch_count=len(parent.records),
                routed_patch_count=int(len(result.routed_indices)),
                fine_segmented_patch_count=sum(
                    status == "fine" for status in result.fine_segmentation_status
                ),
                tiling_seconds=parent.tiling_seconds,
                tissue_detection_seconds=parent.tissue_detection_seconds,
                encoding_seconds=parent.encoding_seconds,
                coarse_segmentation_seconds=result.coarse_segmentation_seconds,
                fine_segmentation_seconds=result.fine_segmentation_seconds,
                mask_generation_seconds=sum(
                    mask_generation_seconds_by_magnification.values()
                ),
                mask_generation_seconds_by_magnification=(
                    mask_generation_seconds_by_magnification
                ),
                output_writing_seconds=output_seconds,
                total_processing_seconds=(
                    (parent.tissue_detection_seconds or 0.0)
                    + (parent.tiling_seconds or 0.0)
                    + (parent.encoding_seconds or 0.0)
                    + (time.perf_counter() - post_load_started)
                ),
            )
            write_wsi_timing(segmentation_root, timing)
            tiling_text = (
                f"{timing.tiling_seconds:.3f}s"
                if timing.tiling_seconds is not None
                else "unavailable"
            )
            encoding_text = (
                f"{timing.encoding_seconds:.3f}s"
                if timing.encoding_seconds is not None
                else "unavailable"
            )
            tissue_text = (
                f"{timing.tissue_detection_seconds:.3f}s worker-sum"
                if timing.tissue_detection_seconds is not None
                else "unavailable"
            )
            print(
                f"{dataset_name}/{parent.parent_stem}: {patch_count} patches; "
                f"tiling={tiling_text}; "
                f"tissue_detection={tissue_text}; "
                f"encoding={encoding_text}; "
                f"coarse={timing.coarse_segmentation_seconds:.3f}s; "
                f"fine={timing.fine_segmentation_seconds:.3f}s; "
                f"mask_generation={timing.mask_generation_seconds:.3f}s "
                f"{timing.mask_generation_seconds_by_magnification}; "
                f"total={timing.total_processing_seconds:.3f}s",
                flush=True,
            )
        except Exception as error:
            wsi_failure_count += 1
            parent_identity = (
                parent.records[0].metadata.get(
                    "original_parent_path", parent.records[0].parent_path
                )
                if parent.records
                else parent.parent_stem
            )
            record_error(
                errors_path,
                "wsi_inference_failure",
                parent.parent_stem,
                error,
            )
            update_trident_wsi_state(
                job_root,
                parent_identity,
                "selective_segmentation",
                "error",
                message=f"{type(error).__name__}: {error}",
                wsi_identifier=parent.parent_stem,
            )
            print(
                f"[ERROR] Inference for {parent.parent_stem}: "
                f"{type(error).__name__}: {error}",
                flush=True,
            )
            if not args.skip_errors:
                raise
    if manage_shared_run:
        finalize_trident_inference_run(
            job_root,
            trident_run_id,
            status=(
                "completed_with_errors"
                if wsi_failure_count
                else "completed"
            ),
            error=(
                f"{wsi_failure_count} WSI failures"
                if wsi_failure_count
                else None
            ),
        )
    metadata_directory = segmentation_root / "metadata"
    if manage_shared_run or worker_index == 0:
        _write_run_metadata_readme(metadata_directory)
    write_json_atomic(
        metadata_directory
        / (
            "run.json"
            if manage_shared_run
            else f"run.worker_{int(worker_index):03d}.json"
        ),
        {
            "routing_configurations": {
                "target_class_probability_lower_threshold": target_class_probability_rule,
                "routing_mode": (
                    "rule_based"
                    if routing_mode == "rule_based_manual"
                    else routing_mode
                ),
                "general_routing_rule_combination": (
                    args.general_routing_rule_combination
                ),
                "max_softmax_probability_upper_threshold": (
                    max_probability_upper_threshold
                ),
                "max_softmax_probability_limit_for_number_of_patches": (
                    max_probability_maximum_number
                ),
                "attention_entropy_upper_threshold": (
                    attention_entropy_upper_threshold
                ),
                "attention_entropy_limit_for_number_of_patches": (
                    attention_entropy_maximum_number
                ),
                "disagreeing_neighbors_lower_threshold": (
                    disagreeing_neighbors_lower_threshold
                ),
                "disagreeing_neighbors_limit_for_number_of_patches": (
                    disagreeing_neighbors_maximum_number
                ),
                "softmax_probabilities_entropy_lower_threshold": (
                    softmax_probabilities_entropy_lower_threshold
                ),
                "softmax_probabilities_entropy_limit_for_number_of_patches": (
                    softmax_probabilities_entropy_maximum_number
                ),
                "fine_segmentation_limit_for_percentage_of_patches": (
                    maximum_percentage_for_fine_segmentation
                ),
                "fine_segmentation_limit_for_number_of_patches": (
                    maximum_number_for_fine_segmentation
                ),
            },
            "candidate_fine_segmentation_class_min_softmax_probability": (
                candidate_min_probability
            ),
            "fine_segmentation_target_classes": args.fine_segmentation_target_classes,
            "vistapath_execution_mode": args.vistapath_execution_mode,
            "vistapath_source_context_size_20x": args.vistapath_source_context_size,
            "vistapath_batch_size": effective_vistapath_batch_size,
            "vistapath_batch_unit": (
                "crops"
                if args.vistapath_execution_mode != "official-script"
                else "one_crop_per_official_process"
            ),
            "vistapath_spatial_prompt": (
                None
                if args.coarse_segmentation_only
                else "none"
                if args.vistapath_execution_mode in {"official-script", "batched-official"}
                else "centered_box" if args.fine_segmentation_only else "none"
            ),
            "max_number_of_candidate_classes_for_fine_segmentation": (
                candidate_max_classes
            ),
            "fine_segmentation_empty_area_label": (
                "coarse_segmentation_label"
                if fine_segmentation_empty_area_use_coarse_label
                else (
                    "class_with_largest_predicted_area"
                    if fine_segmentation_empty_area_use_largest_predicted_area
                    else fine_segmentation_empty_area_label
                )
            ),
            "fine_segmentation_empty_area_use_coarse_label": bool(
                fine_segmentation_empty_area_use_coarse_label
            ),
            "fine_segmentation_empty_area_use_largest_predicted_area": bool(
                fine_segmentation_empty_area_use_largest_predicted_area
            ),
            "fine_segmentation_empty_area_use_highest_probability": bool(
                args.fine_segmentation_empty_area_use_highest_probability
            ),
            "wsi_dir": args.wsi_dir,
            "gpu": args.gpu,
            "gpus": args.gpus,
            "wsi_identifier_scheme": "original_trident_filename_stem",
            "tissue_segmenter": args.tissue_segmenter,
            "hest_confidence_threshold": (
                args.hest_confidence_threshold
                if args.tissue_segmenter == "hest"
                else None
            ),
            "segmentation_confidence_threshold": args.hest_confidence_threshold,
            "custom_mpp_keys": args.custom_mpp_keys,
            "reader_type": args.reader_type,
            "wsi_cache": args.wsi_cache,
            "cache_batch_size": args.cache_batch_size,
            "skip_errors": bool(args.skip_errors),
            "clear_dead_locks": bool(args.clear_dead_locks),
            "dead_lock_max_age_hours": args.dead_lock_max_age_hours,
            "max_workers": args.max_workers,
            "batch_size": args.batch_size,
            "seg_batch_size": effective_seg_batch_size,
            "remove_holes": bool(args.remove_holes),
            "remove_artifacts": bool(args.remove_artifacts),
            "remove_penmarks": bool(args.remove_penmarks),
            "min_tissue_proportion": args.min_tissue_proportion,
            "dump_patches": bool(args.dump_patches),
            "dump_patches_max": args.dump_patches_max,
            "dump_patches_format": args.dump_patches_format,
            "dump_patches_jpeg_quality": args.dump_patches_jpeg_quality,
            "target_magnification": 20.0,
            "target_mpp": 0.5,
            "patch_size": inference_patch_size,
            "patch_overlap_pixels": inference_overlap,
            "patch_encoder": (
                "none" if args.fine_segmentation_only else "conch_v1"
            ),
            "feat_batch_size": (
                None if args.fine_segmentation_only else effective_feat_batch_size
            ),
            "coarse_only_segmentation": bool(args.coarse_segmentation_only),
            "fine_segmentation_only": bool(args.fine_segmentation_only),
        },
    )
    return 0

def _inference_worker_entry(
    args,
    gpu_id: int,
    worker_index: int,
    assigned_paths: list[str],
    result_queue,
) -> None:
    """Run one spawn-safe GPU worker and report its terminal status."""
    import traceback

    try:
        worker_args = argparse.Namespace(**vars(args))
        worker_args.device = f"cuda:{gpu_id}" if gpu_id >= 0 else "cpu"
        worker_args.gpu = gpu_id
        worker_args.gpus = None
        worker_args._manage_shared_run = False
        worker_args._inference_worker_index = worker_index
        worker_args._assigned_wsi_paths = list(assigned_paths)
        status = _command_infer_single(worker_args)
        result_queue.put(
            {
                "worker_index": worker_index,
                "gpu_id": gpu_id,
                "status": int(status),
                "error": None,
            }
        )
    except BaseException as error:
        result_queue.put(
            {
                "worker_index": worker_index,
                "gpu_id": gpu_id,
                "status": 1,
                "error": f"{type(error).__name__}: {error}\n{traceback.format_exc()}",
            }
        )
        raise

def _merge_inference_worker_errors(segmentation_root: Path) -> bool:
    """Merge isolated worker error logs into the public run-level error log."""
    worker_root = segmentation_root / "worker_errors"
    public_path = segmentation_root / "errors.txt"
    sources = sorted(worker_root.glob("worker_*_errors.txt"))
    nonempty = [path for path in sources if path.is_file() and path.stat().st_size]
    if nonempty:
        public_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = public_path.with_name(
            f"{public_path.name}.partial.{os.getpid()}"
        )
        with temporary.open("w", encoding="utf-8") as output:
            for path in nonempty:
                text = path.read_text(encoding="utf-8")
                output.write(text)
                if text and not text.endswith("\n"):
                    output.write("\n")
        temporary.replace(public_path)
    shutil.rmtree(worker_root, ignore_errors=True)
    return bool(nonempty)

def _round_robin_wsi_shards(
    paths: list[Path],
    worker_count: int,
) -> list[list[str]]:
    """Assign each complete WSI to exactly one worker deterministically."""
    if worker_count <= 0:
        raise ValueError("worker_count must be positive")
    shards: list[list[str]] = [[] for _ in range(worker_count)]
    for index, path in enumerate(paths):
        shards[index % worker_count].append(str(path))
    return shards

def command_infer(args: argparse.Namespace) -> int:
    """Run inference locally or distribute complete WSIs across devices.

    Args:
        args: Parsed input discovery, target prompt, routing, checkpoint, device,
            and output options.

    Returns:
        ``0`` after all assigned WSIs complete and run metadata is finalized.

    Raises:
        ValueError: If devices, target specifications, routing options, or input
            paths violate the inference contract.
        RuntimeError: If CUDA, multiprocessing, model loading, or WSI processing
            fails and the failure is not configured to be skipped.
    """
    # Without --gpus, preserve original TRIDENT's single --gpu behavior. With
    # --gpus, complete WSIs are assigned to isolated spawned workers.
    requested_gpus = args.gpus
    if requested_gpus is None:
        args.device = f"cuda:{args.gpu}" if args.gpu >= 0 else "cpu"
        return _command_infer_single(args)

    # Remove repeated CUDA IDs without changing the user's device priority.
    gpu_ids: list[int] = []
    seen_cuda_ids: set[int] = set()
    for gpu_id in requested_gpus:
        gpu_id = int(gpu_id)
        if gpu_id >= 0 and gpu_id in seen_cuda_ids:
            continue
        if gpu_id >= 0:
            seen_cuda_ids.add(gpu_id)
        gpu_ids.append(gpu_id)
    if not gpu_ids:
        raise ValueError("--gpus requires at least one GPU index")
    if args.gpu != 0:
        print("[warning] --gpu is ignored when --gpus is supplied", flush=True)
    if len(gpu_ids) == 1:
        args.device = f"cuda:{gpu_ids[0]}" if gpu_ids[0] >= 0 else "cpu"
        args.gpu = gpu_ids[0]
        return _command_infer_single(args)

    import multiprocessing as mp
    import queue
    import torch

    cuda_ids = [gpu_id for gpu_id in gpu_ids if gpu_id >= 0]
    if cuda_ids and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable but --gpus requested CUDA devices")
    device_count = torch.cuda.device_count() if cuda_ids else 0
    invalid_ids = [gpu_id for gpu_id in cuda_ids if gpu_id >= device_count]
    if invalid_ids:
        raise ValueError(
            f"Invalid CUDA device indices {invalid_ids}; visible device count is "
            f"{device_count}"
        )
    if args.max_workers is not None and args.max_workers > 0:
        requested_cpu_workers = args.max_workers * len(gpu_ids)
        available_cpus = os.cpu_count() or 1
        if requested_cpu_workers > available_cpus:
            print(
                f"[warning] --max_workers is per inference worker: "
                f"{args.max_workers} x {len(gpu_ids)} = {requested_cpu_workers}, "
                f"but only {available_cpus} CPUs are visible",
                flush=True,
            )

    from ..common.data.raw_wsi import (
        TRIDENT_PATCH_SIZE,
        clear_trident_dead_locks,
        discover_raw_wsis,
        finalize_trident_inference_run,
        stable_wsi_identifier,
        start_trident_inference_run,
        trident_configuration_directory,
    )
    from .targets import resolve_inference_targets
    if not args.wsi_dir:
        raise ValueError("--wsi_dir is required for inference")
    job_root = Path(args.job_dir).expanduser().resolve()
    inference_patch_size = (
        int(args.fine_segmentation_only_patch_size)
        if args.fine_segmentation_only
        else TRIDENT_PATCH_SIZE
    )
    inference_overlap = 0 if args.fine_segmentation_only else int(args.overlap)
    if inference_overlap < 0 or inference_overlap >= inference_patch_size:
        raise ValueError(
            "--overlap must be at least zero and smaller than the patch size"
        )
    segmentation_root = (
        job_root
        / trident_configuration_directory(inference_patch_size, inference_overlap)
        / "segmentation_pipeline_outputs"
    )
    shutil.rmtree(segmentation_root / "worker_errors", ignore_errors=True)
    (segmentation_root / "errors.txt").unlink(missing_ok=True)
    metadata_directory = segmentation_root / "metadata"
    if metadata_directory.is_dir():
        (metadata_directory / "run.json").unlink(missing_ok=True)
        for stale_metadata in metadata_directory.glob("run.worker_*.json"):
            stale_metadata.unlink(missing_ok=True)
    if args.clear_dead_locks:
        result = clear_trident_dead_locks(
            job_root, max_age_hours=args.dead_lock_max_age_hours
        )
        print(f"TRIDENT stale-lock cleanup: {result}", flush=True)
    paths = discover_raw_wsis(
        args.wsi_dir,
        custom_list_of_wsis=args.custom_list_of_wsis,
        wsi_ext=args.wsi_ext,
        search_nested=args.search_nested,
        max_workers=args.max_workers,
    )
    prompt_set_path, tissues, background_output_value = resolve_inference_targets(
        target_classes=args.target_classes,
        prompt_set_path=args.prompt_set_path,
        generated_prompt_path=(
            segmentation_root
            / "prompt_sets"
            / "generated_target_prompt_set.json"
        ),
        visualization_colors=args.visualization_colors_of_classes,
        mask_values=args.mask_values_of_classes,
        background_output_value=(
            args.mask_value_for_areas_excluded_by_tissue_segmenter
        ),
    )
    _validate_fine_segmentation_empty_area_options(args)
    _resolve_fine_segmentation_empty_area_label(
        args.fine_segmentation_empty_area_label,
        tissues,
        background_output_value,
    )
    worker_args = argparse.Namespace(**vars(args))
    worker_args.target_classes = None
    worker_args.prompt_set_path = str(prompt_set_path)
    worker_args.visualization_colors_of_classes = None
    worker_args.mask_values_of_classes = None
    worker_args.mask_value_for_areas_excluded_by_tissue_segmenter = None
    worker_args.clear_dead_locks = False

    run_id = start_trident_inference_run(
        job_root,
        {
            "task": "all+selective_segmentation",
            "wsi_dir": args.wsi_dir,
            "wsi_count": len(paths),
            "gpus": gpu_ids,
            "worker_count": len(gpu_ids),
            "multi_gpu_wsi_sharding": "round_robin",
        },
    )
    # Stable discovery plus round-robin assignment makes WSI ownership
    # reproducible and prevents two workers from writing the same output.
    shards = _round_robin_wsi_shards(paths, len(gpu_ids))

    context = mp.get_context("spawn")
    result_queue = context.Queue()
    processes: list[tuple[int, int, mp.Process]] = []
    run_error: str | None = None
    try:
        for worker_index, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
            if not shard:
                continue
            process = context.Process(
                target=_inference_worker_entry,
                args=(worker_args, gpu_id, worker_index, shard, result_queue),
                name=f"segmentation-inference-gpu-{gpu_id}",
            )
            process.start()
            processes.append((worker_index, gpu_id, process))
        for _, _, process in processes:
            process.join()

        messages: dict[int, dict] = {}
        for _ in processes:
            try:
                message = result_queue.get(timeout=2)
            except queue.Empty:
                break
            messages[int(message["worker_index"])] = message
        failures: list[str] = []
        for worker_index, gpu_id, process in processes:
            message = messages.get(worker_index)
            if process.exitcode != 0 or message is None or message.get("status") != 0:
                detail = message.get("error") if message else "worker returned no status"
                failures.append(
                    f"worker={worker_index} gpu={gpu_id} exit={process.exitcode}: {detail}"
                )
        if failures:
            run_error = "\n".join(failures)
            raise RuntimeError("One or more inference workers failed:\n" + run_error)
    except BaseException as error:
        run_error = run_error or f"{type(error).__name__}: {error}"
        for _, _, process in processes:
            if process.is_alive():
                process.terminate()
        for _, _, process in processes:
            process.join()
        raise
    finally:
        had_wsi_errors = _merge_inference_worker_errors(segmentation_root)
        if run_error:
            errors_path = segmentation_root / "errors.txt"
            existing = (
                errors_path.read_text(encoding="utf-8")
                if errors_path.is_file()
                else ""
            )
            temporary_errors = errors_path.with_name(
                f"{errors_path.name}.partial.{os.getpid()}"
            )
            temporary_errors.parent.mkdir(parents=True, exist_ok=True)
            temporary_errors.write_text(
                existing
                + ("\n" if existing and not existing.endswith("\n") else "")
                + "[multi_gpu_worker_failure]\n"
                + run_error
                + "\n",
                encoding="utf-8",
            )
            temporary_errors.replace(errors_path)
        _write_run_metadata_readme(metadata_directory)
        worker_metadata = sorted(metadata_directory.glob("run.worker_*.json"))
        if worker_metadata:
            metadata = json.loads(worker_metadata[0].read_text(encoding="utf-8"))
            metadata["gpu"] = None
            metadata["gpus"] = gpu_ids
            metadata["multi_gpu_wsi_sharding"] = "round_robin"
            metadata["wsi_identifier_scheme"] = "original_trident_filename_stem"
            write_json_atomic(metadata_directory / "run.json", metadata)
            for path in worker_metadata:
                path.unlink(missing_ok=True)
        elif not (metadata_directory / "run.json").exists():
            write_json_atomic(
                metadata_directory / "run.json",
                {
                    "gpu": None,
                    "gpus": gpu_ids,
                    "multi_gpu_wsi_sharding": "round_robin",
                    "wsi_identifier_scheme": "original_trident_filename_stem",
                    "worker_initialization_failed": True,
                },
            )
        finalize_trident_inference_run(
            job_root,
            run_id,
            status=(
                "error"
                if run_error
                else "completed_with_errors"
                if had_wsi_errors
                else "completed"
            ),
            error=run_error,
        )
        result_queue.close()
        result_queue.join_thread()
    return 0


def configure_parser(infer: argparse.ArgumentParser) -> None:
    """Add all raw-WSI inference arguments to a dedicated parser.

    Learned-contract geometry is intentionally fixed: normal mode uses CONCH-v1
    on 224-pixel 20x tiles, whereas fine-only mode uses a 512-pixel 20x grid.
    Original TRIDENT controls are exposed only when they preserve that contract.
    """
    add_inference_base_arguments(infer)
    # Device assignment is WSI-level; --gpus activates multiprocessing.
    infer.add_argument(
            "--gpu",
            type=int,
            default=0,
            help="Deprecated single GPU index; use --gpus for WSI-level parallelism.",
        )
    infer.add_argument(
            "--gpus",
            type=int,
            nargs="+",
            default=None,
            help=(
                "Space-separated GPU indices. Complete WSIs are distributed across "
                "spawned per-GPU workers in round-robin order."
            ),
        )
    # Targets come from ordered CLI names or one complete prompt-set JSON,
    # never both. Colors and mask values remain aligned with class order.
    infer.add_argument(
            "--target-classes",
            "--target_classes",
            nargs="+",
            help=(
                "Ordered target class names. Underscores are converted to spaces. "
                "This creates segmentation_pipeline_outputs/prompt_sets/"
                "generated_target_prompt_set.json below the fixed TRIDENT "
                "configuration directory in --job_dir."
            ),
        )
    infer.add_argument(
            "--visualization_colors_of_classes",
            nargs="+",
            type=_rgb_color,
            metavar="R,G,B",
            help=(
                "Required with --target-classes. Supply exactly one RGB color per "
                "class in the same order, for example: "
                "--visualization_colors_of_classes 255,0,0 0,255,0"
            ),
        )
    infer.add_argument(
            "--mask_values_of_classes",
            nargs="+",
            type=int,
            metavar="VALUE",
            help=(
                "Optional uint8 output-mask value for every target class, in the "
                "same order. When omitted, values are exactly 1, 2, ... in target-"
                "class order; these values must not collide with the configured "
                "tissue-segmenter background value."
            ),
        )
    infer.add_argument(
            "--mask_value_for_areas_excluded_by_tissue_segmenter",
            type=int,
            default=None,
            metavar="VALUE",
            help=(
                "Output-mask value for areas excluded by the TRIDENT tissue "
                "segmenter. Defaults to 0 when --target-classes generates a prompt "
                "set; an existing prompt-set JSON supplies its own value."
            ),
        )
    infer.add_argument(
            "--prompt-set-path",
            "--prompt_set_path",
            help=(
                "Existing prompt-set JSON containing ordered classnames, aliases, "
                "templates, output_mask and visualization colors."
            ),
        )
    infer.add_argument(
            "--vistapath-checkpoint",
            default=DEFAULT_VISTAPATH_CHECKPOINT,
            help=(
                "Current VISTA-Path Swin/Mask2Former checkpoint for routed crops. "
                "Defaults to the staged current checkpoint."
            ),
        )
    infer.add_argument(
            "--vistapath-repository",
            default=str(REPOSITORY_ROOT / "external/VISTA-PATH"),
            help="Path to the current official VISTA-PATH repository.",
        )
    infer.add_argument(
            "--vistapath-execution-mode",
            choices=("batched-official", "official-script", "model-wrapper"),
            default="batched-official",
            help=(
                "By default, batch routed crops through one loaded model while "
                "reproducing the official inference.py per-crop tissue gate, "
                "adaptive thresholds, and categorical merge. 'official-script' "
                "starts the unchanged inference.py separately for every crop; "
                "'model-wrapper' retains the earlier non-equivalent behavior."
            ),
        )
    infer.add_argument(
            "--vistapath-source-context-size",
            "--vistapath_source_context_size",
            type=int,
            choices=(224, 512, 1024),
            default=1024,
            metavar="PIXELS",
            help=(
                "Square 20x source context supplied to VISTA-Path for each routed "
                "hybrid patch. Defaults to 1024. Use 224 to send exactly the "
                "selected CONCH patch without surrounding context."
            ),
        )
    infer.add_argument(
            "--vistapath-probability-threshold",
            type=_probability,
            default=None,
            help=(
                "Optional fixed foreground threshold. Omit to use the current "
                "official adaptive Otsu threshold on each full source context."
            ),
        )
    infer.add_argument(
            "--fine-segmentation-empty-area-label",
            type=int,
            default=None,
            metavar="LABEL",
            help=(
                "Output-mask label written inside a successfully fine-segmented "
                "VISTA-Path crop where no candidate class reaches the foreground "
                "threshold. It must equal the configured background label or one "
                "of the configured target-class mask values. In normal coarse-to-"
                "fine inference, omission keeps the official script's background "
                "label in batched-official/official-script mode, or the routed patch's CONCH "
                "label in model-wrapper mode. In --fine-segmentation-only, "
                "model-wrapper mode defaults to the largest predicted class."
            ),
        )
    infer.add_argument(
            "--fine-segmentation-empty-area-use-highest-probability",
            action="store_true",
            help=(
                "For pixels where no VISTA-Path candidate reaches the foreground "
                "threshold, write the output label of the candidate with the "
                "highest foreground probability at that pixel. Failed crops "
                "still use --fine-segmentation-empty-area-label."
            ),
        )
    infer.add_argument(
            "--fine-segmentation-empty-area-use-largest-predicted-area",
            action="store_true",
            help=(
                "For pixels where no VISTA-Path candidate reaches the foreground "
                "threshold, write the output label of the candidate whose "
                "thresholded mask has the largest predicted area in that crop. "
                "Exact area ties use the first candidate in prompt order."
            ),
        )
    infer.add_argument(
            "--vistapath-batch-size",
            type=_candidate_class_count,
            default=None,
            help=(
                "Maximum number of complete crops in one batched VISTA-Path "
                "GPU forward pass. All target-class prompts for each crop are "
                "processed together. When omitted, inherits --batch_size."
            ),
        )
    infer.add_argument(
            "--fine-segmentation-target-classes", nargs="+",
            help="Run only these configured class texts on every routed patch, regardless of CONCH candidate filtering.",
        )
    infer.add_argument(
            "--target-class-probability-lower-threshold", nargs=2,
            metavar=("CLASS", "PROBABILITY"),
            help="General routing condition: this class's raw CONCH softmax >= PROBABILITY. Combines with general rules and shares their overall cap.",
        )
    infer.add_argument(
            "--special-rule-for-fine-segmentation",
            "--special_rule_for_fine_segmentation",
            dest="special_rule_for_fine_segmentation",
            action=_StartSpecialFineSegmentationRule,
            metavar="TARGET_CLASS",
            help=(
                "Start a repeatable class-specific fine-segmentation routing rule. "
                "Add any optional special-rule bounds below; supplied bounds are "
                "intersected inclusively. The named class is forced into selected "
                "patches' VISTA-Path prompts."
            ),
        )
    def add_special_rule_field(*names, field, value_type, metavar, help):
            infer.add_argument(
                *names,
                dest=f"special_rule_field_{field}",
                action=_SetSpecialFineSegmentationRuleField,
                rule_field=field,
                type=value_type,
                metavar=metavar,
                help=help,
            )
    add_special_rule_field(
            "--min-cosine-similarity-of-target-class",
            "-min-cosine-similarity-of-target-class",
            "-min_cosine_similarity_of_target_class",
            field="minimum_target_cosine_similarity",
            value_type=_cosine_similarity,
            metavar="SIMILARITY",
            help="Inclusive lower raw-CONCH cosine-similarity bound for the rule class.",
        )
    add_special_rule_field(
            "--max-cosine-similarity-of-target-class",
            "-max-cosine-similarity-of-target-class",
            "-max_cosine_similarity_of_target_class",
            field="maximum_target_cosine_similarity",
            value_type=_cosine_similarity,
            metavar="SIMILARITY",
            help="Inclusive upper raw-CONCH cosine-similarity bound for the rule class.",
        )
    add_special_rule_field(
            "--min-softmax-probability-of-target-class",
            "--min-softmax-probability",
            "-min_softmax_probability_of_target_class",
            "-min_softmax_probability",
            field="minimum_target_softmax_probability",
            value_type=_probability,
            metavar="PROBABILITY",
            help="Inclusive lower raw-CONCH probability bound for the rule class.",
        )
    add_special_rule_field(
            "--max-softmax-probability-of-target-class",
            "--max-softmax-probability",
            "-max_softmax_probability_of_target_class",
            "-max_softmax_probability",
            field="maximum_target_softmax_probability",
            value_type=_probability,
            metavar="PROBABILITY",
            help="Inclusive upper raw-CONCH probability bound for the rule class.",
        )
    add_special_rule_field(
            "--min-attention-entropy",
            "-min_attention_entropy",
            field="minimum_attention_normalized_entropy",
            value_type=_probability,
            metavar="ENTROPY",
            help="Inclusive lower normalized CONCH-attention entropy bound.",
        )
    add_special_rule_field(
            "--max-attention-entropy",
            "-max_attention_entropy",
            field="maximum_attention_normalized_entropy",
            value_type=_probability,
            metavar="ENTROPY",
            help="Inclusive upper normalized CONCH-attention entropy bound.",
        )
    add_special_rule_field(
            "--min-neighbor-disagreement",
            "-min_neighbor_disagreement",
            "-min_neighbor_disagrement",
            field="minimum_disagreeing_neighbors",
            value_type=int,
            metavar="COUNT",
            help="Inclusive lower bound on disagreeing neighbors (0 through 8).",
        )
    add_special_rule_field(
            "--max-neighbor-disagreement",
            "-max_neighbor_disagreement",
            "-max_neighbor_disagrement",
            field="maximum_disagreeing_neighbors",
            value_type=int,
            metavar="COUNT",
            help="Inclusive upper bound on disagreeing neighbors (0 through 8).",
        )
    add_special_rule_field(
            "--min-softmax-probability-entropy",
            "-min_softmax_probability_entropy",
            field="minimum_softmax_probabilities_normalized_entropy",
            value_type=_probability,
            metavar="ENTROPY",
            help="Inclusive lower normalized target-softmax entropy bound.",
        )
    add_special_rule_field(
            "--max-softmax-probability-entropy",
            "-max_softmax_probability_entropy",
            field="maximum_softmax_probabilities_normalized_entropy",
            value_type=_probability,
            metavar="ENTROPY",
            help="Inclusive upper normalized target-softmax entropy bound.",
        )
    add_special_rule_field(
            "--max-number-of-selected-patches-with-this-rule",
            "-max_number_of_selected_patches_with_this_rule",
            field="maximum_number",
            value_type=_nonnegative_integer_or_unlimited,
            metavar="COUNT",
            help=(
                "Per-WSI sequential cap for the current special rule (default: 1000); "
                "use 'unlimited' to disable the cap."
            ),
        )
    _add_candidate_probability_argument(infer)
    _add_candidate_count_argument(infer)
    infer.add_argument(
            "--max-probability-upper-threshold",
            "--max_probability_upper_threshold",
            nargs="*",
            help=(
                "Activate raw-CONCH maximum-probability routing. Patches whose maximum "
                "raw target softmax probability is <= THRESHOLD are routed. Optionally "
                "supply MAXIMUM_NUMBER to keep only the strongest matches. Syntax: "
                "[THRESHOLD [MAXIMUM_NUMBER]]; the bare option uses threshold 0.75 "
                "and leaves the rule uncapped unless MAXIMUM_NUMBER is supplied."
            ),
        )
    infer.add_argument(
            "--attention-entropy-upper-threshold",
            "--attention_entropy_upper_threshold",
            nargs="*",
            help=(
                "Activate focused-attention routing. Patches with normalized_entropy "
                "<= THRESHOLD are routed. Optionally supply MAXIMUM_NUMBER to keep only "
                "the most focused matches. Syntax: [THRESHOLD [MAXIMUM_NUMBER]]; the "
                "bare option uses threshold 0.25; no per-rule cap applies by default."
            ),
        )
    infer.add_argument(
            "--disagreeing-neighbors-lower-threshold",
            "--disagreeing_neighbors_lower_threshold",
            nargs="*",
            help=(
                "Activate neighbor-disagreement routing when "
                "number_of_disagreeing_neighbors >= THRESHOLD. Optionally supply "
                "MAXIMUM_NUMBER to keep matches with the most disagreeing neighbors. "
                "Syntax: [THRESHOLD [MAXIMUM_NUMBER]]; the bare option uses 2 and "
                "no per-rule cap applies by default."
            ),
        )
    infer.add_argument(
            "--softmax-probabilities-entropy-lower-threshold",
            "--softmax_probabilities_entropy_lower_threshold",
            nargs="*",
            help=(
                "Activate normalized raw-CONCH target-softmax entropy routing. "
                "Patches with entropy >= THRESHOLD are routed. Optionally supply "
                "MAXIMUM_NUMBER to keep the highest-entropy matches. Syntax: "
                "[THRESHOLD [MAXIMUM_NUMBER]]; the bare option uses 0.25 and "
                "no per-rule cap applies by default."
            ),
        )
    infer.add_argument(
            "--general-routing-rule-combination",
            choices=("union", "intersection"),
            default="union",
            help=(
                "How enabled general routing rules are combined. 'union' is the "
                "backward-compatible default and applies per-rule caps before OR. "
                "'intersection' requires every enabled rule, ignores per-rule caps, "
                "and applies only the optional overall fine-segmentation limit."
            ),
        )
    infer.add_argument(
            "--maximum-percentage-for-fine-segmentation",
            "--maximum_percentage_for_fine_segmentation",
            type=float,
            help="Optional manual-mode per-WSI routing fraction between 0 and 1.",
        )
    infer.add_argument(
            "--maximum-number-for-fine-segmentation",
            "--maximum_number_for_fine_segmentation",
            type=int,
            help="Optional non-negative manual-mode per-WSI patch-count limit.",
        )
    infer.add_argument(
            "--job_dir",
            required=True,
            help=(
                "Standard TRIDENT job directory. Tiling, CONCH features, run state, "
                "and selective-segmentation outputs are all written below this root."
            ),
        )
    infer.add_argument(
        "--tif-mask-output",
            "--tif_mask_output",
            nargs="+",
            default=["20x"],
            metavar="MAGNIFICATION",
            help=(
                "Full-WSI categorical TIFF mask output: 20x, 40x, or '20x 40x'. "
                "The default is 20x. At 40x, coordinates and 224x224 patch masks "
                "are doubled to 448x448. Fine probabilities are bilinearly "
                "restored using saved full-context adaptive thresholds."
        ),
    )
    infer.add_argument(
        "--mask-output-format",
        choices=("bigtiff", "png"),
        default="png",
        help=(
            "Full-resolution mask storage backend. 'png' (the default) allocates "
            "one complete uint8 "
            "WSI mask in RAM, writes CONCH labels first, overwrites them with final "
            "categorical VISTA-Path crops, and saves one lossless PNG. The PNG "
            "backend requires zero CONCH overlap and the current batched-official "
            "VISTA-Path backend. 'bigtiff' retains the memory-bounded streamed "
            "512x512-tile writer for overlapping or low-RAM runs."
        ),
    )
    infer.add_argument(
            "--overlap",
            type=int,
            default=0,
            metavar="PIXELS",
            help=(
                "Overlap in 20x pixels between neighboring 224x224 CONCH tiles. "
                "The default is 0, matching Original TRIDENT. Use 168 pixels "
                "for CONCH's published 75%% whole-slide segmentation setting. "
                "Overlapping "
                "coarse class cosine similarities are uniformly averaged per "
                "pixel before argmax. Fine-segmentation-only mode always uses "
                "a non-overlapping grid whose size is controlled by "
                "--fine-segmentation-only-patch-size."
            ),
        )
    infer.add_argument(
            "--visualization_max_dimension",
            type=_positive_integer,
            default=1000,
            metavar="PIXELS",
            help=(
                "Positive integer maximum pixel size of the longest side of compact "
                "PNG overview visualizations. Defaults to 1000, matching original "
                "TRIDENT. It does not change HDF5 evidence or full-resolution TIFF "
                "masks. Choosing a very large value may substantially increase RAM "
                "use, visualization rendering time, PNG size, and the dimensions of "
                "the five-panel merged image."
            ),
        )
    infer.add_argument(
            "--keep-images-and-masks-of-fine-segmented-patches",
            action="store_true",
            help=(
                "Save one audit PNG per successfully fine-segmented patch, containing "
                "the original patch, colored multiclass mask, coordinates, and color "
                "legend. When omitted, fine_segmented_patches_images/ is not created."
            ),
        )
    infer.add_argument(
            "--coarse-segmentation-only",
            dest="coarse_segmentation_only",
            action="store_true",
            help=(
                "Stop after coarse classification; skip routing and VISTA-Path fine "
                "segmentation."
            ),
        )
    infer.add_argument(
            "--fine-segmentation-only",
            action="store_true",
            help=(
                "Bypass CONCH and every routing/candidate-selection rule. Apply "
                "VISTA-Path to every tissue-retained patch in a native, 20x, "
                "zero-overlap TRIDENT grid for every configured target class."
            ),
        )
    infer.add_argument(
            "--fine-segmentation-only-patch-size",
            type=int,
            choices=(224, 512, 1024),
            default=512,
            metavar="PIXELS",
            help=(
                "Native square 20x crop size used by --fine-segmentation-only. "
                "Defaults to 512, matching the paper's sampled training field; "
                "224 tests the model at its native input resolution; 1024 matches "
                "the official paper-era inference.py default. Every crop is "
                "processed at the model's 224x224 input resolution."
            ),
        )
    infer.add_argument(
            "--wsi_dir",
            help=(
                "Required directory containing WSI files. Top-level files only by "
                "default; pass --search_nested to include slides in subdirectories."
            ),
        )
    infer.add_argument(
            "--wsi_ext",
            type=str,
            nargs="+",
            default=None,
            help="Optional list of allowed WSI file extensions.",
        )
    infer.add_argument(
            "--custom_list_of_wsis",
            help=(
                "Optional CSV containing a 'wsi' column of paths relative to "
                "--wsi_dir and an optional 'mpp' column."
            ),
        )
    infer.add_argument(
            "--search_nested",
            action="store_true",
            help="Recursively discover WSIs in subdirectories below --wsi_dir.",
        )
    infer.add_argument("--assumed-source-mpp", type=float)
    infer.add_argument(
            "--custom_mpp_keys",
            nargs="+",
            default=None,
            help="Additional embedded metadata keys to search for source MPP.",
        )
    infer.add_argument(
            "--reader_type",
            choices=["openslide", "image", "cucim", "sdpc", "omezarr", "czi"],
            default=None,
            help="Force a TRIDENT WSI reader; the default selects it by extension.",
        )
    infer.add_argument(
            "--wsi_cache",
            help="Optional fast local directory used to stage input WSIs in batches.",
        )
    infer.add_argument(
            "--cache_batch_size",
            type=int,
            default=32,
            help="Number of WSIs staged in --wsi_cache at once. Defaults to 32.",
        )
    infer.add_argument(
            "--skip_errors",
            dest="skip_errors",
            action="store_true",
            default=False,
            help="Log a failed WSI and continue processing the remaining inputs.",
        )
    infer.add_argument(
            "--clear_dead_locks",
            action="store_true",
            help="Remove stale TRIDENT lock files before inference.",
        )
    infer.add_argument(
            "--dead_lock_max_age_hours",
            type=float,
            default=24.0,
            help="Legacy-lock age used by conservative stale-lock cleanup. Defaults to 24.",
        )
    infer.add_argument(
            "--max_workers",
            type=int,
            default=None,
            help="Maximum TRIDENT CPU workers; 0 keeps work in the main process.",
        )
    infer.add_argument(
            "--batch_size",
            type=int,
            default=64,
            help=(
                "Shared segmentation/feature batch size. Defaults to 64; "
                "stage-specific options override it."
            ),
        )
    infer.add_argument(
            "--seg_batch_size",
            type=int,
            default=None,
            help="Tissue-segmenter batch size. Defaults to --batch_size.",
        )
    infer.add_argument(
            "--segmenter",
            dest="tissue_segmenter",
            default="hest",
            help=(
                "TRIDENT tissue-segmentation model name. Defaults to 'hest'. Any "
                "segmenter supported by the repository's TRIDENT factory may be used."
            ),
        )
    infer.add_argument(
            "--seg_conf_thresh",
            dest="hest_confidence_threshold",
            type=_probability,
            default=0.4,
            help=(
                "Tissue-segmentation confidence threshold for compatible segmenters. "
                "Defaults to the pipeline value 0.4; lower values retain more tissue."
            ),
        )
    infer.add_argument(
            "--remove_holes",
            action="store_true",
            help="Remove interior holes from retained tissue contours.",
        )
    infer.add_argument(
            "--remove_artifacts",
            action="store_true",
            help="Apply TRIDENT GrandQC artifact removal after tissue segmentation.",
        )
    infer.add_argument(
            "--remove_penmarks",
            action="store_true",
            help="Apply the less aggressive GrandQC pen-mark-only removal pass.",
        )
    infer.add_argument(
            "--min_tissue_proportion",
            type=_probability,
            default=0.0,
            help="Minimum retained-tissue fraction per 224x224 tile. Defaults to 0.",
        )
    infer.add_argument(
            "--dump_patches",
            action="store_true",
            help="Save ordinary retained 224x224 RGB patches for inspection.",
        )
    infer.add_argument(
            "--dump_patches_max",
            type=int,
            default=0,
            help="Maximum dumped patches per WSI; 0 means unlimited.",
        )
    infer.add_argument(
            "--dump_patches_format",
            choices=["png", "jpg"],
            default="png",
            help="Format for --dump_patches. Defaults to png.",
        )
    infer.add_argument(
            "--dump_patches_jpeg_quality",
            type=int,
            default=90,
            help="JPEG quality for dumped JPG patches. Defaults to 90.",
        )
    infer.add_argument(
            "--feat_batch_size",
            type=int,
            default=None,
            help=(
                "CONCH feature-extraction batch size. This uses the same argument "
                "name and fallback behavior as original TRIDENT; it defaults to "
                "--batch_size."
            ),
        )
    infer.set_defaults(function=command_infer)


def main(argv: list[str] | None = None) -> int:
    """Run the standalone WSI inference CLI.

    Args:
        argv: Optional argument sequence excluding the executable name.

    Returns:
        Process exit status.
    """
    return run_standalone_command(
        configure_parser, "python -m SegmentationModel.inference.infer", argv
    )


if __name__ == "__main__":
    raise SystemExit(main())
