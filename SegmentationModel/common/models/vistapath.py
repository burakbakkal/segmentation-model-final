"""VISTA-Path fine-segmentation backend for selective WSI inference."""

from __future__ import annotations

from pathlib import Path
import importlib.util
import sys
from types import SimpleNamespace
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn


VISTAPATH_MODEL_IMAGE_SIZE = 512
VISTAPATH_SOURCE_CROP_SIZE_20X = 1024
VISTAPATH_BOUNDING_BOX_SIZE_20X = 224
VISTAPATH_FINE_OUTPUT_SIZE_20X = 224
VISTAPATH_PAPER_CHECKPOINT_SIZE_BYTES = 670_498_094
VISTAPATH_PAPER_PROBABILITY_THRESHOLD = 0.3


def vistapath_otsu_thresholds(probabilities: np.ndarray) -> np.ndarray:
    """Mirror current official box-inference Otsu on full source-size maps."""
    from skimage.filters import threshold_otsu

    thresholds = []
    for probability in np.asarray(probabilities, dtype=np.float32):
        try:
            threshold = float(threshold_otsu(probability))
        except ValueError:
            threshold = 0.5
        thresholds.append(threshold)
    return np.asarray(thresholds, dtype=np.float32)


def resize_vistapath_probability_maps(
    probabilities: np.ndarray,
    output_size: tuple[int, int],
) -> np.ndarray:
    """Resize NumPy probability maps with VISTA-Path's OpenCV operation.

    ``output_size`` follows the image convention ``(width, height)``. OpenCV
    is imported lazily so coarse-only inference does not require it.
    """
    probabilities = np.asarray(probabilities, dtype=np.float32)
    if probabilities.ndim != 3 or probabilities.shape[0] == 0:
        raise ValueError("VISTA-Path probabilities must have shape [K, H, W]")
    width, height = map(int, output_size)
    if width <= 0 or height <= 0:
        raise ValueError("VISTA-Path probability output size must be positive")
    import cv2

    return np.stack(
        [
            cv2.resize(
                probability_map,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            for probability_map in probabilities
        ],
        axis=0,
    ).astype(np.float32, copy=False)


def merge_vistapath_probability_maps(
    probabilities: np.ndarray,
    candidate_class_indices: np.ndarray,
    probability_threshold: float | None = None,
    background_value: int = -1,
    fill_empty_with_highest_probability: bool = False,
    fill_empty_with_largest_predicted_area: bool = False,
    adaptive_thresholds: np.ndarray | None = None,
) -> np.ndarray:
    """Threshold per class and merge largest-first, smaller masks last.

    Current official box inference applies Otsu separately to every class,
    records foreground areas, sorts largest-first, and overwrites masks in that
    order so smaller masks win intersections. An explicit fixed threshold can
    replace adaptive Otsu; ``None`` selects the official adaptive behavior.
    Precomputed ``adaptive_thresholds`` preserve full-context thresholds when
    restoring a cropped probability map at another output magnification.

    Python's stable sorting preserves candidate order for equal-area masks;
    consequently, the later equal-area candidate wins an overlap. Optional
    empty-pixel policies can use either the per-pixel probability argmax or the
    class whose thresholded mask has the largest area; largest-area ties use
    the first candidate in input order.
    """
    probabilities = np.asarray(probabilities, dtype=np.float32)
    candidate_class_indices = np.asarray(candidate_class_indices)
    if probabilities.ndim != 3:
        raise ValueError("Candidate probabilities must have shape [K, H, W]")
    if candidate_class_indices.ndim != 1:
        raise ValueError("Candidate class indices must be one-dimensional")
    if probabilities.shape[0] != candidate_class_indices.size:
        raise ValueError("Candidate probabilities and class indices are not aligned")
    if probabilities.shape[0] == 0:
        raise ValueError("At least one VISTA-Path candidate class is required")
    if probability_threshold is not None and not 0 <= probability_threshold <= 1:
        raise ValueError("VISTA-Path probability threshold must be in [0, 1]")
    if (
        fill_empty_with_highest_probability
        and fill_empty_with_largest_predicted_area
    ):
        raise ValueError(
            "Empty VISTA-Path pixels cannot use both per-pixel highest "
            "probability and largest predicted area"
        )

    merged_mask = np.full(
        probabilities.shape[1:],
        int(background_value),
        dtype=np.int16,
    )
    covered = np.zeros(probabilities.shape[1:], dtype=bool)
    mask_components: list[tuple[int, np.ndarray, int]] = []

    if adaptive_thresholds is not None:
        thresholds = np.asarray(adaptive_thresholds, dtype=np.float32)
        if thresholds.shape != (len(candidate_class_indices),):
            raise ValueError("Adaptive thresholds must align with candidate classes")
    elif probability_threshold is None:
        thresholds = vistapath_otsu_thresholds(probabilities)
    else:
        thresholds = np.full(len(candidate_class_indices), float(probability_threshold))

    # This mirrors current official per-class thresholding and area overwrite.
    for class_index, probability_map, threshold in zip(
        candidate_class_indices.tolist(), probabilities, thresholds
    ):
        binary_mask = (probability_map >= threshold).astype(np.uint8)
        area = int(binary_mask.sum())
        mask_components.append((int(class_index), binary_mask, area))

    mask_components.sort(key=lambda component: -component[2])
    for class_index, binary_mask, _ in mask_components:
        foreground = binary_mask == 1
        merged_mask[foreground] = class_index
        covered |= foreground

    if fill_empty_with_highest_probability:
        empty = ~covered
        if np.any(empty):
            winners = np.argmax(probabilities[:, empty], axis=0)
            merged_mask[empty] = candidate_class_indices[winners]
    elif fill_empty_with_largest_predicted_area:
        empty = ~covered
        if np.any(empty):
            # ``max`` returns the first component for an exact area tie, giving
            # deterministic candidate-input-order tie-breaking.
            largest_area_class = max(
                mask_components,
                key=lambda component: component[2],
            )[0]
            merged_mask[empty] = int(largest_area_class)

    return merged_mask


class VistaPathFineSegmenter(nn.Module):
    """Run current official Swin/Mask2Former VISTA-Path crop/class pairs."""

    def __init__(
        self,
        model: nn.Module,
        text_processor,
        image_processor,
        image_size: int = VISTAPATH_MODEL_IMAGE_SIZE,
        bounding_box_size: int = VISTAPATH_BOUNDING_BOX_SIZE_20X,
    ):
        super().__init__()
        self.model = model
        self.text_processor = text_processor
        self.image_processor = image_processor
        self.image_size = int(image_size)
        self.bounding_box_size = int(bounding_box_size)
        self._text_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self.official_equivalent = False

    @classmethod
    def from_checkpoint(
        cls,
        repository: str | Path,
        checkpoint: str | Path,
        device: str | torch.device,
    ) -> "VistaPathFineSegmenter":
        """Use the current repository's unchanged load_model and processors.

        Its generic top-level ``models`` imports are temporarily namespaced so
        loading VISTA-Path cannot replace another project's model package.
        """
        repository = Path(repository).expanduser().resolve()
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not (repository / "inference_utils.py").is_file():
            raise FileNotFoundError(f"Current VISTA-PATH source not found: {repository}")
        if not checkpoint.is_file():
            raise FileNotFoundError(f"VISTA-Path checkpoint not found: {checkpoint}")
        if checkpoint.stat().st_size < 1024:
            raise RuntimeError(f"VISTA-Path checkpoint is a pointer or incomplete: {checkpoint}")
        package_name = "_hybrid_vistapath_current_models"
        spec = importlib.util.spec_from_file_location(
            package_name, repository / "models/__init__.py",
            submodule_search_locations=[str(repository / "models")],
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules[package_name] = package
        spec.loader.exec_module(package)
        backbones_spec = importlib.util.spec_from_file_location(
            package_name + ".backbones", repository / "models/backbones.py"
        )
        backbones = importlib.util.module_from_spec(backbones_spec)
        sys.modules[backbones_spec.name] = backbones
        backbones_spec.loader.exec_module(backbones)
        aliases = {"models": package, "models.backbones": backbones}
        previous = {name: sys.modules.get(name) for name in aliases}
        try:
            sys.modules.update(aliases)
            helper_spec = importlib.util.spec_from_file_location(
                "_hybrid_vistapath_current_helpers", repository / "inference_utils.py"
            )
            helpers = importlib.util.module_from_spec(helper_spec)
            helper_spec.loader.exec_module(helpers)
        finally:
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        args = SimpleNamespace(checkpoint_file=str(checkpoint), num_queries=20,
                               m2f_image_size=512, tune_mode="freeze", d_model=512,
                               nhead=8, num_layers=4, bbx_random=0)
        official_model = helpers.load_model(args, torch.device(device))
        from transformers import AutoImageProcessor, CLIPProcessor

        text_processor = CLIPProcessor.from_pretrained(helpers.BASE_MODEL_NAME)
        image_processor = AutoImageProcessor.from_pretrained(
            helpers.MASK2FORMER_NAME, do_resize=False, do_reduce_labels=False,
            ignore_index=255,
        )
        model = cls(official_model, text_processor, image_processor, image_size=512)
        model = model.to(torch.device(device)).eval()
        model.checkpoint_path = str(checkpoint)
        model.backend_name = "vistapath_current_swin_mask2former"
        return model

    @classmethod
    def from_paper_checkpoint(
        cls,
        repository: str | Path,
        checkpoint: str | Path,
        device: str | torch.device,
    ) -> "VistaPathFineSegmenter":
        """Load the official paper-era PLIP architecture and matching checkpoint."""
        repository = Path(repository).expanduser().resolve()
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not (repository / "models" / "backbones.py").is_file() or not (
            repository / "segment_anything"
        ).is_dir():
            raise FileNotFoundError(
                "The paper-era VISTA-Path source was not found at "
                f"{repository}. Pin the repository to official commit cc423fa."
            )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"VISTA-Path checkpoint was not found: {checkpoint}")
        if checkpoint.stat().st_size < 1024 and checkpoint.read_bytes().startswith(
            b"version https://git-lfs.github.com/spec/v1"
        ):
            raise RuntimeError(
                f"VISTA-Path checkpoint is only a Git LFS pointer: {checkpoint}. "
                "Run 'git lfs pull' at official commit cc423fa or download that "
                "commit's GitHub media object before inference."
            )
        if checkpoint.stat().st_size != VISTAPATH_PAPER_CHECKPOINT_SIZE_BYTES:
            raise RuntimeError(
                "VISTA-Path checkpoint does not match the PDF architecture: "
                f"expected {VISTAPATH_PAPER_CHECKPOINT_SIZE_BYTES} bytes but found "
                f"{checkpoint.stat().st_size}. Download the checkpoint from official "
                "commit cc423fa; the newer Swin/Mask2Former checkpoint is incompatible."
            )
        repository_text = str(repository)
        # VISTA-Path uses top-level imports such as ``models.backbones``.
        # Place its repository first even when it was already present later in
        # sys.path, avoiding an unrelated top-level ``models`` package.
        if repository_text in sys.path:
            sys.path.remove(repository_text)
        sys.path.insert(0, repository_text)
        from models.backbones import CustomSegmentationModel  # type: ignore
        from transformers import CLIPProcessor

        image_size = 224
        base_model_name = "vinid/plip"
        official_core = CustomSegmentationModel(
            base_model_name,
            d_model=512,
            nhead=8,
            num_layers=4,
            bbx_random=1,
        )

        # The released state dictionary was saved from the paper repository's
        # trivial ``SegWrapper``, whose sole submodule is named ``model``.
        # Recreate that exact key namespace while calling the official core.
        class PaperCheckpointWrapper(nn.Module):
            def __init__(self, model: nn.Module):
                super().__init__()
                self.model = model

            def forward(
                self,
                pixel_values,
                input_ids,
                attention_mask,
                labels=None,
                box=None,
            ):
                logits, _ = self.model(
                    pixel_values,
                    input_ids,
                    attention_mask,
                    box,
                )
                return {"logits": logits, "loss": None}

        official_model = PaperCheckpointWrapper(official_core)
        state_dict = torch.load(
            checkpoint,
            map_location=torch.device(device),
            weights_only=True,
        )
        official_model.load_state_dict(state_dict, strict=True)
        processor = CLIPProcessor.from_pretrained(base_model_name)
        model = cls(
            official_model,
            processor,
            processor,
            image_size=image_size,
            bounding_box_size=320,
        ).to(torch.device(device)).eval()
        model.checkpoint_path = str(checkpoint)
        return model

    def train(self, mode: bool = True):
        """VISTA-Path is inference-only inside the assembled WSI pipeline."""
        super().train(False)
        return self

    def _tokenize_text(
        self, names: Sequence[str], device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        missing = list(dict.fromkeys(name for name in names if name not in self._text_cache))
        if missing:
            inputs = self.text_processor(
                text=[f"an image of {name}" for name in missing],
                return_tensors="pt",
                padding="max_length",
                truncation=True,
                max_length=77,
            )
            for index, name in enumerate(missing):
                self._text_cache[name] = (
                    inputs["input_ids"][index].detach().cpu(),
                    inputs["attention_mask"][index].detach().cpu(),
                )
        return (
            torch.stack([self._text_cache[name][0] for name in names]).to(device),
            torch.stack([self._text_cache[name][1] for name in names]).to(device),
        )

    @torch.inference_mode()
    def predict_candidates(
        self,
        images: Sequence[Image.Image],
        candidate_names: Sequence[Sequence[str]],
        *,
        batch_size: int,
        use_bounding_box: bool = True,
    ) -> list[torch.Tensor]:
        """Return one ordered ``[K,H,W]`` foreground tensor per image.

        ``batch_size`` counts source crops. Every class prompt for those crops
        is expanded into an image-prompt pair in the same GPU forward pass;
        prompts belonging to one crop are never split across batches.
        """
        if len(images) != len(candidate_names):
            raise ValueError("Images and candidate-name groups are not aligned")
        if not images:
            return []
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("VISTA-Path batch_size must be an integer")
        if batch_size <= 0:
            raise ValueError("VISTA-Path batch_size must be positive")

        # The released core uses ``bbx_random`` as the probability of
        # discarding a supplied box. No-box inference also passes box=None,
        # selecting the model's learned no-box embedding directly.
        core_model = getattr(self.model, "model", None)
        if core_model is not None and hasattr(core_model, "bbx_random"):
            core_model.bbx_random = 0 if use_bounding_box else 1
        counts = [len(names) for names in candidate_names]
        if any(count < 1 for count in counts):
            raise ValueError(
                "Every VISTA-Path image requires at least one candidate"
            )
        device = next(self.parameters()).device
        pair_image_indices = [
            image_index
            for image_index, names in enumerate(candidate_names)
            for _ in names
        ]
        flat_names = [name for names in candidate_names for name in names]
        import cv2

        flattened_probabilities: torch.Tensor | None = None
        pair_start = 0
        for crop_start in range(0, len(images), batch_size):
            crop_stop = min(crop_start + batch_size, len(images))
            pair_stop = pair_start + sum(counts[crop_start:crop_stop])
            names = flat_names[pair_start:pair_stop]
            resized_images = [
                cv2.resize(
                    np.asarray(images[image_index].convert("RGB")),
                    (self.image_size, self.image_size),
                    interpolation=cv2.INTER_LINEAR,
                )
                for image_index in pair_image_indices[pair_start:pair_stop]
            ]
            pixels = self.image_processor(
                images=resized_images,
                return_tensors="pt",
            )["pixel_values"].to(device)
            input_ids, attention_mask = self._tokenize_text(names, device)

            boxes = None
            if use_bounding_box:
                box_rows = []
                for image_index in pair_image_indices[pair_start:pair_stop]:
                    width, height = images[image_index].size
                    box_width = min(self.bounding_box_size, width)
                    box_height = min(self.bounding_box_size, height)
                    left = (width - box_width) // 2
                    top = (height - box_height) // 2
                    right = left + box_width
                    bottom = top + box_height
                    box_rows.append(
                        [
                            left * self.image_size / width,
                            top * self.image_size / height,
                            right * self.image_size / width,
                            bottom * self.image_size / height,
                        ]
                    )
                boxes = torch.as_tensor(
                    box_rows,
                    dtype=torch.float32,
                    device=device,
                )
            outputs = self.model(
                pixels,
                input_ids,
                attention_mask,
                labels=None,
                box=boxes,
            )
            probabilities = torch.softmax(outputs["logits"].float(), dim=1)[:, 1]
            if not torch.isfinite(probabilities).all():
                raise FloatingPointError(
                    "VISTA-Path produced non-finite probabilities"
                )
            # Match the official script's bounded GPU lifetime: transfer each
            # result batch to CPU before starting the next forward pass. A
            # single preallocated CPU tensor avoids retaining a list of chunks
            # and then duplicating all probability maps during ``torch.cat``.
            probabilities_cpu = probabilities.detach().cpu()
            if flattened_probabilities is None:
                flattened_probabilities = torch.empty(
                    (len(flat_names), *probabilities_cpu.shape[1:]),
                    dtype=probabilities_cpu.dtype,
                    device="cpu",
                )
            flattened_probabilities[pair_start:pair_stop].copy_(probabilities_cpu)
            del pixels, input_ids, attention_mask, boxes, outputs, probabilities
            del probabilities_cpu
            pair_start = pair_stop

        assert flattened_probabilities is not None
        return list(torch.split(flattened_probabilities, counts, dim=0))

    def predict_batched_official_masks(
        self,
        images: Sequence[Image.Image],
        candidate_names: Sequence[Sequence[str]],
        *,
        batch_size: int,
    ):
        """Batch complete crops while reproducing ``inference.py`` per-crop masks.

        Every input is one official sliding window. The script's Otsu tissue
        gate and foreground-probability suppression remain per image; only the
        model forward passes are batched across independent routed crops.
        """
        from skimage.filters import threshold_otsu
        import cv2

        from .vistapath_official_script import OfficialPatchPrediction

        if len(images) != len(candidate_names):
            raise ValueError("Images and candidate-name groups are not aligned")
        if not images:
            return []
        tissue_masks: list[np.ndarray | None] = []
        active_indices: list[int] = []
        for index, (image, names) in enumerate(zip(images, candidate_names)):
            if not names or len(set(names)) != len(names):
                raise ValueError("Each crop needs unique, nonempty class names")
            width, height = image.size
            if width != height or width not in {224, 512, 1024}:
                raise ValueError("Official-equivalent crops must be square 224, 512, or 1024 pixels")
            rgb = np.asarray(image.convert("RGB"))
            saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
            saturation = cv2.GaussianBlur(saturation, (7, 7), 0)
            try:
                cutoff = threshold_otsu(saturation)
            except ValueError:
                cutoff = 0
            tissue = (saturation > cutoff).astype(np.uint8)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            tissue = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, kernel)
            tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, kernel)
            # inference.py gates the one-window task at fg_thresh=0.05.
            tissue_at_model_size = cv2.resize(
                tissue, (self.image_size, self.image_size),
                interpolation=cv2.INTER_NEAREST,
            )
            if float(tissue.mean()) < 0.05 or not np.any(tissue_at_model_size):
                tissue_masks.append(None)
            else:
                tissue_masks.append(tissue)
                active_indices.append(index)

        active_probabilities = self.predict_candidates(
            [images[index] for index in active_indices],
            [candidate_names[index] for index in active_indices],
            batch_size=batch_size,
            use_bounding_box=False,
        ) if active_indices else []
        probabilities_by_index = dict(zip(active_indices, active_probabilities))
        predictions: list[OfficialPatchPrediction] = []
        for index, (image, names) in enumerate(zip(images, candidate_names)):
            width, height = image.size
            tissue = tissue_masks[index]
            if tissue is None:
                predictions.append(OfficialPatchPrediction(
                    mask=np.zeros((height, width), dtype=np.uint8),
                    probabilities=np.zeros((len(names), height, width), dtype=np.float32),
                    thresholds=np.full(len(names), np.nan, dtype=np.float32),
                    tissue_skipped=True,
                ))
                continue
            model_maps = probabilities_by_index[index].numpy()
            full_maps = resize_vistapath_probability_maps(model_maps, image.size)
            full_maps[:, tissue == 0] = 0
            thresholds = []
            for probability in full_maps:
                try:
                    thresholds.append(float(threshold_otsu(probability[::2, ::2])))
                except ValueError:
                    thresholds.append(0.5)
            thresholds_array = np.asarray(thresholds, dtype=np.float32)
            mask = merge_vistapath_probability_maps(
                full_maps,
                np.arange(1, len(names) + 1, dtype=np.int16),
                background_value=0,
                adaptive_thresholds=thresholds_array,
            )
            predictions.append(OfficialPatchPrediction(
                mask=mask.astype(np.uint8),
                probabilities=full_maps,
                thresholds=thresholds_array,
                tissue_skipped=False,
            ))
        return predictions
