"""Frozen CONCH prompt ensembling and cosine utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from torch import nn
import torch.nn.functional as F

from ..config import CONCH_INPUT_SIZE, CONCH_MODEL_CONFIG
from .attention import ATTENTION_CELLS, ATTENTION_SIDE


# CHANGE for SEG Pipeline: read a direct CONCH prompt set without a required "0" key.
def _load_conch_prompt_set(prompt_path: str | Path) -> dict:
    """Load direct classnames/templates, accepting any single legacy wrapper."""
    path = Path(prompt_path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Prompt configuration {path} must contain a JSON object")
    if "classnames" in payload and "templates" in payload:
        prompt_set = payload
    elif len(payload) == 1:
        wrapper_name, wrapped = next(iter(payload.items()))
        if not isinstance(wrapped, dict) or not {
            "classnames",
            "templates",
        }.issubset(wrapped):
            raise ValueError(
                f"Prompt configuration {path} has invalid prompt set {wrapper_name!r}; "
                "expected classnames and templates"
            )
        prompt_set = wrapped
    else:
        raise ValueError(
            f"Prompt configuration {path} must directly contain classnames and templates"
        )
    classnames = prompt_set["classnames"]
    if not isinstance(classnames, dict) or not classnames:
        raise ValueError(f"Prompt configuration {path} has no classnames")
    if not isinstance(prompt_set["templates"], list) or not prompt_set["templates"]:
        raise ValueError(f"Prompt configuration {path} has no templates")

    # Current project prompt files use the concise ``aliases`` field. Keep
    # accepting ``synonyms_and_alternative_names`` for external legacy prompt
    # files while normalizing either representation to CONCH's list form.
    normalized_classnames = {}
    for canonical_name, class_entry in classnames.items():
        if isinstance(class_entry, dict):
            if "aliases" in class_entry:
                aliases = class_entry["aliases"]
            elif "synonyms_and_alternative_names" in class_entry:
                aliases = class_entry["synonyms_and_alternative_names"]
            else:
                raise ValueError(
                    f"Prompt class {canonical_name!r} in {path} must contain "
                    "aliases or synonyms_and_alternative_names"
                )
        else:
            aliases = class_entry
        if not isinstance(aliases, list) or not aliases or not all(
            isinstance(alias, str) and alias.strip() for alias in aliases
        ):
            raise ValueError(
                f"Prompt class {canonical_name!r} in {path} must provide a non-empty "
                "list of aliases"
            )
        normalized_classnames[canonical_name] = [alias.strip() for alias in aliases]

    return {**prompt_set, "classnames": normalized_classnames}


def prompt_config_class_names(prompt_path: str | Path) -> tuple[str, ...]:
    """Return dataset-native prompt names in their declared JSON order."""
    return tuple(str(name) for name in _load_conch_prompt_set(prompt_path)["classnames"])


def _support_conch_legacy_tokenizer_api(tokenizer):
    """Expose the tokenizer method expected by CONCH on newer Transformers.

    CONCH's public ``tokenize`` helper calls ``batch_encode_plus``. Recent
    Transformers tokenizers removed that alias while retaining equivalent
    behavior through ``__call__``. This instance-local compatibility alias
    lets us call CONCH's unmodified ``zero_shot_classifier`` implementation.
    """
    try:
        tokenizer.batch_encode_plus
    except AttributeError:
        tokenizer.batch_encode_plus = tokenizer.__call__
    return tokenizer


def normalized_score_entropy(scores: torch.Tensor) -> torch.Tensor:
    """Normalized entropy of softmax-transformed cosine scores."""
    if scores.shape[-1] == 1:
        return torch.zeros(scores.shape[:-1], device=scores.device, dtype=scores.dtype)
    probabilities = scores.softmax(dim=-1)
    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    return entropy / torch.log(torch.tensor(scores.shape[-1], device=scores.device, dtype=scores.dtype))


def top1_margin(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return top-1 score, top-1 minus top-2 margin, and top-1 index."""
    if scores.shape[-1] == 0:
        raise ValueError("At least one class score is required")
    top1 = scores.max(dim=-1)
    if scores.shape[-1] == 1:
        return top1.values, torch.zeros_like(top1.values), top1.indices
    values = scores.topk(k=2, dim=-1).values
    return values[..., 0], values[..., 0] - values[..., 1], top1.indices


def thresholded_coarse_indices(
    target_cosines: torch.Tensor,
    target_min_cosine: float = 0.20,
    other_index: int = -1,
) -> torch.Tensor:
    """Assign target argmax, or ``other_index`` when every score is too low.

    A real target must have cosine greater than or equal to
    ``target_min_cosine``. The fallback is deliberately not represented by a
    text embedding because ``other`` has no single visual meaning.
    """
    if target_cosines.ndim < 1 or target_cosines.shape[-1] < 1:
        raise ValueError("At least one target cosine is required")
    maximum, indices = target_cosines.max(dim=-1)
    return torch.where(
        maximum >= target_min_cosine,
        indices,
        torch.full_like(indices, other_index),
    )


def target_probabilities_from_cosines(
    target_cosines: torch.Tensor,
    logit_scale: torch.Tensor | float,
    single_target_center: float = 0.20,
) -> torch.Tensor:
    """Convert target-only cosine similarities to CONCH-scaled probabilities.

    With two or more target classes, this is the standard CONCH zero-shot
    softmax: ``softmax(logit_scale * cosine)``. A one-class softmax would
    always equal one, so the binary case instead compares that target against
    an implicit ``other`` boundary using a sigmoid centered at
    ``single_target_center``. The final tensor dimension must contain only
    configured target classes and no unrelated auxiliary ontology.
    """
    if target_cosines.ndim < 1 or target_cosines.shape[-1] < 1:
        raise ValueError("At least one target cosine is required")
    scale = torch.as_tensor(
        logit_scale, device=target_cosines.device, dtype=target_cosines.dtype
    )
    if target_cosines.shape[-1] == 1:
        return torch.sigmoid(
            scale * (target_cosines - float(single_target_center))
        )
    return torch.softmax(scale * target_cosines, dim=-1)



class FrozenConchService(nn.Module):
    """Own frozen CONCH weights and expose the exact agreed operations."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        preprocess=None,
    ):
        """Freeze CONCH and retain its image preprocessing transform."""
        super().__init__()
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.preprocess = preprocess
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        device: str | torch.device = "cuda",
    ) -> "FrozenConchService":
        """Build frozen CONCH from a local checkpoint using its official loader."""
        from conch.open_clip_custom import create_model_from_pretrained, get_tokenizer

        model, preprocess = create_model_from_pretrained(
            CONCH_MODEL_CONFIG,
            str(checkpoint),
            device=device,
            force_image_size=CONCH_INPUT_SIZE,
        )
        return cls(
            model=model,
            tokenizer=_support_conch_legacy_tokenizer_api(get_tokenizer()),
            preprocess=preprocess,
        ).to(device)

    @torch.inference_mode()
    def encode_images(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode preprocessed images once and return normal/projected features."""
        normal = self.model.encode_image(
            images,
            proj_contrast=False,
            normalize=False,
        )
        return normal, self.project_visual(normal)

    @torch.inference_mode()
    def encode_images_with_attention(
        self, images: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode images once and expose CONCH's spatial and CLS attention.

        The normal and projected embeddings are produced from the same frozen
        trunk tokens used by the official ``encode_image`` path.  The returned
        attention is the single contrastive query's attention over spatial
        ViT tokens, averaged across heads and normalized to unit mass.  The
        separate CLS weight retains the original attention mass assigned to
        CONCH's non-spatial class token before spatial renormalization.
        """
        visual = self.model.visual
        if not getattr(visual, "use_attentional_pool_contrast", False):
            raise RuntimeError("CONCH contrastive attentional pooling is required")

        tokens = visual.trunk(images, **visual.trunk_kwargs)
        pooler = visual.attn_pool_contrast
        key_value = pooler.ln_k(tokens).permute(1, 0, 2)
        query = pooler._repeat(pooler.ln_q(pooler.query), key_value.shape[1])
        pooled, weights = pooler.attn(
            query,
            key_value,
            key_value,
            need_weights=True,
        )
        normal = visual.ln_contrast(pooled.permute(1, 0, 2)[:, 0])
        projected = self.project_visual(normal)
        # PyTorch averages attention weights across heads by default.  CONCH
        # does not override that default, so request the weights and retain the
        # resulting single map for its contrastive pooling query.
        attention = weights[:, 0, :]
        if attention.shape[1] == ATTENTION_CELLS + 1:
            cls_attention_weight = attention[:, 0].clone()
            attention = attention[:, 1:]
        elif attention.shape[1] == ATTENTION_CELLS:
            cls_attention_weight = torch.zeros(
                attention.shape[0],
                dtype=attention.dtype,
                device=attention.device,
            )
        else:
            raise RuntimeError(
                f"Expected {ATTENTION_CELLS} CONCH spatial attention values, "
                f"got {attention.shape[1]}"
            )
        attention = attention.clamp_min(0)
        mass = attention.sum(dim=1, keepdim=True)
        valid = mass > 1e-12
        attention = torch.where(valid, attention / mass.clamp_min(1e-12), attention)
        return (
            normal,
            projected,
            attention.reshape(-1, ATTENTION_SIDE, ATTENTION_SIDE),
            cls_attention_weight,
        )

    @torch.inference_mode()
    def _encode_prompt_set(
        self,
        classnames: Sequence[Sequence[str]],
        templates: Sequence[str],
    ) -> torch.Tensor:
        """Use CONCH's official prompt ensemble and return ``[classes, 512]``."""
        from conch.downstream.zeroshot_path import zero_shot_classifier

        device = next(self.model.parameters()).device
        # CONCH returns [embedding_dimension, class_count]; the rest of this
        # project represents one class per row.
        return zero_shot_classifier(
            self.model,
            [list(names) for names in classnames],
            list(templates),
            tokenizer=self.tokenizer,
            device=device,
        ).T.contiguous()

    @torch.inference_mode()
    def encode_prompt_config(
        self, prompt_config: str | Path
    ) -> tuple[tuple[str, ...], torch.Tensor]:
        """Encode one independent dataset prompt JSON with frozen CONCH."""
        prompt_set = _load_conch_prompt_set(prompt_config)
        class_names = tuple(str(name) for name in prompt_set["classnames"])
        embeddings = self._encode_prompt_set(
            [list(prompt_set["classnames"][name]) for name in class_names],
            prompt_set["templates"],
        )
        return class_names, embeddings

    def project_visual(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Apply CONCH's frozen contrastive projection and normalization."""
        projection = self.model.visual.proj_contrast
        return F.normalize(embeddings @ projection, dim=-1)

    def logit_scale(self) -> torch.Tensor:
        """Return frozen CONCH's positive zero-shot logit multiplier."""
        value = getattr(self.model, "logit_scale", None)
        if value is None:
            return torch.tensor(1.0, device=next(self.model.parameters()).device)
        return value.detach().exp()

    @staticmethod
    def cosine(projected_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        """Compute pairwise cosine similarities between patch and class rows."""
        return F.normalize(projected_embeddings, dim=-1) @ F.normalize(text_embeddings, dim=-1).T
