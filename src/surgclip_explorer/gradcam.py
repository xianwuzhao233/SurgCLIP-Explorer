from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


class DegenerateCAMError(RuntimeError):
    pass


@dataclass(frozen=True)
class GradCAMResult:
    heatmap: np.ndarray
    target_score: float
    activation_shape: tuple[int, ...]
    gradient_shape: tuple[int, ...]
    raw_cam: np.ndarray | None = None


@dataclass(frozen=True)
class MultiCAMResult:
    """Signed, un-normalised Grad-CAM grids for several text targets on one image."""

    raw_cams: np.ndarray  # (targets, grid, grid); negative cells lower the target score
    scores: np.ndarray  # (targets,) cosine similarity of each target
    activation_shape: tuple[int, ...]
    gradient_shape: tuple[int, ...]


def resolve_rn50_target_layer(model: Any) -> torch.nn.Module:
    visual = getattr(model, "visual", None)
    layer4 = getattr(visual, "layer4", None)
    if layer4 is None:
        raise RuntimeError("The visual encoder is not a compatible CLIP RN50 (visual.layer4 missing).")
    if isinstance(layer4, torch.nn.Sequential) and len(layer4):
        return layer4[-1]
    return layer4


def relative_heat(raw_cam: np.ndarray, scale: float | None = None) -> np.ndarray:
    """Clip negative evidence to zero and express the rest as a fraction of a peak.

    ``scale=None`` uses this map's own peak, so 1.0 means "hottest cell of this map".
    Pass a shared peak (for example the largest peak across all classes of one image)
    to make several maps comparable. Raises when there is no positive evidence.
    """
    positive = np.clip(np.asarray(raw_cam, dtype=np.float32), 0.0, None)
    peak = float(positive.max()) if scale is None else float(scale)
    if not np.isfinite(peak) or peak <= 1e-8:
        raise DegenerateCAMError("The selected class produced a zero or degenerate Grad-CAM map.")
    result = np.clip(positive / peak, 0.0, 1.0)
    if not np.isfinite(result).all():
        raise DegenerateCAMError("The Grad-CAM map contains non-finite values.")
    return result


def upsample_grid(grid: np.ndarray, output_size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Bilinearly resize a coarse grid to image resolution (width, height)."""
    tensor = torch.from_numpy(np.asarray(grid, dtype=np.float32))[None, None]
    resized = F.interpolate(tensor, size=(output_size[1], output_size[0]), mode="bilinear", align_corners=False)
    return resized[0, 0].numpy().astype(np.float32)


def compute_gradcam_multi(
    *,
    model: Any,
    preprocess: Any,
    image: Any,
    text_embeddings: torch.Tensor,
    device: torch.device,
) -> MultiCAMResult:
    """One forward pass, then one backward pass per text target.

    For each target the scalar that is back-propagated is the cosine similarity
    between the image embedding and that target's text embedding. Grad-CAM is the
    channel-wise sum of the target layer's activations, each channel weighted by
    the spatial mean of its gradient.
    """
    if text_embeddings.ndim != 2 or text_embeddings.shape[0] == 0:
        raise ValueError("text_embeddings must have shape (targets, dim).")
    activation: torch.Tensor | None = None
    gradients: list[torch.Tensor] = []
    target_layer = resolve_rn50_target_layer(model)

    def capture_activation(_module, _inputs, output):
        nonlocal activation
        if not isinstance(output, torch.Tensor):
            raise RuntimeError("Grad-CAM target layer did not return a tensor.")
        activation = output
        if output.requires_grad:
            output.register_hook(lambda value: gradients.append(value.detach()))

    handle = target_layer.register_forward_hook(capture_activation)
    try:
        image_tensor = preprocess(image).unsqueeze(0).to(device)
        image_tensor.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        image_features = F.normalize(model.encode_image(image_tensor).float(), dim=-1)
        targets = F.normalize(text_embeddings.to(device=device, dtype=torch.float32), dim=-1)
        scores = (image_features * targets).sum(dim=-1)
        for index in range(targets.shape[0]):
            scores[index].backward(retain_graph=index < targets.shape[0] - 1)
    finally:
        handle.remove()

    if activation is None or len(gradients) != text_embeddings.shape[0]:
        raise RuntimeError("Grad-CAM hooks did not capture both activations and gradients.")
    if activation.ndim != 4 or any(gradient.shape != activation.shape for gradient in gradients):
        raise RuntimeError(
            f"Unexpected Grad-CAM tensors: activation={tuple(activation.shape)}, "
            f"gradient={tuple(gradients[0].shape)}"
        )
    detached = activation.detach().float()
    raw_cams = []
    for gradient in gradients:
        weights = gradient.float().mean(dim=(2, 3), keepdim=True)
        raw_cams.append((weights * detached).sum(dim=1)[0])
    raw = torch.stack(raw_cams).cpu().numpy().astype(np.float32)
    if not np.isfinite(raw).all():
        raise DegenerateCAMError("The Grad-CAM map contains non-finite values.")
    return MultiCAMResult(
        raw_cams=raw,
        scores=scores.detach().cpu().numpy().astype(np.float32),
        activation_shape=tuple(activation.shape),
        gradient_shape=tuple(gradients[0].shape),
    )


def compute_gradcam(
    *,
    model: Any,
    preprocess: Any,
    image: Any,
    text_embedding: torch.Tensor,
    device: torch.device,
    output_size: tuple[int, int] = (224, 224),
) -> GradCAMResult:
    """Class-specific Grad-CAM for a single text target, normalised to its own peak."""
    multi = compute_gradcam_multi(
        model=model,
        preprocess=preprocess,
        image=image,
        text_embeddings=text_embedding.unsqueeze(0),
        device=device,
    )
    raw = multi.raw_cams[0]
    heatmap = upsample_grid(relative_heat(raw), output_size)
    return GradCAMResult(
        heatmap=heatmap,
        target_score=float(multi.scores[0]),
        activation_shape=multi.activation_shape,
        gradient_shape=multi.gradient_shape,
        raw_cam=raw,
    )
