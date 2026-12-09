"""Read the real attention weights of CLIP RN50's final attention-pooling layer."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class AttentionPoolResult:
    weights: np.ndarray  # (grid, grid); share of pooling attention on each image cell
    mean_token_weight: float  # share that went to the image-average token
    num_heads: int
    token_shape: tuple[int, ...]  # (tokens, batch, channels) entering the attention layer
    reproduces_embedding: bool

    @property
    def uniform_weight(self) -> float:
        return 1.0 / (self.weights.size + 1)


def compute_attention_pool(*, model: Any, preprocess: Any, image: Any, device: torch.device) -> AttentionPoolResult:
    """Return how the attention pool distributes its weight over the 7x7 image cells.

    CLIP RN50 ends with one multi-head attention layer. Its query is the average of
    all spatial features; its keys are that average plus the 49 spatial features.
    The weights (averaged over heads) sum to 1 and do not depend on any text prompt.
    """
    visual = getattr(model, "visual", None)
    pool = getattr(visual, "attnpool", None)
    if pool is None:
        raise RuntimeError("The visual encoder has no attention pool (visual.attnpool missing).")
    captured: dict[str, torch.Tensor] = {}
    handle = pool.register_forward_hook(lambda _module, inputs, _output: captured.__setitem__("x", inputs[0]))
    try:
        with torch.no_grad():
            image_tensor = preprocess(image).unsqueeze(0).to(device)
            reference = model.encode_image(image_tensor)
    finally:
        handle.remove()
    if "x" not in captured or captured["x"].ndim != 4:
        raise RuntimeError("The attention pool input could not be captured.")
    features = captured["x"]
    grid_h, grid_w = features.shape[2], features.shape[3]
    with torch.no_grad():
        tokens = features.reshape(features.shape[0], features.shape[1], grid_h * grid_w).permute(2, 0, 1)
        tokens = torch.cat([tokens.mean(dim=0, keepdim=True), tokens], dim=0)
        tokens = tokens + pool.positional_embedding[:, None, :].to(tokens.dtype)
        pooled, weights = F.multi_head_attention_forward(
            query=tokens[:1],
            key=tokens,
            value=tokens,
            embed_dim_to_check=tokens.shape[-1],
            num_heads=pool.num_heads,
            q_proj_weight=pool.q_proj.weight,
            k_proj_weight=pool.k_proj.weight,
            v_proj_weight=pool.v_proj.weight,
            in_proj_weight=None,
            in_proj_bias=torch.cat([pool.q_proj.bias, pool.k_proj.bias, pool.v_proj.bias]),
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=0.0,
            out_proj_weight=pool.c_proj.weight,
            out_proj_bias=pool.c_proj.bias,
            use_separate_proj_weight=True,
            training=False,
            need_weights=True,
            average_attn_weights=True,
        )
    flat = weights[0, 0].detach().float().cpu().numpy()
    return AttentionPoolResult(
        weights=flat[1:].reshape(grid_h, grid_w).astype(np.float32),
        mean_token_weight=float(flat[0]),
        num_heads=int(pool.num_heads),
        token_shape=tuple(tokens.shape),
        reproduces_embedding=bool(torch.allclose(pooled[0], reference, atol=1e-4)),
    )
