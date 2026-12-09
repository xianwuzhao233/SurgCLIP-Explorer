import numpy as np
import torch
from open_clip.modified_resnet import AttentionPool2d
from PIL import Image
from torch import nn

from surgclip_explorer.attention import compute_attention_pool
import pytest

from surgclip_explorer.gradcam import DegenerateCAMError, compute_gradcam_multi, relative_heat


class TinyVisual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer4 = nn.Sequential(nn.Conv2d(3, 8, 3, stride=8, padding=1), nn.ReLU())
        self.attnpool = AttentionPool2d(spacial_dim=2, embed_dim=8, num_heads=2, output_dim=4)

    def forward(self, x):
        return self.attnpool(self.layer4(x))


class TinyCLIP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.visual = TinyVisual()

    def encode_image(self, x):
        return self.visual(x)


def preprocess(_image):
    return torch.linspace(-1.0, 1.0, 3 * 16 * 16).reshape(3, 16, 16)


def test_attention_weights_form_a_budget_and_reproduce_the_embedding() -> None:
    torch.manual_seed(0)
    model = TinyCLIP().eval()
    result = compute_attention_pool(model=model, preprocess=preprocess, image=Image.new("RGB", (16, 16)),
                                    device=torch.device("cpu"))
    assert result.weights.shape == (2, 2)
    assert abs(float(result.weights.sum()) + result.mean_token_weight - 1.0) < 1e-5
    assert result.reproduces_embedding
    assert result.num_heads == 2 and result.uniform_weight == 1 / 5
    assert len(model.visual.attnpool._forward_hooks) == 0


def test_multi_target_gradcam_matches_single_target() -> None:
    torch.manual_seed(1)
    model = TinyCLIP().eval()
    image = Image.new("RGB", (16, 16))
    targets = torch.eye(4)[:3]
    multi = compute_gradcam_multi(model=model, preprocess=preprocess, image=image, text_embeddings=targets,
                                  device=torch.device("cpu"))
    assert multi.raw_cams.shape == (3, 2, 2)
    for index in range(3):
        single = compute_gradcam_multi(model=model, preprocess=preprocess, image=image,
                                       text_embeddings=targets[index : index + 1], device=torch.device("cpu"))
        assert np.allclose(single.raw_cams[0], multi.raw_cams[index], atol=1e-6)
        assert np.isclose(single.scores[0], multi.scores[index], atol=1e-6)


def test_relative_heat_scales_and_rejects_empty_maps() -> None:
    raw = np.array([[0.2, -0.1], [0.4, 0.0]], dtype=np.float32)
    assert np.allclose(relative_heat(raw), [[0.5, 0.0], [1.0, 0.0]])
    assert np.allclose(relative_heat(raw, scale=0.8), [[0.25, 0.0], [0.5, 0.0]])
    with pytest.raises(DegenerateCAMError):
        relative_heat(-np.ones((2, 2), dtype=np.float32))
