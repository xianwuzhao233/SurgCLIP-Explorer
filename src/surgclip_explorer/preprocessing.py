from __future__ import annotations

from PIL import Image


def crop_box(width: int, height: int, image_size: int = 224) -> tuple[float, float, float, float]:
    """Return the centre-crop region in original-image pixels as (left, top, right, bottom)."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    side = float(min(width, height))
    left = (width - side) / 2.0
    top = (height - side) / 2.0
    return left, top, left + side, top + side


def create_model_view(
    image: Image.Image,
    image_size: int = 224,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Image.Image:
    """Reproduce CLIP's shortest-edge resize followed by a centered square crop.

    Pass ``resample=Image.Resampling.NEAREST`` to crop a label mask with the same geometry.
    """
    source = image.convert("RGB")
    width, height = source.size
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive.")
    scale = image_size / min(width, height)
    resized_size = (max(image_size, round(width * scale)), max(image_size, round(height * scale)))
    resized = source.resize(resized_size, resample)
    left = (resized.width - image_size) // 2
    top = (resized.height - image_size) // 2
    return resized.crop((left, top, left + image_size, top + image_size))
