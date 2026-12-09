#!/usr/bin/env python3
"""Render the static Grad-CAM picture shown on the Overview page.

It is the kind of figure a paper or slide would show: one image, one class, colours
only. The site uses it as the "before" that the interactive levels improve on.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
sys.path.insert(0, str(ROOT / "src"))

from PIL import Image

from surgclip_explorer.classifiers import ZeroShotCLIPAdapter
from surgclip_explorer.config import SURGICAL_CLASSES, load_config
from surgclip_explorer.preprocessing import create_model_view
from surgclip_explorer.samples import load_sample_set
from surgclip_explorer.visualization import overlay_heatmap

SAMPLE_ID, CLASS_NAME = "sample_05", "liver"


def main() -> None:
    config = load_config()
    sample = load_sample_set().by_id(SAMPLE_ID)
    if sample is None:
        raise SystemExit("Bundled samples are missing; run scripts/build_samples.py first.")
    adapter = ZeroShotCLIPAdapter(config.model_name, config.pretrained, config.device, config.model_cache_dir)
    image = Image.open(sample.image_path).convert("RGB")
    result = adapter.gradcam(image, SURGICAL_CLASSES.index(CLASS_NAME))
    overlay = overlay_heatmap(create_model_view(image), result.heatmap, 0.45).resize((448, 448), Image.Resampling.BICUBIC)
    output = ROOT / "assets" / "overview"
    output.mkdir(parents=True, exist_ok=True)
    overlay.save(output / "static_gradcam.jpg", quality=92)
    print(f"wrote {output / 'static_gradcam.jpg'} ({SAMPLE_ID}, {CLASS_NAME})")


if __name__ == "__main__":
    main()
