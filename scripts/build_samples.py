#!/usr/bin/env python3
"""Build the small bundled sample set used by the guided levels and the benchmark.

Reads an external CholecSeg8k copy (never writes into it) and writes, for a
deterministic selection of frames:

* ``assets/samples/<id>.jpg``          the full endoscopic frame (JPEG, quality 95)
* ``assets/samples/<id>_labels.png``   224x224 class-index map of CLIP's model view
* ``assets/samples/manifest.json``     source, ground-truth presence and area per class

Ground truth is computed on the centre-cropped 224x224 model view, because that
is the only part of the frame CLIP sees.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from PIL import Image

from surgclip_explorer.config import SURGICAL_CLASSES, load_config
from surgclip_explorer.data_loader import discover_frames
from surgclip_explorer.preprocessing import create_model_view
from surgclip_explorer.samples import IGNORE_LABEL, PRESENCE_THRESHOLD

# Grey values used by CholecSeg8k ``*_endo_watershed_mask.png`` files.
WATERSHED_VALUE_TO_CLASS = {
    11: "abdominal wall",
    21: "liver",
    13: "gastrointestinal tract",
    12: "fat",
    31: "grasper",
    23: "connective tissue",
    25: "cystic duct",
    32: "L-hook electrocautery",
    22: "gallbladder",
    33: "hepatic vein",
    5: "liver ligament",
}
# 50 = black background, 24 = blood, 255 = watershed boundary: all outside the 11-class ontology.


def label_map_for(mask_path: Path) -> np.ndarray:
    """Return the 224x224 class-index map of the model view (IGNORE_LABEL elsewhere)."""
    mask = Image.open(mask_path).convert("RGB")
    cropped = np.array(create_model_view(mask, resample=Image.Resampling.NEAREST))[..., 0]
    labels = np.full(cropped.shape, IGNORE_LABEL, dtype=np.uint8)
    for value, name in WATERSHED_VALUE_TO_CLASS.items():
        labels[cropped == value] = SURGICAL_CLASSES.index(name)
    return labels


def area_fractions(labels: np.ndarray) -> list[float]:
    return [float((labels == index).mean()) for index in range(len(SURGICAL_CLASSES))]


def select(candidates: list[tuple[Path, np.ndarray]], count: int, per_video: int) -> list[int]:
    """Greedy pick for a varied benchmark: one frame per clip, a cap per video, and a
    preference for frames where an under-represented class is present or an
    over-represented class is absent, so presence varies across the set."""
    chosen: list[int] = []
    present_count = np.zeros(len(SURGICAL_CLASSES))
    absent_count = np.zeros(len(SURGICAL_CLASSES))
    used_videos: dict[str, int] = {}
    used_clips: set[str] = set()
    presence = [np.array(area_fractions(labels)) >= PRESENCE_THRESHOLD for _, labels in candidates]
    while len(chosen) < count:
        best, best_gain = None, -1.0
        for index, (path, _labels) in enumerate(candidates):
            video, clip = path.parts[-3], path.parts[-2]
            if index in chosen or clip in used_clips or used_videos.get(video, 0) >= per_video:
                continue
            gain = float((presence[index] / (1.0 + present_count)).sum())
            gain += float((~presence[index] / (1.0 + absent_count)).sum())
            if gain > best_gain:
                best, best_gain = index, gain
        if best is None:
            break
        chosen.append(best)
        present_count += presence[best]
        absent_count += ~presence[best]
        path = candidates[best][0]
        used_clips.add(path.parts[-2])
        used_videos[path.parts[-3]] = used_videos.get(path.parts[-3], 0) + 1
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--stride", type=int, default=20, help="Consider every N-th dataset frame.")
    parser.add_argument("--per-video", type=int, default=2)
    parser.add_argument("--output", type=Path, default=ROOT / "assets" / "samples")
    args = parser.parse_args()

    config = load_config()
    frames = discover_frames(config.dataset_path)
    if not frames:
        raise SystemExit(f"No CholecSeg8k frames found under {config.dataset_path}")

    candidates: list[tuple[Path, np.ndarray]] = []
    for path in frames[:: args.stride]:
        mask_path = path.with_name(path.name.replace("_endo.png", "_endo_watershed_mask.png"))
        if mask_path.is_file():
            candidates.append((path, label_map_for(mask_path)))

    args.output.mkdir(parents=True, exist_ok=True)
    for stale in args.output.glob("sample_*"):
        stale.unlink()

    entries = []
    picked = sorted(select(candidates, args.count, args.per_video))
    for number, index in enumerate(picked, start=1):
        path, labels = candidates[index]
        sample_id = f"sample_{number:02d}"
        Image.open(path).convert("RGB").save(args.output / f"{sample_id}.jpg", quality=95)
        Image.fromarray(labels, mode="L").save(args.output / f"{sample_id}_labels.png", optimize=True)
        fractions = area_fractions(labels)
        entries.append(
            {
                "id": sample_id,
                "title": f"Sample {number:02d}",
                "image": f"{sample_id}.jpg",
                "labels": f"{sample_id}_labels.png",
                "source": path.relative_to(config.dataset_path).as_posix(),
                "area_fraction": {name: round(fractions[i], 4) for i, name in enumerate(SURGICAL_CLASSES)},
                "present": [name for i, name in enumerate(SURGICAL_CLASSES) if fractions[i] >= PRESENCE_THRESHOLD],
            }
        )

    manifest = {
        "dataset": "CholecSeg8k",
        "citation": "Hong et al., CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic "
        "Cholecystectomy Based on Cholec80, arXiv:2012.12453 (2020).",
        "license_note": "CholecSeg8k is distributed under CC BY-NC-SA 4.0. Verify the terms on the dataset "
        "page before redistributing these frames.",
        "ground_truth": "Class presence and label maps are computed on the 224x224 centre-cropped model view. "
        f"A class counts as present when it covers at least {PRESENCE_THRESHOLD:.1%} of that view.",
        "presence_threshold": PRESENCE_THRESHOLD,
        "classes": SURGICAL_CLASSES,
        "samples": entries,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    counts = {name: sum(name in entry["present"] for entry in entries) for name in SURGICAL_CLASSES}
    print(f"wrote {len(entries)} samples to {args.output}")
    for name, value in counts.items():
        print(f"  {name:24s} present in {value:2d}/{len(entries)}")


if __name__ == "__main__":
    main()
