"""Bundled sample frames with ground truth for the guided levels and the benchmark."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import SURGICAL_CLASSES

IGNORE_LABEL = 255
PRESENCE_THRESHOLD = 0.005
OTHER_LABEL_NAME = "background / not one of the 11 classes"


@dataclass(frozen=True)
class Sample:
    sample_id: str
    title: str
    image_path: Path
    labels_path: Path
    source: str
    present: tuple[str, ...]
    area_fraction: dict[str, float]

    def load_labels(self) -> np.ndarray:
        """224x224 uint8 map: index into SURGICAL_CLASSES, or IGNORE_LABEL."""
        return np.array(Image.open(self.labels_path).convert("L"))

    @property
    def present_mask(self) -> np.ndarray:
        return np.array([name in self.present for name in SURGICAL_CLASSES], dtype=bool)


@dataclass(frozen=True)
class SampleSet:
    samples: tuple[Sample, ...]
    citation: str
    license_note: str
    ground_truth_note: str

    def __len__(self) -> int:
        return len(self.samples)

    def by_id(self, sample_id: str) -> Sample | None:
        return next((sample for sample in self.samples if sample.sample_id == sample_id), None)


def default_samples_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "assets" / "samples"


def load_sample_set(directory: Path | None = None) -> SampleSet:
    """Load the manifest; return an empty set when samples are not bundled."""
    directory = directory or default_samples_dir()
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return SampleSet((), "", "", "")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("classes") != SURGICAL_CLASSES:
        raise ValueError("Sample manifest classes do not match the canonical ontology.")
    samples = []
    for entry in manifest.get("samples", []):
        image_path = directory / entry["image"]
        labels_path = directory / entry["labels"]
        if not (image_path.is_file() and labels_path.is_file()):
            continue
        samples.append(
            Sample(
                sample_id=entry["id"],
                title=entry["title"],
                image_path=image_path,
                labels_path=labels_path,
                source=entry.get("source", ""),
                present=tuple(entry.get("present", [])),
                area_fraction={name: float(value) for name, value in entry.get("area_fraction", {}).items()},
            )
        )
    return SampleSet(
        tuple(samples),
        manifest.get("citation", ""),
        manifest.get("license_note", ""),
        manifest.get("ground_truth", ""),
    )


def label_name(index: int) -> str:
    return SURGICAL_CLASSES[index] if 0 <= index < len(SURGICAL_CLASSES) else OTHER_LABEL_NAME
