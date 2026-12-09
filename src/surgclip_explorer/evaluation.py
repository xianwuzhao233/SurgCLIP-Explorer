"""Small, dependency-free metrics for judging a zero-shot prompt design against ground truth."""
from __future__ import annotations

from dataclasses import dataclass
from math import comb

import numpy as np


def softmax_share(scores: np.ndarray, logit_scale: float) -> np.ndarray:
    """CLIP's own read-out: multiply cosines by the learned scale, then softmax.

    The result is each class's share *among the listed prompts*. It always sums to 1,
    so it is not the probability that a structure is present.
    """
    logits = np.asarray(scores, dtype=np.float64) * float(logit_scale)
    logits -= logits.max()
    weights = np.exp(logits)
    return (weights / weights.sum()).astype(np.float64)


def average_precision(scores: np.ndarray, present: np.ndarray) -> float:
    """Ranking quality for one frame: 1.0 when every present class outranks every absent one."""
    present = np.asarray(present, dtype=bool)
    if not present.any():
        return float("nan")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    hits = present[order]
    precision_at_k = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision_at_k * hits).sum() / hits.sum())


def chance_average_precision(n_present: int, n_classes: int) -> float:
    """Expected average precision of a random ranking (exact)."""
    if n_present <= 0 or n_classes <= 0:
        return float("nan")
    if n_classes == 1:
        return 1.0
    total = 0.0
    for k in range(1, n_classes + 1):
        total += (1.0 + (k - 1) * (n_present - 1) / (n_classes - 1)) / k
    return total / n_classes


def top1_hit(scores: np.ndarray, present: np.ndarray) -> bool:
    return bool(np.asarray(present, dtype=bool)[int(np.argmax(scores))])


def auroc(values: np.ndarray, labels: np.ndarray) -> float | None:
    """Probability that a positive frame scores above a negative one (ties count half)."""
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    positives, negatives = values[labels], values[~labels]
    if len(positives) == 0 or len(negatives) == 0:
        return None
    greater = (positives[:, None] > negatives[None, :]).sum()
    ties = (positives[:, None] == negatives[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(positives) * len(negatives)))


def sign_test_p(wins: int, losses: int) -> float:
    """Two-sided sign test: how often a split at least this lopsided arises from coin flips."""
    n = wins + losses
    if n == 0:
        return 1.0
    extreme = max(wins, losses)
    tail = sum(comb(n, k) for k in range(extreme, n + 1)) / 2**n
    return float(min(1.0, 2.0 * tail))


def pointing_check(raw_cam: np.ndarray, labels: np.ndarray, class_index: int, min_cover: float = 0.10) -> tuple[bool, float]:
    """Does the hottest Grad-CAM cell sit on the structure?

    A cell "contains" the class when the class covers at least ``min_cover`` of it.
    Returns (hit, chance), where chance is the share of cells that contain the class,
    i.e. the hit rate of pointing at a random cell.
    """
    grid = raw_cam.shape[0]
    size = labels.shape[0]
    step = size // grid
    blocks = (labels[: grid * step, : grid * step] == class_index).reshape(grid, step, grid, step)
    contains = blocks.mean(axis=(1, 3)) >= min_cover
    row, col = np.unravel_index(int(np.argmax(raw_cam)), raw_cam.shape)
    return bool(contains[row, col]), float(contains.mean())


@dataclass(frozen=True)
class BenchmarkResult:
    scores: np.ndarray  # (frames, classes)
    presence: np.ndarray  # (frames, classes) bool
    frame_ap: np.ndarray  # (frames,)
    frame_top1: np.ndarray  # (frames,) bool
    class_auc: tuple[float | None, ...]
    mean_ap: float
    chance_ap: float
    top1_rate: float
    chance_top1: float

    @property
    def mean_auc(self) -> float:
        values = [value for value in self.class_auc if value is not None]
        return float(np.mean(values)) if values else float("nan")


def evaluate_scores(scores: np.ndarray, presence: np.ndarray) -> BenchmarkResult:
    scores = np.asarray(scores, dtype=np.float64)
    presence = np.asarray(presence, dtype=bool)
    if scores.shape != presence.shape or scores.ndim != 2:
        raise ValueError("scores and presence must both have shape (frames, classes).")
    n_classes = scores.shape[1]
    frame_ap = np.array([average_precision(s, p) for s, p in zip(scores, presence)])
    frame_top1 = np.array([top1_hit(s, p) for s, p in zip(scores, presence)])
    chance = [chance_average_precision(int(p.sum()), n_classes) for p in presence]
    class_auc = tuple(auroc(scores[:, c], presence[:, c]) for c in range(n_classes))
    return BenchmarkResult(
        scores=scores,
        presence=presence,
        frame_ap=frame_ap,
        frame_top1=frame_top1,
        class_auc=class_auc,
        mean_ap=float(np.nanmean(frame_ap)),
        chance_ap=float(np.nanmean(chance)),
        top1_rate=float(frame_top1.mean()),
        chance_top1=float(presence.mean()),
    )


@dataclass(frozen=True)
class Comparison:
    wins: int
    losses: int
    ties: int
    p_value: float
    delta_ap: float
    delta_top1: float
    class_delta: tuple[float | None, ...]


def compare(baseline: BenchmarkResult, variant: BenchmarkResult, tolerance: float = 1e-9) -> Comparison:
    difference = variant.frame_ap - baseline.frame_ap
    wins = int((difference > tolerance).sum())
    losses = int((difference < -tolerance).sum())
    class_delta = tuple(
        None if before is None or after is None else after - before
        for before, after in zip(baseline.class_auc, variant.class_auc)
    )
    return Comparison(
        wins=wins,
        losses=losses,
        ties=int(len(difference) - wins - losses),
        p_value=sign_test_p(wins, losses),
        delta_ap=variant.mean_ap - baseline.mean_ap,
        delta_top1=variant.top1_rate - baseline.top1_rate,
        class_delta=class_delta,
    )
