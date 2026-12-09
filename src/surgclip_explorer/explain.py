"""Turn map values into the numbers and plain-language lines shown on hover."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .samples import label_name

HOVER_BLOCK = 4  # hover resolution in model-view pixels (224 / 4 = 56 hover blocks per side)

HEAT_BANDS = (
    (0.75, "Strong support", "among the regions that raise this score the most in this image"),
    (0.40, "Moderate support", "this region raises the score, but less than the peak"),
    (0.10, "Weak support", "this region adds only a little to the score"),
    (0.00, "Little or no support", "this region does not raise the score, or lowers it"),
)

ATTENTION_BANDS = (
    (3.0, "Heavily attended", "far more than an even split of attention"),
    (1.0, "Above an even split", "more attention than an even split would give"),
    (0.25, "Below an even split", "less attention than an even split would give"),
    (0.0, "Almost ignored", "very little of the image summary comes from here"),
)


def heat_band(value: float) -> tuple[str, str]:
    """Plain-language label and explanation for a relative heat value in [0, 1]."""
    for threshold, label, meaning in HEAT_BANDS:
        if value >= threshold:
            return label, meaning
    return HEAT_BANDS[-1][1], HEAT_BANDS[-1][2]


def attention_band(ratio_to_uniform: float) -> tuple[str, str]:
    """Label for an attention weight expressed as a multiple of the even-split weight."""
    for threshold, label, meaning in ATTENTION_BANDS:
        if ratio_to_uniform >= threshold:
            return label, meaning
    return ATTENTION_BANDS[-1][1], ATTENTION_BANDS[-1][2]


def rank_grid(values: np.ndarray) -> np.ndarray:
    """Rank of every cell, 1 = largest value."""
    flat = np.asarray(values, dtype=np.float64).ravel()
    order = np.argsort(-flat, kind="stable")
    ranks = np.empty(flat.size, dtype=np.int32)
    ranks[order] = np.arange(1, flat.size + 1)
    return ranks.reshape(values.shape)


def region_name(row: int, col: int, grid: int = 7) -> str:
    """Rough position of a grid cell in words, e.g. "upper left"."""
    vertical = ("upper", "middle", "lower")[min(2, row * 3 // grid)]
    horizontal = ("left", "centre", "right")[min(2, col * 3 // grid)]
    return "centre" if (vertical, horizontal) == ("middle", "centre") else f"{vertical} {horizontal}"


def hottest_cell(values: np.ndarray) -> tuple[int, int]:
    row, col = np.unravel_index(int(np.argmax(values)), values.shape)
    return int(row), int(col)


def block_mean(values: np.ndarray, block: int = HOVER_BLOCK) -> np.ndarray:
    size = values.shape[0] // block
    return values[: size * block, : size * block].reshape(size, block, size, block).mean(axis=(1, 3))


def block_labels(labels: np.ndarray, block: int = HOVER_BLOCK) -> np.ndarray:
    """Label at the centre of each hover block."""
    offset = block // 2
    return labels[offset::block, offset::block]


@dataclass(frozen=True)
class HoverPayload:
    z: np.ndarray  # (blocks, blocks) colour values in [0, 1]
    customdata: list[list[list[object]]]  # (blocks, blocks, fields)
    template: str


def _cell_index(blocks: int, grid: int, size: int, block: int) -> np.ndarray:
    centres = np.arange(blocks) * block + block // 2
    return np.minimum(grid - 1, centres * grid // size)


def _truth_text(labels: np.ndarray | None, truth_state: str, row: int, col: int) -> str:
    if labels is None:
        return "not available for this image"
    if truth_state != "shown":
        return "hidden until you reveal the ground truth"
    return label_name(int(labels[row, col]))


def gradcam_hover(
    *,
    display: np.ndarray,
    grid_relative: np.ndarray,
    grid_raw: np.ndarray,
    attention: np.ndarray | None,
    labels: np.ndarray | None,
    truth_state: str,
    target: str,
    scale_note: str,
) -> HoverPayload:
    """Hover content for a class-specific Grad-CAM map.

    ``display`` is the smoothed 224x224 map that is coloured; ``grid_relative`` and
    ``grid_raw`` are the underlying 7x7 cells (fraction of peak, and signed raw value).
    """
    size, grid = display.shape[0], grid_raw.shape[0]
    z = block_mean(display)
    blocks = z.shape[0]
    cell = _cell_index(blocks, grid, size, HOVER_BLOCK)
    ranks = rank_grid(grid_raw)
    truth = block_labels(labels) if labels is not None else None
    uniform_pct = 100.0 / (grid * grid + 1)
    customdata: list[list[list[object]]] = []
    for i in range(blocks):
        row_cells: list[list[object]] = []
        for j in range(blocks):
            r, c = int(cell[i]), int(cell[j])
            label, meaning = heat_band(float(z[i, j]))
            raw = float(grid_raw[r, c])
            row_cells.append(
                [
                    f"{label} for “{target}”",
                    meaning,
                    r + 1,
                    c + 1,
                    round(float(grid_relative[r, c]), 3),
                    f"{raw:+.5f}" + ("" if raw > 0 else " (negative: shown as 0)"),
                    int(ranks[r, c]),
                    "n/a" if attention is None else f"{100.0 * float(attention[r, c]):.1f}%",
                    _truth_text(truth, truth_state, i, j),
                ]
            )
        customdata.append(row_cells)
    template = (
        "<b>%{customdata[0]}</b><br>"
        "<i>%{customdata[1]}</i><br>"
        f"Colour here: <b>%{{z:.2f}}</b> of the peak ({scale_note}), blended from nearby cells<br>"
        f"Underlying cell: row %{{customdata[2]}}, column %{{customdata[3]}} of {grid}×{grid} · "
        f"rank %{{customdata[6]}} of {grid * grid}<br>"
        "Cell value: %{customdata[4]:.2f} of peak · raw Grad-CAM %{customdata[5]}<br>"
        f"Attention pool on this cell: %{{customdata[7]}} (even split = {uniform_pct:.1f}%)<br>"
        "Ground truth here: %{customdata[8]}"
        "<extra></extra>"
    )
    return HoverPayload(z=z, customdata=customdata, template=template)


def attention_hover(
    *,
    attention: np.ndarray,
    display: np.ndarray,
    labels: np.ndarray | None,
    truth_state: str,
) -> HoverPayload:
    """Hover content for the class-agnostic attention-pool map."""
    size, grid = display.shape[0], attention.shape[0]
    z = block_mean(display)
    blocks = z.shape[0]
    cell = _cell_index(blocks, grid, size, HOVER_BLOCK)
    ranks = rank_grid(attention)
    truth = block_labels(labels) if labels is not None else None
    uniform = 1.0 / (grid * grid + 1)
    customdata: list[list[list[object]]] = []
    for i in range(blocks):
        row_cells: list[list[object]] = []
        for j in range(blocks):
            r, c = int(cell[i]), int(cell[j])
            weight = float(attention[r, c])
            label, meaning = attention_band(weight / uniform)
            row_cells.append(
                [
                    label,
                    meaning,
                    r + 1,
                    c + 1,
                    f"{100.0 * weight:.1f}%",
                    f"{weight / uniform:.1f}×",
                    int(ranks[r, c]),
                    _truth_text(truth, truth_state, i, j),
                ]
            )
        customdata.append(row_cells)
    template = (
        "<b>%{customdata[0]}</b><br>"
        "<i>%{customdata[1]}</i><br>"
        "Attention on this cell: <b>%{customdata[4]}</b> of the total "
        f"(even split = {100.0 * uniform:.1f}%, so %{{customdata[5]}} an even share)<br>"
        f"Grid cell: row %{{customdata[2]}}, column %{{customdata[3]}} of {grid}×{grid} · "
        f"rank %{{customdata[6]}} of {grid * grid}<br>"
        "Same for every class: attention does not read the text prompt<br>"
        "Ground truth here: %{customdata[7]}"
        "<extra></extra>"
    )
    return HoverPayload(z=z, customdata=customdata, template=template)


def plain_hover(
    *,
    size: int,
    attention: np.ndarray | None,
    labels: np.ndarray | None,
    truth_state: str,
    grid: int = 7,
) -> HoverPayload:
    """Hover content for the un-coloured model view: position, attention and ground truth."""
    blocks = size // HOVER_BLOCK
    cell = _cell_index(blocks, grid, size, HOVER_BLOCK)
    truth = block_labels(labels) if labels is not None else None
    customdata: list[list[list[object]]] = []
    for i in range(blocks):
        row_cells: list[list[object]] = []
        for j in range(blocks):
            r, c = int(cell[i]), int(cell[j])
            row_cells.append(
                [
                    _truth_text(truth, truth_state, i, j),
                    r + 1,
                    c + 1,
                    "n/a" if attention is None else f"{100.0 * float(attention[r, c]):.1f}%",
                ]
            )
        customdata.append(row_cells)
    template = (
        "<b>Ground truth here: %{customdata[0]}</b><br>"
        "Pixel (%{x:.0f}, %{y:.0f}) of the 224×224 view CLIP sees<br>"
        f"Grid cell: row %{{customdata[1]}}, column %{{customdata[2]}} of {grid}×{grid}"
        + ("" if attention is None else "<br>Attention pool on this cell: %{customdata[3]}")
        + "<extra></extra>"
    )
    return HoverPayload(z=np.zeros((blocks, blocks), dtype=np.float32), customdata=customdata, template=template)
