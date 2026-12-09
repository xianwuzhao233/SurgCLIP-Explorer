"""Plotly figure builders. Every figure carries its own hover layer and scale legend."""
from __future__ import annotations

import base64
import io
import math

import numpy as np
import plotly.graph_objects as go
from PIL import Image

from .explain import HOVER_BLOCK, HoverPayload

# Chart chrome and inks (light surface).
INK = "#191919"
INK_SECONDARY = "#666666"
GRIDLINE = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
ACCENT = "#257de0"  # the one highlighted series
MUTED = "#c2c2c2"  # context marks
BEFORE = "#84b9f3"  # "baseline" shade of the accent hue
AFTER = "#1757ac"  # "your variant" shade of the accent hue
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

SINGLE_HUE = [
    [0.0, "#cce3fd"],
    [0.25, "#84b9f3"],
    [0.5, "#338ced"],
    [0.75, "#1b64be"],
    [1.0, "#0e3d7e"],
]
COLOR_SCALES = {
    "Classic heat (blue → red)": "Turbo",
    "Single hue (light → dark blue)": SINGLE_HUE,
}
TRANSPARENT_SCALE = [[0.0, "rgba(0,0,0,0)"], [1.0, "rgba(0,0,0,0)"]]
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False, "doubleClick": False}


def attention_ticks(attention: np.ndarray) -> tuple[str, ...]:
    """Colour-bar labels in real units: percent of all attention, up to the most attended cell."""
    peak = 100.0 * float(np.max(attention))
    return tuple(f"{peak * fraction:.0f}%" for fraction in (0.0, 0.25, 0.5, 0.75, 1.0))


def _data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _base_layout(height: int) -> dict:
    return dict(
        height=height,
        margin=dict(l=0, r=0, t=4, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK, size=13),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(family=FONT, color=INK, size=13), align="left"),
        showlegend=False,
    )


def image_figure(
    base: Image.Image,
    hover: HoverPayload,
    *,
    colorscale: object | None = None,
    opacity: float = 0.0,
    show_grid: bool = False,
    grid: int = 7,
    scale_ticks: tuple[str, ...] = ("0", "0.25", "0.5", "0.75", "1"),
    scale_title: str = "",
    highlight_cell: tuple[int, int] | None = None,
    height: int = 470,
) -> go.Figure:
    """A model-view image with an optional coloured map on top and a hover layer.

    The hover layer is a grid of 4x4-pixel blocks. When ``colorscale`` is None the
    layer is invisible and only supplies hover text.
    """
    size = base.size[0]
    blocks = hover.z.shape[0]
    visible = colorscale is not None
    figure = go.Figure()
    figure.add_trace(
        go.Image(source=_data_uri(base), x0=0, y0=0, dx=1, dy=1, hoverinfo="skip", zsmooth="fast")
    )
    figure.add_trace(
        go.Heatmap(
            z=np.round(hover.z, 4),
            x0=(HOVER_BLOCK - 1) / 2,
            dx=HOVER_BLOCK,
            y0=(HOVER_BLOCK - 1) / 2,
            dy=HOVER_BLOCK,
            zmin=0.0,
            zmax=1.0,
            zsmooth="best" if visible else False,
            colorscale=colorscale if visible else TRANSPARENT_SCALE,
            opacity=opacity if visible else 1.0,
            customdata=hover.customdata,
            hovertemplate=hover.template,
            showscale=visible,
            colorbar=dict(
                orientation="h",
                thickness=12,
                len=0.94,
                x=0.5,
                xanchor="center",
                y=-0.03,
                yanchor="top",
                tickmode="array",
                tickvals=[0.0, 0.25, 0.5, 0.75, 1.0],
                ticktext=list(scale_ticks),
                tickfont=dict(size=12, color=INK_SECONDARY),
                title=dict(text=scale_title, side="bottom", font=dict(size=12, color=INK_SECONDARY)),
                outlinewidth=0,
            ),
        )
    )
    shapes = []
    if show_grid:
        step = size / grid
        for k in range(1, grid):
            position = k * step - 0.5
            line = dict(color="rgba(255,255,255,0.75)", width=1)
            shapes.append(dict(type="line", x0=position, x1=position, y0=-0.5, y1=size - 0.5, line=line))
            shapes.append(dict(type="line", x0=-0.5, x1=size - 0.5, y0=position, y1=position, line=line))
    if highlight_cell is not None:
        step = size / grid
        row, col = highlight_cell
        shapes.append(
            dict(
                type="rect",
                x0=col * step - 0.5,
                x1=(col + 1) * step - 0.5,
                y0=row * step - 0.5,
                y1=(row + 1) * step - 0.5,
                line=dict(color="#ffffff", width=2),
            )
        )
    layout = _base_layout(height + (70 if visible else 0))
    layout.update(
        xaxis=dict(range=[-0.5, size - 0.5], visible=False, fixedrange=True, constrain="domain"),
        yaxis=dict(range=[size - 0.5, -0.5], visible=False, fixedrange=True, scaleanchor="x", constrain="domain"),
        shapes=shapes,
        dragmode=False,
    )
    figure.update_layout(**layout)
    assert blocks * HOVER_BLOCK == size, "hover grid must tile the model view"
    return figure


def score_figure(
    names: list[str],
    values: np.ndarray,
    *,
    view: str,
    selected: str | None,
    present: np.ndarray | None,
    value_label: str,
    hover_lines: list[str],
) -> go.Figure:
    """Ranked class scores. ``view`` is "bars" (from zero) or "dots" (zoomed, no bar baseline).

    One hue: the selected class wears the accent, the rest stay grey. Ground truth is a
    text mark on the label, never a colour.
    """
    order = np.argsort(np.asarray(values))  # ascending, so the best ends up on top
    labels, ordered_names = [], []
    for index in order:
        mark = ""
        if present is not None:
            mark = "✓ " if present[index] else "✗ "
        labels.append(f"{mark}{names[index]}")
        ordered_names.append(names[index])
    ordered = [float(values[index]) for index in order]
    colors = [ACCENT if names[index] == selected else MUTED for index in order]
    hover = [hover_lines[index] for index in order]
    figure = go.Figure()
    if view == "dots":
        low, high = min(ordered), max(ordered)
        pad = max(1e-6, (high - low) * 0.12)
        for label, value in zip(labels, ordered):
            figure.add_shape(
                type="line", x0=low - pad, x1=value, y0=label, y1=label, line=dict(color=GRIDLINE, width=1)
            )
        figure.add_trace(
            go.Scatter(
                x=ordered,
                y=labels,
                mode="markers",
                marker=dict(size=13, color=colors, line=dict(color=SURFACE, width=2)),
                customdata=ordered_names,
                hovertext=hover,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )
        x_axis = dict(range=[low - pad, high + pad], tickformat=".3f")
    else:
        figure.add_trace(
            go.Bar(
                x=ordered,
                y=labels,
                orientation="h",
                width=0.62,
                marker=dict(color=colors, cornerradius=4, line=dict(width=0)),
                customdata=ordered_names,
                hovertext=hover,
                hovertemplate="%{hovertext}<extra></extra>",
            )
        )
        x_axis = dict(range=[0, max(ordered) * 1.08 if max(ordered) > 0 else 1.0])
    layout = _base_layout(34 * len(names) + 70)
    layout.update(
        margin=dict(l=0, r=16, t=6, b=0),
        xaxis=dict(
            title=dict(text=value_label, font=dict(size=12, color=INK_SECONDARY)),
            gridcolor=GRIDLINE,
            zeroline=True,
            zerolinecolor=AXIS,
            linecolor=AXIS,
            tickfont=dict(size=12, color=INK_SECONDARY),
            fixedrange=True,
            **x_axis,
        ),
        yaxis=dict(tickfont=dict(size=13, color=INK), fixedrange=True, showgrid=False),
        bargap=0.3,
        clickmode="event+select",
        hovermode="y",  # the whole row is the hover and click target, not just the mark
        dragmode=False,
    )
    figure.update_layout(**layout)
    figure.update_traces(selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    return figure


def prompt_figure(prompts: list[str], values: np.ndarray, ensemble_value: float) -> go.Figure:
    """Per-prompt cosine scores for one class, with the ensemble score as a reference line."""
    values = np.asarray(values, dtype=float)
    low = min(float(values.min()), ensemble_value)
    high = max(float(values.max()), ensemble_value)
    pad = max(1e-6, (high - low) * 0.25)
    figure = go.Figure()
    for prompt, value in zip(prompts, values):
        figure.add_shape(type="line", x0=low - pad, x1=value, y0=prompt, y1=prompt, line=dict(color=GRIDLINE, width=1))
    figure.add_trace(
        go.Scatter(
            x=values,
            y=prompts,
            mode="markers",
            marker=dict(size=12, color=ACCENT, line=dict(color=SURFACE, width=2)),
            hovertemplate="<b>%{x:.4f}</b> cosine similarity<br>“%{y}”<extra></extra>",
        )
    )
    figure.add_vline(
        x=ensemble_value,
        line=dict(color=INK_SECONDARY, width=1),
        annotation_text=f"ensemble {ensemble_value:.4f}",
        annotation_position="top",
        annotation_font=dict(size=12, color=INK_SECONDARY),
    )
    layout = _base_layout(38 * len(prompts) + 90)
    layout.update(
        margin=dict(l=0, r=16, t=26, b=0),
        xaxis=dict(
            range=[low - pad, high + pad],
            tickformat=".3f",
            title=dict(text="cosine similarity (zoomed axis)", font=dict(size=12, color=INK_SECONDARY)),
            gridcolor=GRIDLINE,
            linecolor=AXIS,
            tickfont=dict(size=12, color=INK_SECONDARY),
            fixedrange=True,
        ),
        yaxis=dict(tickfont=dict(size=12, color=INK), fixedrange=True, showgrid=False, autorange="reversed"),
    )
    figure.update_layout(**layout)
    return figure


def angle_figure(angle_degrees: float) -> go.Figure:
    """Two unit arrows and the angle between them: the picture behind cosine similarity."""
    theta = math.radians(angle_degrees)
    image_tip = (1.0, 0.0)
    text_tip = (math.cos(theta), math.sin(theta))
    arc = np.linspace(0.0, theta, 40)
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=0.32 * np.cos(arc), y=0.32 * np.sin(arc), mode="lines", line=dict(color=AXIS, width=2), hoverinfo="skip"
        )
    )
    for tip, color, name in ((image_tip, MUTED, "image embedding"), (text_tip, ACCENT, "text embedding")):
        figure.add_annotation(
            x=tip[0], y=tip[1], ax=0, ay=0, xref="x", yref="y", axref="x", ayref="y",
            showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=3, arrowcolor=color,
        )
        figure.add_annotation(
            x=tip[0] * 1.08, y=tip[1] * 1.08 + (0.07 if name.startswith("text") else -0.09),
            text=name, showarrow=False, font=dict(size=13, color=INK),
        )
    figure.add_annotation(
        x=0.46 * math.cos(theta / 2), y=0.46 * math.sin(theta / 2), text=f"{angle_degrees:.0f}°",
        showarrow=False, font=dict(size=13, color=INK_SECONDARY),
    )
    layout = _base_layout(300)
    layout.update(
        xaxis=dict(range=[-1.25, 1.35], visible=False, fixedrange=True),
        yaxis=dict(range=[-0.25, 1.2], visible=False, fixedrange=True, scaleanchor="x"),
    )
    figure.update_layout(**layout)
    return figure


def dumbbell_figure(names: list[str], before: list[float | None], after: list[float | None]) -> go.Figure:
    """Before → after per class on one axis (0.5 = no better than guessing)."""
    rows = [(n, b, a) for n, b, a in zip(names, before, after) if b is not None and a is not None]
    rows.sort(key=lambda row: row[2] - row[1])
    labels = [row[0] for row in rows]
    figure = go.Figure()
    for name, start, end in rows:
        figure.add_shape(type="line", x0=start, x1=end, y0=name, y1=name, line=dict(color=AXIS, width=2))
    figure.add_trace(
        go.Scatter(
            x=[row[1] for row in rows], y=labels, mode="markers", name="Baseline prompts",
            marker=dict(size=12, color=BEFORE, line=dict(color=SURFACE, width=2)),
            hovertemplate="<b>%{x:.2f}</b> baseline · %{y}<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[row[2] for row in rows], y=labels, mode="markers", name="Your variant",
            marker=dict(size=12, color=AFTER, symbol="diamond", line=dict(color=SURFACE, width=2)),
            hovertemplate="<b>%{x:.2f}</b> your variant · %{y}<extra></extra>",
        )
    )
    figure.add_vline(
        x=0.5, line=dict(color=INK_SECONDARY, width=1),
        annotation_text="0.5 = guessing", annotation_position="top",
        annotation_font=dict(size=12, color=INK_SECONDARY),
    )
    layout = _base_layout(36 * max(1, len(rows)) + 110)
    layout.update(
        margin=dict(l=0, r=16, t=30, b=0),
        showlegend=True,
        legend=dict(orientation="h", x=0, y=-0.22, font=dict(size=12, color=INK_SECONDARY)),
        xaxis=dict(
            range=[0, 1.02],
            title=dict(text="class separation (AUC): 0.5 = guessing, 1 = perfect",
                       font=dict(size=12, color=INK_SECONDARY)),
            gridcolor=GRIDLINE, linecolor=AXIS, tickfont=dict(size=12, color=INK_SECONDARY), fixedrange=True,
        ),
        yaxis=dict(tickfont=dict(size=13, color=INK), fixedrange=True, showgrid=False),
    )
    figure.update_layout(**layout)
    return figure


def range_figure(names: list[str], low: np.ndarray, mean: np.ndarray, high: np.ndarray, overall: float) -> go.Figure:
    """Per class: the range of its score over all frames (line) and its average (dot)."""
    order = np.argsort(mean)
    labels = [names[i] for i in order]
    figure = go.Figure()
    for i in order:
        figure.add_shape(type="line", x0=float(low[i]), x1=float(high[i]), y0=names[i], y1=names[i],
                         line=dict(color=MUTED, width=4))
    figure.add_trace(
        go.Scatter(
            x=[float(mean[i]) for i in order], y=labels, mode="markers",
            marker=dict(size=12, color=ACCENT, line=dict(color=SURFACE, width=2)),
            customdata=[[float(low[i]), float(high[i])] for i in order],
            hovertemplate="<b>%{y}</b><br>average <b>%{x:.3f}</b> over the benchmark frames"
                          "<br>range %{customdata[0]:.3f} to %{customdata[1]:.3f}<extra></extra>",
        )
    )
    figure.add_vline(
        x=overall, line=dict(color=INK_SECONDARY, width=1), annotation_text="average of all classes",
        annotation_position="top", annotation_font=dict(size=12, color=INK_SECONDARY),
    )
    pad = (float(high.max()) - float(low.min())) * 0.06
    layout = _base_layout(34 * len(names) + 90)
    layout.update(
        margin=dict(l=0, r=16, t=28, b=0),
        xaxis=dict(
            range=[float(low.min()) - pad, float(high.max()) + pad], tickformat=".3f",
            title=dict(text="cosine similarity (zoomed): dot = average, line = range",
                       font=dict(size=12, color=INK_SECONDARY)),
            gridcolor=GRIDLINE, linecolor=AXIS, tickfont=dict(size=12, color=INK_SECONDARY), fixedrange=True,
        ),
        yaxis=dict(tickfont=dict(size=13, color=INK), fixedrange=True, showgrid=False),
    )
    figure.update_layout(**layout)
    return figure


def highlight_structure(base: Image.Image, labels: np.ndarray, class_index: int | None) -> Image.Image:
    """Dim everything except one structure and tint that structure in the accent hue."""
    if class_index is None:
        return base.convert("RGB")
    pixels = np.asarray(base.convert("RGB"), dtype=np.float32)
    mask = labels == class_index
    dimmed = pixels * 0.35 + 255.0 * 0.10
    accent = np.array([0x25, 0x7D, 0xE0], dtype=np.float32)
    tinted = pixels * 0.55 + accent * 0.45
    result = np.where(mask[..., None], tinted, dimmed)
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode="RGB")


def crop_overlay(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    """Show the full frame with everything outside CLIP's centre crop dimmed."""
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    left, top, right, bottom = (int(round(value)) for value in box)
    result = pixels * 0.35
    result[top:bottom, left:right] = pixels[top:bottom, left:right]
    line = max(2, pixels.shape[0] // 160)
    for a, b in ((top, top + line), (bottom - line, bottom)):
        result[max(0, a) : b, left:right] = 255.0
    for a, b in ((left, left + line), (right - line, right)):
        result[top:bottom, max(0, a) : b] = 255.0
    return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8), mode="RGB")
