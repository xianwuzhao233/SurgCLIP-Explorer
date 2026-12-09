"""Level 2 · Explore: pick a frame, click a class, hover the map."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from .. import explain, figures
from ..attention import compute_attention_pool
from ..classifiers import ZeroShotCLIPAdapter
from ..config import SURGICAL_CLASSES, AppConfig
from ..data_loader import LoadedImage
from ..gradcam import DegenerateCAMError, compute_gradcam_multi, relative_heat, upsample_grid
from ..preprocessing import create_model_view
from ..samples import SampleSet
from .common import (
    MAP_ATTENTION, MAP_GRADCAM, Analysis, analyse, compute_analysis, dev_panel, get_adapter, go_to, page_strip,
    pick_image, reproduce_snippet,
)


def _pick_from_chart() -> None:
    points = st.session_state.get("score_chart", {}).get("selection", {}).get("points", [])
    if not points:
        return
    name = points[0].get("customdata")
    if isinstance(name, (list, tuple)):
        name = name[0] if name else None
    if name not in SURGICAL_CLASSES:
        name = str(points[0].get("y", "")).lstrip("✓✗ ").strip()
    if name in SURGICAL_CLASSES:
        st.session_state["target_class"] = name


def _scores_panel(analysis: Analysis, present: np.ndarray | None, target: str) -> None:
    st.subheader("What CLIP ranks highest")
    scores = analysis.scores
    rank_of = {index: rank for rank, index in enumerate(analysis.ranking, start=1)}
    hover_lines = []
    for index, name in enumerate(SURGICAL_CLASSES):
        truth = ""
        if present is not None:
            truth = "<br>Ground truth: " + ("present" if present[index] else "not in this frame")
        hover_lines.append(
            f"<b>{name}</b><br>Cosine similarity: <b>{scores[index]:.4f}</b> · rank {rank_of[index]} of 11{truth}"
            "<br><i>Click to see its map</i>"
        )
    st.plotly_chart(
        figures.score_figure(
            SURGICAL_CLASSES, scores, view="dots", selected=target, present=present,
            value_label="cosine similarity (zoomed axis)",
            hover_lines=hover_lines,
        ),
        key="score_chart", on_select=_pick_from_chart, selection_mode="points", config=figures.PLOT_CONFIG,
    )
    marks = " ✓ = really present, ✗ = absent." if present is not None else ""
    st.caption(
        f"**Click a class to see its map.** Blue is the class shown on the right.{marks} All 11 scores sit between "
        f"{scores.min():.3f} and {scores.max():.3f}, so the axis is zoomed in. These are similarities, not probabilities."
    )
    if present is not None:
        count = int(present.sum())
        top = sum(bool(present[index]) for index in analysis.ranking[:count])
        st.markdown(
            f"**Check:** {count} structures are really in this frame. CLIP's top {count} contains **{top}** of them; "
            f"a random ranking would get about {count * count / len(SURGICAL_CLASSES):.1f}."
        )


def _map_panel(loaded: LoadedImage, analysis: Analysis, labels: np.ndarray | None, state: str,
               present: np.ndarray | None) -> None:
    st.subheader("Where the evidence is")
    class_column, kind_column, options_column = st.columns([1.5, 1.6, 1.0], vertical_alignment="bottom")
    target = class_column.selectbox("Class", SURGICAL_CLASSES, key="target_class")
    kind = kind_column.segmented_control(
        "Map", [MAP_GRADCAM, MAP_ATTENTION], key="map_kind", required=True,
        help="Grad-CAM: which regions raise the score of the chosen class. Attention: where CLIP itself looks, "
             "whatever the class.",
    )
    with options_column.popover("Options", width="stretch"):
        opacity = st.slider("Map opacity", min_value=0.0, max_value=1.0, step=0.05, key="map_opacity")
        palette_name = st.radio(
            "Colours", list(figures.COLOR_SCALES), key="map_palette",
            help="The single-hue palette is easier to read with colour-vision deficiency.",
        )
        grid_lines = st.toggle("Show the 7×7 grid", key="map_grid")
    palette = figures.COLOR_SCALES[palette_name]
    view = create_model_view(loaded.image)
    attention = analysis.attention.weights
    index = SURGICAL_CLASSES.index(target)
    if kind == MAP_ATTENTION:
        payload = explain.attention_hover(
            attention=attention, display=upsample_grid(attention / float(attention.max())), labels=labels,
            truth_state=state,
        )
        figure = figures.image_figure(
            view, payload, colorscale=palette, opacity=opacity, show_grid=grid_lines,
            scale_ticks=figures.attention_ticks(attention),
            scale_title="share of all attention on a cell (an even split is 2.0%)",
            highlight_cell=explain.hottest_cell(attention),
        )
        row, col = explain.hottest_cell(attention)
        reading = (
            f"**Reading:** {100 * float(attention[row, col]):.0f}% of CLIP's attention lands on one cell in the "
            f"**{explain.region_name(row, col)}**. This map is the same whichever class you pick."
        )
    else:
        try:
            grid = relative_heat(analysis.raw_cams[index])
        except DegenerateCAMError:
            st.warning("This class has no positive evidence anywhere in the image, so there is no map to show.")
            return
        payload = explain.gradcam_hover(
            display=upsample_grid(grid), grid_relative=grid, grid_raw=analysis.raw_cams[index], attention=attention,
            labels=labels, truth_state=state, target=target, scale_note="this map's own peak",
        )
        figure = figures.image_figure(
            view, payload, colorscale=palette, opacity=opacity, show_grid=grid_lines,
            scale_title=f"support for “{target}”: 0 = none, 1 = strongest in this map",
            highlight_cell=explain.hottest_cell(analysis.raw_cams[index]),
        )
        row, col = explain.hottest_cell(analysis.raw_cams[index])
        truth = ""
        if present is not None:
            truth = (
                f" Ground truth: “{target}” is **present** in this frame."
                if present[index]
                else f" Ground truth: “{target}” is **not in this frame**, yet the map still has a red hotspot."
            )
        reading = f"**Reading:** the strongest support for “{target}” is in the **{explain.region_name(row, col)}**.{truth}"
    st.plotly_chart(figure, key="main_map", config=figures.PLOT_CONFIG)
    st.caption(
        "**Hover the image** for the number behind each colour. Warm colours are high, cool colours are low, and the "
        "white outline marks the hottest cell. Red means “strongest in this map”, not “the structure is here”."
    )
    st.markdown(reading)


def render(config: AppConfig, samples: SampleSet) -> None:
    page_strip("explore")
    adapter = get_adapter(config)
    if adapter is None:
        return
    loaded, sample = pick_image(samples)
    if loaded is None:
        return
    analysis = analyse(adapter, loaded)
    if analysis is None:
        return
    show_truth = sample is not None and st.session_state.get("show_truth", True)
    state = "shown" if show_truth else ("hidden" if sample is not None else "unavailable")
    labels = sample.load_labels() if sample is not None else None
    present = sample.present_mask if show_truth else None

    left, right = st.columns([1.0, 1.05], gap="large")
    with left:
        _scores_panel(analysis, present, st.session_state.get("target_class", "liver"))
    with right:
        _map_panel(loaded, analysis, labels, state, present)

    target = st.session_state.get("target_class", "liver")

    def live_data() -> None:
        st.markdown("**Tensor shapes along the pipeline**")
        st.dataframe(
            pd.DataFrame(
                [
                    ("input after preprocessing", "(1, 3, 224, 224)"),
                    ("ResNet layer4 activation (Grad-CAM target)", str(analysis.activation_shape)),
                    ("tokens entering the attention pool", str(analysis.attention.token_shape)),
                    ("image embedding", f"({analysis.embedding_dim},)"),
                    ("class embeddings", str(tuple(adapter.default_bank.class_embeddings.shape))),
                    ("raw Grad-CAM, all classes", str(analysis.raw_cams.shape)),
                ],
                columns=["stage", "shape"],
            ),
            hide_index=True, width="stretch",
        )
        st.markdown(f"**Raw signed Grad-CAM grid for “{target}”** (before clipping and scaling)")
        st.dataframe(pd.DataFrame(analysis.raw_cams[SURGICAL_CLASSES.index(target)]).style.format("{:+.5f}"), width="stretch")
        st.markdown("**The five sentences behind this class**")
        for prompt in adapter.default_bank.prompt_set.prompts_for(SURGICAL_CLASSES.index(target)):
            st.markdown(f"- “{prompt}”")
        timings = " · ".join(f"{name}: {value:.0f} ms" for name, value in analysis.timings_ms.items())
        st.caption(f"{timings} · {'read from the session cache' if analysis.cached else 'computed just now'}")

    dev_panel(
        "scores, maps and hover values",
        functions=[compute_analysis, ZeroShotCLIPAdapter.encode_prompt_set, compute_gradcam_multi, relative_heat,
                   compute_attention_pool, explain.gradcam_hover, figures.image_figure],
        data=live_data,
        snippet=reproduce_snippet(loaded, sample, target),
    )
    st.button("Next: test your own prompts in Level 3 →", type="primary", on_click=go_to, args=("experiment",))
