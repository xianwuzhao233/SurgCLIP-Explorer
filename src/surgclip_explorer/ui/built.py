"""How it's built: the stack, measured speed, one thing we learned, and the limits."""
from __future__ import annotations

import time

import numpy as np
import streamlit as st

from .. import evaluation, explain, figures
from ..classifiers import PromptSet, ZeroShotCLIPAdapter
from ..config import PROMPT_TEMPLATES, SURGICAL_CLASSES, AppConfig
from ..gradcam import relative_heat, upsample_grid
from ..preprocessing import create_model_view
from ..samples import SampleSet
from .common import DEFAULT_SAMPLE, compute_analysis, dev_panel, get_adapter, go_to, load_path, page_strip
from .content import DESCRIPTIVE_WORDINGS, LIMITATIONS, STACK_DOT, STACK_POINTS, TRADEOFFS
from .experiment import benchmark_embeddings, benchmark_scores


def measure(adapter: ZeroShotCLIPAdapter, samples: SampleSet) -> dict[str, float]:
    """Time each stage once on this server, without any cache."""
    sample = samples.by_id(DEFAULT_SAMPLE) or samples.samples[0]
    loaded = load_path(str(sample.image_path))
    analysis = compute_analysis(adapter, loaded.image, adapter.default_bank)
    start = time.perf_counter()
    bank = adapter.encode_prompt_set(PromptSet("timing", tuple(PROMPT_TEMPLATES), tuple(DESCRIPTIVE_WORDINGS)))
    embeddings = benchmark_embeddings(adapter, adapter.identity, tuple(str(s.image_path) for s in samples.samples))
    presence = np.stack([s.present_mask for s in samples.samples])
    evaluation.evaluate_scores(benchmark_scores(embeddings, bank, False), presence)
    prompts_ms = (time.perf_counter() - start) * 1000.0
    index = SURGICAL_CLASSES.index("liver")
    grid = relative_heat(analysis.raw_cams[index])
    payload = explain.gradcam_hover(
        display=upsample_grid(grid), grid_relative=grid, grid_raw=analysis.raw_cams[index],
        attention=analysis.attention.weights, labels=sample.load_labels(), truth_state="shown", target="liver",
        scale_note="this map's own peak",
    )
    figure = figures.image_figure(create_model_view(loaded.image), payload, colorscale="Turbo", opacity=0.5)
    return {
        "load_ms": adapter.load_ms,
        "frame_ms": sum(analysis.timings_ms.values()),
        "prompts_ms": prompts_ms,
        "payload_kb": len(figure.to_json()) / 1024.0,
    }


def _speed(adapter: ZeroShotCLIPAdapter, samples: SampleSet) -> None:
    st.subheader("2 · How fast it is, and why")
    if "latency" not in st.session_state:
        with st.spinner("Timing each stage on this server…"):
            st.session_state["latency"] = measure(adapter, samples)
    timing = st.session_state["latency"]
    tiles = st.columns(4)
    tiles[0].metric("Start-up, once", f"{timing['load_ms'] / 1000:.1f} s", help="Load the weights and encode the 55 default sentences.")
    tiles[1].metric("Open a frame", f"{timing['frame_ms'] / 1000:.1f} s", help="Scores, Grad-CAM for all 11 classes, and attention.")
    tiles[2].metric("Switch class", "instant", help="Already computed when the frame was opened.")
    tiles[3].metric("Test new prompts", f"{timing['prompts_ms'] / 1000:.1f} s", help="Encode 55 new sentences and score all 24 frames from cached image embeddings.")
    for line in TRADEOFFS:
        st.markdown(f"- {line}")
    st.caption(
        f"Measured live on this server ({adapter.device}). One map with its hover values is about "
        f"{timing['payload_kb']:.0f} KB."
    )
    dev_panel("timing", functions=[measure, compute_analysis])


def _insight(adapter: ZeroShotCLIPAdapter, samples: SampleSet) -> None:
    st.subheader("3 · What we learned: CLIP is biased before it is blind")
    embeddings = benchmark_embeddings(adapter, adapter.identity, tuple(str(s.image_path) for s in samples.samples))
    presence = np.stack([s.present_mask for s in samples.samples])
    raw_scores = benchmark_scores(embeddings, adapter.default_bank, False)
    raw = evaluation.evaluate_scores(raw_scores, presence)
    centred = evaluation.evaluate_scores(benchmark_scores(embeddings, adapter.default_bank, True), presence)
    means = raw_scores.mean(axis=0)
    highest, lowest = int(np.argmax(means)), int(np.argmin(means))
    chart, text = st.columns([1.15, 1.0], gap="large")
    with chart:
        st.plotly_chart(
            figures.range_figure(SURGICAL_CLASSES, raw_scores.min(axis=0), means, raw_scores.max(axis=0), float(means.mean())),
            key="built_ranges", config=figures.PLOT_CONFIG,
        )
        st.caption("Each line is one class's score across all 24 frames; the dot is its average. The dots do not line up.")
    with text:
        tiles = st.columns(3)
        tiles[0].metric("Default prompts", f"{raw.mean_ap:.2f}", help="Ranking quality with the default prompts.")
        tiles[1].metric("Random ranking", f"{raw.chance_ap:.2f}", help="What a random ordering of the 11 classes scores on the same frames.")
        tiles[2].metric("Offsets removed", f"{centred.mean_ap:.2f}", delta=f"{centred.mean_ap - raw.mean_ap:+.2f}")
        st.markdown(
            f"With the default prompts CLIP ranks structures **worse than chance**. But the image is not being "
            f"ignored: every prompt carries a fixed offset. “{SURGICAL_CLASSES[highest]}” averages {means[highest]:.3f} "
            f"on every frame and “{SURGICAL_CLASSES[lowest]}” only {means[lowest]:.3f}, whatever the image shows.\n\n"
            f"Subtract each class's average, with no labels and no training, and ranking quality rises to "
            f"**{centred.mean_ap:.2f}**."
        )
        st.button("Try it yourself in Level 3 →", on_click=go_to, args=("experiment",))
    dev_panel("benchmark", functions=[benchmark_scores, evaluation.evaluate_scores, evaluation.average_precision])


def render(config: AppConfig, samples: SampleSet) -> None:
    page_strip("built")
    st.subheader("1 · The stack")
    st.graphviz_chart(STACK_DOT, width="stretch")
    for column, point in zip(st.columns(len(STACK_POINTS)), STACK_POINTS):
        column.markdown(point)
    adapter = get_adapter(config)
    if adapter is None or len(samples) == 0:
        st.info("The live measurements need the CLIP model and the bundled sample frames.")
    else:
        _speed(adapter, samples)
        _insight(adapter, samples)
    st.subheader("4 · What it cannot do")
    for item in LIMITATIONS:
        st.markdown(f"- {item}")
