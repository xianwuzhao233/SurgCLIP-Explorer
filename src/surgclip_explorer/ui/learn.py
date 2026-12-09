"""Level 1 · Learn: the task, why a static heatmap falls short, the design goals, and the key ideas."""
from __future__ import annotations

import streamlit as st

from .. import explain, figures
from ..attention import compute_attention_pool
from ..config import SURGICAL_CLASSES, AppConfig
from ..gradcam import compute_gradcam_multi, relative_heat, upsample_grid
from ..preprocessing import create_model_view
from ..samples import SampleSet
from .common import DEFAULT_SAMPLE, PROJECT_ROOT, analyse, dev_panel, get_adapter, go_to, load_path, page_strip
from .content import (
    CLASS_GLOSSARY, CLIP_IDEAS, COLOR_READING, DESIGN_GOALS, MAP_NOTES, PIPELINE_DOT, QUIZ, SOURCES,
    STATIC_QUESTIONS, TASK_TEXT,
)

STATIC_EXAMPLE = PROJECT_ROOT / "assets" / "overview" / "static_gradcam.jpg"


def _task_and_static() -> None:
    task, static = st.columns([1.15, 1.0], gap="large")
    with task:
        st.subheader("The task")
        st.markdown(TASK_TEXT)
    with static:
        st.subheader("Why one static heatmap is not enough")
        picture, questions = st.columns([0.8, 1.2], gap="medium")
        if STATIC_EXAMPLE.is_file():
            picture.image(str(STATIC_EXAMPLE), width="stretch")
            picture.caption("Grad-CAM for “liver”, as a paper would print it.")
        with questions:
            st.markdown("It looks convincing, but it cannot tell you:")
            for question, answer in STATIC_QUESTIONS:
                st.markdown(f"- **{question}**  \n  {answer}")


def _goals() -> None:
    st.subheader("What we designed for")
    for column, (goal, detail) in zip(st.columns(len(DESIGN_GOALS)), DESIGN_GOALS):
        with column.container(border=True):
            st.markdown(f"**{goal}**")
            st.caption(detail)


def _clip_ideas() -> None:
    st.subheader("How CLIP works")
    st.graphviz_chart(PIPELINE_DOT, width="stretch")
    left, right = st.columns(2, gap="large")
    half = (len(CLIP_IDEAS) + 1) // 2
    for column, ideas in ((left, CLIP_IDEAS[:half]), (right, CLIP_IDEAS[half:])):
        with column:
            for name, text in ideas:
                st.markdown(f"**{name}.** {text}")


def _two_maps(config: AppConfig, samples: SampleSet) -> None:
    st.subheader("Two kinds of map, and how to read the colours")
    sample = samples.by_id(DEFAULT_SAMPLE) or (samples.samples[0] if len(samples) else None)
    adapter = get_adapter(config) if sample else None
    analysis = analyse(adapter, load_path(str(sample.image_path))) if adapter else None
    if analysis is None:
        st.info("This live example needs the CLIP model and the bundled sample frames.")
        return
    name = st.segmented_control(
        "Try it: change the class and watch which map changes", ["liver", "gallbladder", "grasper"], default="liver",
        key="learn_class", required=True,
    )
    view = create_model_view(load_path(str(sample.image_path)).image)
    labels = sample.load_labels()
    attention = analysis.attention.weights
    index = SURGICAL_CLASSES.index(name)
    grid = relative_heat(analysis.raw_cams[index])
    left, right = st.columns(2, gap="large")
    with left:
        payload = explain.attention_hover(
            attention=attention, display=upsample_grid(attention / float(attention.max())), labels=labels,
            truth_state="shown",
        )
        st.plotly_chart(
            figures.image_figure(
                view, payload, colorscale="Turbo", opacity=0.45, show_grid=True,
                scale_ticks=figures.attention_ticks(attention), scale_title="share of all attention on a cell (even split = 2.0%)",
                highlight_cell=explain.hottest_cell(attention), height=380,
            ),
            key="learn_attention", config=figures.PLOT_CONFIG,
        )
        st.markdown(MAP_NOTES["attention"])
    with right:
        payload = explain.gradcam_hover(
            display=upsample_grid(grid), grid_relative=grid, grid_raw=analysis.raw_cams[index], attention=attention,
            labels=labels, truth_state="shown", target=name, scale_note="this map's own peak",
        )
        st.plotly_chart(
            figures.image_figure(
                view, payload, colorscale="Turbo", opacity=0.45, show_grid=True,
                scale_title=f"support for “{name}”: 0 = none, 1 = strongest in this map",
                highlight_cell=explain.hottest_cell(analysis.raw_cams[index]), height=380,
            ),
            key="learn_gradcam", config=figures.PLOT_CONFIG,
        )
        st.markdown(MAP_NOTES["gradcam"])
    st.caption("Hover either map for the numbers. The white grid is the real 7×7 resolution; the outline marks the hottest cell.")
    for line in COLOR_READING:
        st.markdown(f"- {line}")
    dev_panel(
        "the two maps",
        functions=[compute_attention_pool, compute_gradcam_multi, relative_heat, explain.gradcam_hover, figures.image_figure],
    )


def _quiz() -> None:
    with st.expander("Check yourself: four quick questions"):
        with st.form("quiz"):
            for number, item in enumerate(QUIZ, start=1):
                st.radio(f"**{number}.** {item['question']}  *({item['level']})*", item["options"], index=None,
                         key=f"quiz_{number}")
            submitted = st.form_submit_button("Check my answers", type="primary")
        if submitted:
            answers = [st.session_state.get(f"quiz_{number}") for number in range(1, len(QUIZ) + 1)]
            st.session_state["quiz_last"] = [answer == item["options"][item["answer"]] for answer, item in zip(answers, QUIZ)]
        if st.session_state.get("quiz_last"):
            correct = st.session_state["quiz_last"]
            st.markdown(f"**{sum(correct)} of {len(QUIZ)} correct.**")
            for number, (item, right) in enumerate(zip(QUIZ, correct), start=1):
                detail = "" if right else f" Correct answer: *{item['options'][item['answer']]}*."
                st.markdown(f"{'✅' if right else '❌'} **{number}.** {item['why']}{detail}")


def render(config: AppConfig, samples: SampleSet) -> None:
    page_strip("learn")
    _task_and_static()
    _goals()
    _clip_ideas()
    _two_maps(config, samples)
    _quiz()
    with st.expander("The 11 structures and instruments this site looks for"):
        st.markdown(
            "| Name | What it is |\n|---|---|\n" + "\n".join(f"| **{name}** | {text} |" for name, text in CLASS_GLOSSARY.items())
        )
    with st.expander("Sources"):
        for source in SOURCES:
            st.markdown(f"- {source}")
    st.button("Next: use the tool in Level 2 →", type="primary", on_click=go_to, args=("explore",))
