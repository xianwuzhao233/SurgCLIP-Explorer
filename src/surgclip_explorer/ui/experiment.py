"""Level 3 · Experiment: change the prompts on the left, read the verdict on the right."""
from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from .. import evaluation, figures
from ..classifiers import MAX_PROMPT_CHARS, PromptSet, TextBank, ZeroShotCLIPAdapter
from ..config import PROMPT_TEMPLATES, SURGICAL_CLASSES, AppConfig
from ..samples import SampleSet
from .common import dev_panel, get_adapter, get_bank, page_strip
from .content import DESCRIPTIVE_WORDINGS

PRESETS = {
    "Default prompts (the baseline)": (PROMPT_TEMPLATES, SURGICAL_CLASSES),
    "Bare class name": (["{}"], SURGICAL_CLASSES),
    "A generic photo prompt": (["a photo of {}"], SURGICAL_CLASSES),
    "Descriptive wordings": (PROMPT_TEMPLATES, DESCRIPTIVE_WORDINGS),
}
PRESET_SLUGS = {"default": "Default prompts (the baseline)", "bare": "Bare class name",
                "photo": "A generic photo prompt", "descriptive": "Descriptive wordings"}


def _apply_preset(name: str) -> None:
    templates, wordings = PRESETS[name]
    st.session_state["v_templates"] = "\n".join(templates)
    for index, wording in enumerate(wordings):
        st.session_state[f"v_word_{index}"] = wording


def _on_preset() -> None:
    _apply_preset(st.session_state["v_preset"])


def _ensure_defaults() -> None:
    requested = PRESET_SLUGS.get(st.session_state.pop("preset_on_load", None) or "")
    if requested:
        st.session_state["v_preset"] = requested
        _apply_preset(requested)
    elif "v_templates" not in st.session_state:
        st.session_state["v_preset"] = "Default prompts (the baseline)"
        _apply_preset("Default prompts (the baseline)")
    st.session_state.setdefault("v_centre", False)


def current_variant() -> tuple[PromptSet, bool]:
    state = st.session_state
    templates = tuple(line.strip() for line in state.get("v_templates", "").splitlines() if line.strip())
    wordings = tuple(str(state.get(f"v_word_{index}", "")).strip() for index in range(len(SURGICAL_CLASSES)))
    return PromptSet(state.get("v_preset", "My prompts"), templates, wordings), bool(state.get("v_centre"))


@st.cache_resource(show_spinner="Embedding the 24 benchmark frames (done once)…")
def benchmark_embeddings(_adapter: ZeroShotCLIPAdapter, identity: str, paths: tuple[str, ...]) -> np.ndarray:
    return np.stack([_adapter.embed_image(Image.open(path).convert("RGB")).cpu().numpy() for path in paths])


def benchmark_scores(embeddings: np.ndarray, bank: TextBank, centre: bool) -> np.ndarray:
    """Scores of every benchmark frame; optionally with each class's average subtracted."""
    scores = embeddings @ bank.class_embeddings.cpu().numpy().T
    return scores - scores.mean(axis=0) if centre else scores


def verdict(comparison: evaluation.Comparison) -> str:
    """How much to trust the frame-by-frame difference, in plain words."""
    if comparison.wins + comparison.losses == 0:
        return "no frame changed"
    if comparison.p_value < 0.05:
        return "unlikely to be luck"
    if comparison.p_value < 0.2:
        return "suggestive, but not conclusive"
    return "well within noise"


def _save_run(summary: dict) -> None:
    conclusion = (st.session_state.get("v_conclusion") or "").strip()
    if not conclusion:
        st.session_state["save_notice"] = "Write a sentence first."
        return
    st.session_state["runs"].append({**summary, "conclusion": conclusion, "saved": datetime.now().isoformat(timespec="seconds")})
    st.session_state["save_notice"] = "Saved."


def _prompts_panel() -> None:
    st.subheader("Your prompts")
    st.selectbox(
        "Start from", list(PRESETS), key="v_preset", on_change=_on_preset,
        help="Pick a starting point, then edit anything below. The result on the right updates by itself.",
    )
    st.text_area(
        "Sentence templates, one per line. `{}` stands for the class.", key="v_templates", height=150,
        help="Several lines are averaged per class. Press Ctrl+Enter (⌘+Enter) or click outside the box to apply.",
    )
    with st.expander("Edit how each class is worded"):
        st.caption("The 11 classes and their ground truth stay fixed. You only change the words CLIP reads.")
        columns = st.columns(2)
        for index, name in enumerate(SURGICAL_CLASSES):
            columns[index % 2].text_input(name, key=f"v_word_{index}", max_chars=MAX_PROMPT_CHARS)
    st.checkbox(
        "Remove each class's fixed offset", key="v_centre",
        help="Some prompts score high on every frame. This subtracts each class's average score over the 24 frames. "
             "It uses no labels and no training.",
    )


def _result_panel(samples: SampleSet, baseline, result, comparison, variant: PromptSet, centre: bool, is_baseline: bool) -> None:
    st.subheader("How they score on 24 labelled frames")
    if is_baseline:
        st.info("These are the default prompts, so this is the baseline. Pick another starting point or edit the prompts.")

    def tone(delta: float) -> dict:
        changed = abs(delta) >= 0.005
        return {"delta_color": "normal" if changed else "off", "delta_arrow": "auto" if changed else "off"}

    tiles = st.columns(3)
    tiles[0].metric(
        "Ranking quality", f"{result.mean_ap:.2f}", delta=f"{comparison.delta_ap:+.2f} vs default", **tone(comparison.delta_ap),
        help="Mean average precision: 1.00 means every present structure outranks every absent one, on every frame.",
    )
    tiles[0].caption(f"Default {baseline.mean_ap:.2f} · random ranking {result.chance_ap:.2f}")
    tiles[1].metric(
        "Top pick is really there", f"{result.top1_rate:.0%}", delta=f"{100 * comparison.delta_top1:+.0f} points vs default",
        **tone(comparison.delta_top1), help="How often the highest-ranked class is actually in the frame.",
    )
    tiles[1].caption(f"Default {baseline.top1_rate:.0%} · random pick {result.chance_top1:.0%}")
    tiles[2].metric(
        "Frames better / worse", f"{comparison.wins} / {comparison.losses}",
        help="Frame by frame against the default prompts, with a sign test to judge whether the split could be luck.",
    )
    tiles[2].caption(f"Could it be luck? **{verdict(comparison)}**")

    side = "above" if result.mean_ap > result.chance_ap else "below"
    st.markdown(
        f"Your prompts rank the structures **{side} chance** ({result.mean_ap:.2f} against {result.chance_ap:.2f} for a "
        f"random ranking)."
        + ("" if is_baseline else f" Compared with the default prompts, the difference is **{verdict(comparison)}**.")
    )

    with st.expander("Details: per class and per frame"):
        st.plotly_chart(
            figures.dumbbell_figure(SURGICAL_CLASSES, list(baseline.class_auc), list(result.class_auc)),
            key="v_dumbbell", config=figures.PLOT_CONFIG,
        )
        st.caption(
            "For each class: does it score higher on frames where it is really present? Light dot = default prompts, "
            "dark diamond = yours. Liver is in every frame, so it has no score."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "frame": [sample.title for sample in samples.samples],
                    "structures present": result.presence.sum(axis=1),
                    "default": np.round(baseline.frame_ap, 2),
                    "yours": np.round(result.frame_ap, 2),
                    "change": np.round(result.frame_ap - baseline.frame_ap, 2),
                }
            ).sort_values("change"),
            hide_index=True, width="stretch", height=260,
            column_config={"change": st.column_config.NumberColumn(format="%+.2f")},
        )

    summary = {
        "prompts": variant.to_dict(),
        "offset_removed": centre,
        "ranking_quality": round(result.mean_ap, 4),
        "default_ranking_quality": round(baseline.mean_ap, 4),
        "random_ranking_quality": round(result.chance_ap, 4),
        "top_pick_present": round(result.top1_rate, 4),
        "frames_better_worse_same": [comparison.wins, comparison.losses, comparison.ties],
        "sign_test_p": round(comparison.p_value, 4),
    }
    st.text_area(
        "Your conclusion: did the change help, and how sure are you?", key="v_conclusion", height=80,
        placeholder="e.g. Describing colour and shape helped on most frames, but 24 frames is too few to be sure.",
    )
    save, download = st.columns([1, 1.4])
    save.button("Save to my log", on_click=_save_run, args=(summary,), width="stretch")
    if st.session_state.get("save_notice"):
        save.caption(st.session_state.pop("save_notice"))
    if st.session_state["runs"]:
        download.download_button(
            f"Download my log ({len(st.session_state['runs'])} saved)", json.dumps(st.session_state["runs"], indent=2),
            "surgclip_experiments.json", "application/json", width="stretch",
        )


def render(config: AppConfig, samples: SampleSet) -> None:
    page_strip("experiment")
    adapter = get_adapter(config)
    if adapter is None:
        return
    if len(samples) == 0:
        st.info("This level needs the bundled sample frames, which are not present in this copy.")
        return
    _ensure_defaults()
    left, right = st.columns([1.0, 1.25], gap="large")
    with left:
        _prompts_panel()
        variant, centre = current_variant()
        problems = variant.problems()
        for problem in problems:
            st.error(problem)
    if problems:
        return
    try:
        bank = get_bank(adapter, variant)
    except Exception as exc:
        left.error(f"The prompts could not be encoded: {exc}")
        return
    embeddings = benchmark_embeddings(adapter, adapter.identity, tuple(str(sample.image_path) for sample in samples.samples))
    presence = np.stack([sample.present_mask for sample in samples.samples])
    baseline = evaluation.evaluate_scores(benchmark_scores(embeddings, adapter.default_bank, False), presence)
    result = evaluation.evaluate_scores(benchmark_scores(embeddings, bank, centre), presence)
    comparison = evaluation.compare(baseline, result)
    is_baseline = variant.key == adapter.default_bank.prompt_set.key and not centre
    with left:
        st.caption(
            f"{len(variant.templates)} template(s) × 11 classes = {len(variant.templates) * 11} sentences. "
            f"Gallbladder, for example, becomes “{variant.prompts_for(SURGICAL_CLASSES.index('gallbladder'))[0]}”."
        )
    with right:
        _result_panel(samples, baseline, result, comparison, variant, centre, is_baseline)

    def live_data() -> None:
        st.json(variant.to_dict(), expanded=False)
        st.dataframe(
            pd.DataFrame(np.round(result.scores, 4), columns=SURGICAL_CLASSES, index=[s.title for s in samples.samples]),
            width="stretch",
        )

    dev_panel(
        "prompts, benchmark and metrics",
        functions=[ZeroShotCLIPAdapter.encode_prompt_set, benchmark_scores, evaluation.evaluate_scores,
                   evaluation.average_precision, evaluation.chance_average_precision, evaluation.sign_test_p],
        data=live_data,
    )
