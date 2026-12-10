"""State, caching and the few widgets shared by the pages."""
from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import streamlit as st
from PIL import Image

from ..attention import AttentionPoolResult
from ..classifiers import PromptSet, TextBank, ZeroShotCLIPAdapter
from ..config import SURGICAL_CLASSES, AppConfig
from ..data_loader import LoadedImage, load_image_bytes, load_image_path
from ..samples import Sample, SampleSet, load_sample_set
from .content import PAGE_META, PAGES

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SAMPLE = "sample_05"
DEFAULT_CLASS = "liver"
MAP_GRADCAM, MAP_ATTENTION = "Grad-CAM", "Attention"
START_LINK_KEYS = ("level", "sample", "class", "map", "preset", "dev")

# Widget keys whose values must survive a visit to a page that does not render them.
PERSISTENT_KEYS = (
    "sample_id", "target_class", "dev_view", "show_truth", "map_kind", "map_opacity", "map_palette", "map_grid",
    "v_preset", "v_templates", "v_centre", "v_conclusion",
    *(f"v_word_{index}" for index in range(len(SURGICAL_CLASSES))),
)


def init_state() -> None:
    """Seed defaults once, honour deep links, and keep widget values across pages."""
    state = st.session_state
    if "initialised" not in state:
        params = st.query_params
        state["level"] = params.get("level") if params.get("level") in PAGES else "learn"
        # The opening screen shows on a plain visit; a start link goes straight to its page.
        state["started"] = any(key in params for key in START_LINK_KEYS)
        state["dev_view"] = params.get("dev") in ("1", "true")
        state["sample_id"] = params.get("sample", DEFAULT_SAMPLE)
        state["target_class"] = params.get("class") if params.get("class") in SURGICAL_CLASSES else DEFAULT_CLASS
        state["map_kind"] = MAP_ATTENTION if params.get("map") == "attention" else MAP_GRADCAM
        state["preset_on_load"] = params.get("preset")
        state["show_truth"] = True
        state["map_opacity"] = 0.5
        state["map_palette"] = "Classic heat (blue → red)"
        state["map_grid"] = False
        state["analysis_cache"] = {}
        state["bank_cache"] = {}
        state["runs"] = []
        state["initialised"] = True
    for key in PERSISTENT_KEYS:
        if key in state:
            state[key] = state[key]


def go_to(page: str) -> None:
    st.session_state["level"] = page


def page_strip(page: str) -> None:
    st.markdown(PAGE_META[page]["strip"])


@st.cache_resource(show_spinner="Loading CLIP (first visit only)…")
def _load_adapter(model_name: str, pretrained: str, device: str, cache_dir: str) -> ZeroShotCLIPAdapter:
    return ZeroShotCLIPAdapter(model_name, pretrained, device, Path(cache_dir))


def get_adapter(config: AppConfig) -> ZeroShotCLIPAdapter | None:
    try:
        return _load_adapter(config.model_name, config.pretrained, config.device, str(config.model_cache_dir))
    except Exception as exc:  # shown to the user; the page stays usable
        st.error(f"Could not load CLIP RN50: {exc}")
        return None


@st.cache_resource(show_spinner=False)
def get_samples() -> SampleSet:
    return load_sample_set()


@st.cache_data(show_spinner=False)
def load_path(path: str) -> LoadedImage:
    return load_image_path(Path(path))


def get_bank(adapter: ZeroShotCLIPAdapter, prompt_set: PromptSet) -> TextBank:
    cache = st.session_state["bank_cache"]
    if prompt_set.key not in cache:
        if len(cache) > 24:
            cache.pop(next(iter(cache)))
        with st.spinner("Encoding your prompts…"):
            cache[prompt_set.key] = adapter.encode_prompt_set(prompt_set)
    return cache[prompt_set.key]


@dataclass(frozen=True)
class Analysis:
    """Everything computed for one image. Detached arrays only."""

    scores: np.ndarray  # (classes,) cosine similarities
    ranking: tuple[int, ...]
    raw_cams: np.ndarray  # (classes, 7, 7) signed Grad-CAM
    attention: AttentionPoolResult
    activation_shape: tuple[int, ...]
    embedding_dim: int
    timings_ms: dict[str, float]
    cached: bool = False


def compute_analysis(adapter: ZeroShotCLIPAdapter, image: Image.Image, bank: TextBank) -> Analysis:
    """Scores, Grad-CAM for all classes, and attention for one image."""
    start = time.perf_counter()
    embedding = adapter.embed_image(image)
    scores = (bank.class_embeddings @ embedding).cpu().numpy().astype(np.float32)
    scored = time.perf_counter()
    cams = adapter.gradcam_multi(image, bank.class_embeddings)
    cammed = time.perf_counter()
    attention = adapter.attention_pool(image)
    done = time.perf_counter()
    return Analysis(
        scores=scores,
        ranking=tuple(np.argsort(-scores).tolist()),
        raw_cams=cams.raw_cams,
        attention=attention,
        activation_shape=cams.activation_shape,
        embedding_dim=int(embedding.shape[-1]),
        timings_ms={
            "image embedding + scores": (scored - start) * 1000.0,
            "Grad-CAM, all classes": (cammed - scored) * 1000.0,
            "attention read-out": (done - cammed) * 1000.0,
        },
    )


def analyse(adapter: ZeroShotCLIPAdapter, loaded: LoadedImage) -> Analysis | None:
    """Analyse an image with the default prompts, once per image per session."""
    cache = st.session_state["analysis_cache"]
    key = (loaded.content_hash, adapter.identity)
    if key in cache:
        return Analysis(**{**cache[key].__dict__, "cached": True})
    try:
        with st.spinner("Running CLIP on this frame…"):
            result = compute_analysis(adapter, loaded.image, adapter.default_bank)
    except Exception as exc:
        st.error(f"Analysis failed for this image: {exc}")
        return None
    if len(cache) > 40:
        cache.pop(next(iter(cache)))
    cache[key] = result
    return result


def _step_sample(samples: SampleSet, delta: int) -> None:
    ids = [sample.sample_id for sample in samples.samples]
    current = st.session_state.get("sample_id", ids[0])
    index = ids.index(current) if current in ids else 0
    st.session_state["sample_id"] = ids[(index + delta) % len(ids)]


def pick_image(samples: SampleSet) -> tuple[LoadedImage | None, Sample | None]:
    """One row: step through the sample frames, or use your own image."""
    previous, select, following, upload, truth = st.columns([0.5, 2.6, 0.5, 1.8, 1.8], vertical_alignment="bottom")
    with upload.popover("Use your own image", width="stretch"):
        uploaded = st.file_uploader("PNG or JPEG", type=["png", "jpg", "jpeg"], key="upload")
        st.caption(
            "Processed in memory on the server and not saved. Do not upload images that could identify a patient. "
            "There is no ground truth for your own images."
        )
    custom = None
    if uploaded is not None:
        try:
            custom = load_image_bytes(uploaded.getvalue(), uploaded.name)
        except ValueError as exc:
            st.error(str(exc))
    ids = [sample.sample_id for sample in samples.samples]
    if ids and st.session_state.get("sample_id") not in ids:
        st.session_state["sample_id"] = DEFAULT_SAMPLE if DEFAULT_SAMPLE in ids else ids[0]
    previous.button("◀", on_click=_step_sample, args=(samples, -1), help="Previous frame", width="stretch",
                    disabled=custom is not None or not ids)
    following.button("▶", on_click=_step_sample, args=(samples, 1), help="Next frame", width="stretch",
                     disabled=custom is not None or not ids)
    if ids:
        select.selectbox(
            "Frame", ids, key="sample_id", format_func=lambda value: samples.by_id(value).title,
            disabled=custom is not None, label_visibility="collapsed",
        )
    truth.toggle(
        "Show ground truth", key="show_truth", disabled=custom is not None,
        help="Marks each class ✓ or ✗ and names the true structure when you hover a map.",
    )
    if custom is not None:
        st.caption(f"Using your image **{custom.name}**. Remove it under “Use your own image” to return to the samples.")
        return custom, None
    if not ids:
        st.info("No sample frames are bundled in this copy. Use your own image.")
        return None, None
    sample = samples.by_id(st.session_state["sample_id"])
    return load_path(str(sample.image_path)), sample


def _source_location(function: Callable) -> str:
    try:
        path = Path(inspect.getsourcefile(function) or "").resolve().relative_to(PROJECT_ROOT)
        return f"{path.as_posix()}:{inspect.getsourcelines(function)[1]}"
    except (OSError, TypeError, ValueError):
        return function.__module__


def dev_panel(
    title: str,
    *,
    functions: Iterable[Callable] = (),
    data: Callable[[], None] | None = None,
    snippet: str | None = None,
) -> None:
    """Developer view: the real source, the live values, and a way to reproduce them."""
    if not st.session_state.get("dev_view"):
        return
    with st.expander(f"Developer view · {title}", icon=":material/code:"):
        names = ["Code"] + (["Live data"] if data else []) + (["Reproduce"] if snippet else [])
        tabs = st.tabs(names)
        with tabs[0]:
            st.caption("Read live from the running application, so it always matches what you see.")
            for function in functions:
                st.markdown(f"`{_source_location(function)}`")
                st.code(inspect.getsource(function), language="python", line_numbers=True)
        if data:
            with tabs[names.index("Live data")]:
                data()
        if snippet:
            with tabs[names.index("Reproduce")]:
                st.caption("Run from the project root to get the same numbers outside the app.")
                st.code(snippet.strip("\n"), language="python")


def reproduce_snippet(loaded: LoadedImage, sample: Sample | None, class_name: str) -> str:
    path = f"assets/samples/{sample.image_path.name}" if sample else f"path/to/{loaded.name}"
    return f'''
import sys; sys.path.insert(0, "src")
from PIL import Image
from surgclip_explorer.classifiers import ZeroShotCLIPAdapter
from surgclip_explorer.config import SURGICAL_CLASSES, load_config
from surgclip_explorer.gradcam import relative_heat

config = load_config()
adapter = ZeroShotCLIPAdapter(config.model_name, config.pretrained, config.device, config.model_cache_dir)
image = Image.open("{path}").convert("RGB")

prediction = adapter.predict(image)                      # 11 cosine similarities
for name, score in prediction.topk(3):
    print(f"{{name:24s}} {{score:.4f}}")

index = SURGICAL_CLASSES.index("{class_name}")
cams = adapter.gradcam_multi(image, adapter.text_embeddings)   # signed 7x7 grid per class
print(relative_heat(cams.raw_cams[index]).round(2))       # fraction of this map's peak
print(adapter.attention_pool(image).weights.round(3))     # class-agnostic attention, sums to ~1
'''
