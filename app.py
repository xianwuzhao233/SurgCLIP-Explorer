from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st

from surgclip_explorer.config import load_config
from surgclip_explorer.ui import built, experiment, explore, intro, learn
from surgclip_explorer.ui.common import get_samples, init_state
from surgclip_explorer.ui.content import PAGE_META, PAGES, PROJECT_NAME

st.set_page_config(page_title=PROJECT_NAME, page_icon="🔬", layout="wide", initial_sidebar_state="collapsed")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.7rem; padding-bottom: 2rem; max-width: 1350px;}
    [data-testid="stMetric"] {background:#F7FAFB; border:1px solid #E1EAED; padding:0.65rem; border-radius:0.45rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

CONFIG = load_config()
RENDERERS = {"learn": learn, "explore": explore, "experiment": experiment, "built": built}

init_state()
if not st.session_state["started"]:
    intro.render()
    st.stop()
samples = get_samples()

title, developer = st.columns([4, 1], vertical_alignment="bottom")
title.title(PROJECT_NAME)
developer.toggle(
    "Developer view", key="dev_view",
    help="Show the source code and live numbers under every figure.",
)
st.caption("See how a vision-language model reads a surgical scene, and test it yourself. Zero-shot CLIP, for learning only: not a clinical tool.")
page = st.segmented_control(
    "Page", list(PAGES), key="level", required=True, format_func=lambda name: PAGE_META[name]["label"],
    label_visibility="collapsed",
)

RENDERERS[page].render(CONFIG, samples)

if len(samples):
    st.caption(f"Sample frames: {samples.citation}")
