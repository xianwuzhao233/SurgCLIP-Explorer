"""Opening screen: the project name and the team, like the title slide of a talk."""
from __future__ import annotations

import streamlit as st

from .content import PROJECT_NAME, PROJECT_SUBTITLE, TEAM

STYLE = """
<style>
.intro {text-align: center; padding: 15vh 1rem 2.4rem 1rem;}
.intro-name {font-size: clamp(3rem, 6.5vw, 5.2rem); font-weight: 700; line-height: 1.1; color: #12262E; margin: 0;}
.intro-subtitle {font-size: clamp(1.25rem, 2.3vw, 1.9rem); font-weight: 600; line-height: 1.35; color: #1F4E5F; margin: 1rem 0 0 0;}
.intro-rule {width: 5rem; height: 3px; background: #1F4E5F; border-radius: 2px; margin: 2.6rem auto 2rem auto;}
.intro-team {font-size: clamp(1.15rem, 1.9vw, 1.6rem); line-height: 1.5; color: #31333F; margin: 0;}
.intro-team span {display: inline-block; margin: 0 1.1rem;}
</style>
"""


def _start() -> None:
    st.session_state["started"] = True


def render() -> None:
    names = "".join(f"<span>{name}</span>" for name in TEAM)
    st.markdown(
        f'{STYLE}<div class="intro"><div class="intro-name">{PROJECT_NAME}</div>'
        f'<div class="intro-subtitle">{PROJECT_SUBTITLE}</div><div class="intro-rule"></div>'
        f'<div class="intro-team">{names}</div></div>',
        unsafe_allow_html=True,
    )
    _, middle, _ = st.columns([3, 1, 3])
    middle.button("Start", type="primary", width="stretch", on_click=_start)
