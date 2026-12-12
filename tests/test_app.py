from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "model_cache"
# Either the legacy OpenAI RN50.pt or the Hugging Face download that the app makes on first start.
HAS_WEIGHTS = (CACHE / "RN50.pt").is_file() or any(
    item.is_file() and item.stat().st_size > 100_000_000 for item in CACHE.rglob("*")
)
HAS_SAMPLES = (ROOT / "assets" / "samples" / "manifest.json").is_file()
needs_model = pytest.mark.skipif(
    not (HAS_WEIGHTS and HAS_SAMPLES), reason="needs the cached RN50 weights and the bundled sample frames"
)


def launch(**params) -> AppTest:
    """Open the site. A plain visit lands on the opening screen, so press Start to reach page 1."""
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    for key, value in params.items():
        app.query_params[key] = value
    app.run()
    if not params:
        next(item for item in app.button if item.label == "Start").click().run()
    return app


def metric(app: AppTest, label: str) -> str:
    return next(item.value for item in app.metric if item.label == label)


def test_opening_screen_shows_project_and_team() -> None:
    from surgclip_explorer.ui.content import PROJECT_NAME, PROJECT_SUBTITLE, TEAM

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not app.exception and not app.error
    assert app.session_state["started"] is False
    opening = app.markdown[-1].value
    assert all(text in opening for text in (PROJECT_NAME, PROJECT_SUBTITLE, *TEAM))
    assert [item.label for item in app.button] == ["Start"]
    assert not app.title and not app.subheader


@needs_model
def test_start_opens_level_one() -> None:
    app = launch()
    assert not app.exception and not app.error
    assert app.title[0].value == "SurgCLIP Explorer"
    assert app.session_state["level"] == "learn"
    headings = [block.value for block in app.subheader]
    assert "The task" in headings and "What we designed for" in headings and "How CLIP works" in headings
    assert any("Remember & Understand" in block.value for block in app.markdown)


@needs_model
def test_quiz_marks_answers() -> None:
    from surgclip_explorer.ui.content import QUIZ

    app = launch()
    for number, item in enumerate(QUIZ, start=1):
        app.radio(key=f"quiz_{number}").set_value(item["options"][item["answer"]])
    next(item for item in app.button if item.label == "Check my answers").click().run()
    assert not app.exception
    assert app.session_state["quiz_last"] == [True] * len(QUIZ)


@needs_model
def test_explore_shows_ranking_map_and_ground_truth() -> None:
    app = launch(level="explore")
    assert not app.exception and not app.error
    assert [block.value for block in app.subheader] == ["What CLIP ranks highest", "Where the evidence is"]
    assert any("CLIP's top 9 contains" in block.value for block in app.markdown)
    app.selectbox(key="target_class").select("liver ligament").run()
    assert any("not in this frame" in block.value for block in app.markdown)
    app.toggle(key="show_truth").set_value(False).run()
    assert not app.exception
    assert not any("CLIP's top" in block.value for block in app.markdown)


@needs_model
def test_deep_links_set_up_a_demo_state() -> None:
    app = launch(level="explore", map="attention", **{"class": "grasper"}, dev="1", sample="sample_11")
    assert not app.exception
    assert app.session_state["target_class"] == "grasper"
    assert app.session_state["map_kind"] == "Attention"
    assert app.session_state["sample_id"] == "sample_11"
    assert any("same whichever class" in block.value for block in app.markdown)


@needs_model
def test_experiment_updates_when_the_prompts_change() -> None:
    app = launch(level="experiment")
    assert not app.exception and not app.error
    assert any("this is the baseline" in block.value for block in app.info)
    assert metric(app, "Ranking quality") == "0.44"
    app.selectbox(key="v_preset").select("Descriptive wordings").run()
    assert not app.exception
    assert metric(app, "Ranking quality") == "0.50"
    assert metric(app, "Frames better / worse") == "17 / 7"
    app.checkbox(key="v_centre").check().run()
    assert metric(app, "Ranking quality") == "0.67"
    app.text_area(key="v_conclusion").set_value("Wording plus offset removal helped on most frames.").run()
    next(item for item in app.button if item.label == "Save to my log").click().run()
    assert len(app.session_state["runs"]) == 1


@needs_model
def test_experiment_reports_invalid_prompts() -> None:
    app = launch(level="experiment")
    app.text_area(key="v_templates").set_value("a picture with no placeholder").run()
    assert not app.exception
    assert any("placeholder" in block.value for block in app.error)


@needs_model
def test_how_it_is_built_measures_speed_and_states_the_finding() -> None:
    app = launch(level="built")
    assert not app.exception and not app.error
    assert app.session_state["latency"]["frame_ms"] > 0
    assert metric(app, "Default prompts") == "0.44" and metric(app, "Offsets removed") == "0.58"
    assert any("worse than chance" in block.value for block in app.markdown)
