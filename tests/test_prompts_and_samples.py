import numpy as np
import pytest

from surgclip_explorer.classifiers import PromptSet
from surgclip_explorer.config import PROMPT_TEMPLATES, SURGICAL_CLASSES
from surgclip_explorer.samples import IGNORE_LABEL, PRESENCE_THRESHOLD, load_sample_set


def test_default_prompt_set_is_valid_and_stable() -> None:
    default = PromptSet.default()
    assert default.problems() == []
    assert default.prompts_for(1) == [template.format("liver") for template in PROMPT_TEMPLATES]
    assert default.key == PromptSet("renamed", default.templates, default.wordings).key


def test_prompt_set_reports_problems() -> None:
    bad = PromptSet("bad", ("no placeholder", "{} twice {}"), tuple(SURGICAL_CLASSES[:-1]) + ("",))
    problems = " ".join(bad.problems())
    assert "placeholder" in problems and "empty" in problems
    assert PromptSet("none", (), tuple(SURGICAL_CLASSES)).problems()


def test_missing_sample_directory_is_empty(tmp_path) -> None:
    assert len(load_sample_set(tmp_path)) == 0


def test_bundled_samples_are_consistent() -> None:
    samples = load_sample_set()
    if len(samples) == 0:
        pytest.skip("sample frames are not bundled in this checkout")
    for sample in samples.samples:
        labels = sample.load_labels()
        assert labels.shape == (224, 224)
        assert set(np.unique(labels)) <= set(range(len(SURGICAL_CLASSES))) | {IGNORE_LABEL}
        for index, name in enumerate(SURGICAL_CLASSES):
            assert (float((labels == index).mean()) >= PRESENCE_THRESHOLD) == (name in sample.present)
