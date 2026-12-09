import numpy as np

from surgclip_explorer import explain, figures
from PIL import Image


def _grid() -> np.ndarray:
    grid = np.linspace(-0.002, 0.004, 49, dtype=np.float32).reshape(7, 7)
    return grid


def test_heat_bands_cover_the_scale() -> None:
    assert explain.heat_band(0.9)[0] == "Strong support"
    assert explain.heat_band(0.5)[0] == "Moderate support"
    assert explain.heat_band(0.2)[0] == "Weak support"
    assert explain.heat_band(0.0)[0] == "Little or no support"


def test_rank_grid_and_hottest_cell() -> None:
    grid = _grid()
    assert explain.rank_grid(grid)[6, 6] == 1 and explain.rank_grid(grid)[0, 0] == 49
    assert explain.hottest_cell(grid) == (6, 6)
    assert explain.region_name(0, 0) == "upper left" and explain.region_name(3, 3) == "centre"


def test_gradcam_hover_carries_values_and_respects_hidden_truth() -> None:
    raw = _grid()
    relative = np.clip(raw, 0, None) / raw.max()
    display = np.repeat(np.repeat(relative, 32, axis=0), 32, axis=1)
    labels = np.full((224, 224), 1, dtype=np.uint8)
    attention = np.full((7, 7), 0.02, dtype=np.float32)
    kwargs = dict(display=display, grid_relative=relative, grid_raw=raw, attention=attention, labels=labels,
                  target="liver", scale_note="this map's own peak")
    hidden = explain.gradcam_hover(truth_state="hidden", **kwargs)
    shown = explain.gradcam_hover(truth_state="shown", **kwargs)
    assert hidden.z.shape == (56, 56) and len(hidden.customdata) == 56 and len(hidden.customdata[0]) == 56
    assert "hidden" in hidden.customdata[0][0][-1]
    assert shown.customdata[0][0][-1] == "liver"
    corner = shown.customdata[55][55]
    assert corner[0].startswith("Strong support") and corner[2:4] == [7, 7] and corner[6] == 1
    assert "negative" in shown.customdata[0][0][5]
    assert "Attention pool" in shown.template and "Ground truth" in shown.template


def test_image_figure_has_image_and_hover_layer() -> None:
    payload = explain.plain_hover(size=224, attention=None, labels=None, truth_state="unavailable")
    figure = figures.image_figure(Image.new("RGB", (224, 224)), payload, show_grid=True)
    assert [trace.type for trace in figure.data] == ["image", "heatmap"]
    assert figure.data[1].showscale is False
    assert len(figure.layout.shapes) == 12
    coloured = figures.image_figure(Image.new("RGB", (224, 224)), payload, colorscale="Turbo", opacity=0.4)
    assert coloured.data[1].showscale is True and coloured.data[1].opacity == 0.4
