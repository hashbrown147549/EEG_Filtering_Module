"""Headless tests of the Streamlit page (sidebar groups, preset buttons and the line colour palette)."""

import json
import os

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from modules.filtering.plots import PALETTES  # noqa: E402

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


def _app():
    return AppTest.from_file(APP, default_timeout=120).run()


def _buttons(at, label):
    return [s for s in at.sidebar.get("segmented_control") if s.label == label][0]


def _line_colors(at):
    """Line colours of the first plotly chart (time-domain plot)."""
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    return [tr["line"]["color"] for tr in spec["data"]]


def test_page_loads_and_sidebar_is_grouped_into_tabs():
    at = _app()
    assert not at.exception
    assert [t.label for t in at.sidebar.tabs] == ["Data", "Filter", "View", "Colours"]


def test_default_palette_colours_the_time_plot():
    at = _app()
    assert _line_colors(at) == [PALETTES["Default"]["raw"], PALETTES["Default"]["filt"]]


@pytest.mark.parametrize("name", [n for n in PALETTES if n != "Default"])
def test_choosing_a_palette_recolours_the_lines(name):
    at = _app()
    _buttons(at, "Line colours").set_value(name).run()
    assert not at.exception
    assert _line_colors(at) == [PALETTES[name]["raw"], PALETTES[name]["filt"]]


def test_custom_palette_starts_from_active_palette_and_accepts_new_colours():
    at = _app()
    _buttons(at, "Line colours").set_value("Ocean").run()
    _buttons(at, "Line colours").set_value("Custom").run()
    pickers = {p.label: p for p in at.sidebar.get("color_picker")}
    assert pickers["Filtered"].value.lower() == PALETTES["Ocean"]["filt"]
    pickers["Raw"].set_value("#123456").run()
    pickers = {p.label: p for p in at.sidebar.get("color_picker")}
    pickers["Filtered"].set_value("#abcdef").run()
    assert not at.exception
    assert _line_colors(at) == ["#123456", "#abcdef"]


def test_preset_moves_the_buttons_and_sliders():
    at = _app()
    preset = [s for s in at.sidebar.selectbox if s.label == "Start from a preset"][0]
    preset.select("Online BCI, causal (4-30 Hz)").run()
    assert not at.exception
    assert _buttons(at, "Phase").value is False  # causal
    assert at.session_state["flt_order"] == 2
    assert at.session_state["flt_low"] == 4.0


def test_family_buttons_show_only_the_relevant_extra_slider():
    at = _app()
    labels = lambda: {s.label for s in at.sidebar.slider}
    assert "FIR taps" not in labels()
    _buttons(at, "Filter family").set_value("FIR (Hamming)").run()
    assert not at.exception and "FIR taps" in labels()
    _buttons(at, "Filter family").set_value("Chebyshev I").run()
    assert not at.exception and "Ripple (dB)" in labels() and "FIR taps" not in labels()


def _slider(at, label):
    return [s for s in at.sidebar.slider if s.label == label][0]


def _channel_names(at):
    return [s for s in at.sidebar.selectbox if s.label == "Channel"][0].options


@pytest.mark.parametrize("n", [1, 4, 8, 16, 31])
def test_number_of_channels_can_be_chosen(n):
    at = _app()
    assert len(_channel_names(at)) == 32  # default: full layout
    _slider(at, "Number of channels").set_value(n).run()
    assert not at.exception
    assert len(_channel_names(at)) == n


def test_channel_count_works_with_the_scalp_map_and_all_channels_tabs():
    at = _app()
    for n in (3, 5, 12):
        _slider(at, "Number of channels").set_value(n).run()
        assert not at.exception, n
