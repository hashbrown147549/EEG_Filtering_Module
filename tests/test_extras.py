"""Tests for the scalp map, all-channel viewer, presets and clean-up challenge."""

import numpy as np
import pytest

from modules.filtering.analysis import (
    SCENARIOS,
    channel_metric,
    detect_line_freq,
    group_delay_ms,
    region_of,
    score_challenge,
    verdict,
)
from modules.filtering.data import MONTAGE_32, generate_synthetic, known_positions
from modules.filtering.presets import CUSTOM, PRESETS, preset_matches, preset_values
from modules.filtering.processing import FilterParams, apply_filter, compute_psd, frequency_response

REC = generate_synthetic()
FS = REC.fs


def _score(scenario, channel="Oz", **kw):
    params = FilterParams(**kw)
    x = REC.data[REC.ch_names.index(channel)]
    return score_challenge(scenario, x, apply_filter(x, params, FS), FS, params, 50.0)


# ------------------------------------------------------------------ analysis
def test_detect_line_freq():
    assert detect_line_freq(REC.data, FS) == 50.0
    assert detect_line_freq(generate_synthetic(line_freq=60).data, FS) == 60.0
    assert detect_line_freq(generate_synthetic(noise_level=0).data, FS) is None


def test_known_positions_handles_aliases_and_unknown_names():
    coords, idx = known_positions(["Fz", "T3", "Banana", "oz"])
    assert list(idx) == [0, 1, 3]
    assert tuple(coords[1]) == MONTAGE_32["T7"]
    assert known_positions(["Ch1", "Ch2"])[1].size == 0


def test_alpha_is_posterior_and_peak_is_frontal():
    alpha = dict(zip(REC.ch_names, channel_metric("power", REC.data, FS)))
    peak = dict(zip(REC.ch_names, channel_metric("peak", REC.data, FS)))
    assert alpha["Oz"] > alpha["Fz"] > alpha["Fp1"] - 20 and alpha["Oz"] > alpha["Fp1"]
    assert peak["Fp1"] > peak["Oz"]


def test_filtering_lowers_hum_and_rms_everywhere():
    y = apply_filter(REC.data, FilterParams(), FS)
    assert np.all(channel_metric("hum", y, FS, 50.0) < channel_metric("hum", REC.data, FS, 50.0) - 15)
    assert np.all(channel_metric("rms", y, FS) < channel_metric("rms", REC.data, FS))


def test_region_of():
    assert [region_of(n) for n in ["Fp1", "F3", "FC5", "Cz", "T7", "CP1", "Pz", "PO3", "Oz", "Ch1"]] == [
        "Frontal", "Frontal", "Central", "Central", "Central", "Central", "Posterior", "Posterior", "Posterior", "Other"]


def test_group_delay():
    assert group_delay_ms(FilterParams(zero_phase=True), FS) == 0.0
    assert group_delay_ms(FilterParams(zero_phase=False), FS) > 0
    low = group_delay_ms(FilterParams(zero_phase=False, order=2), FS)
    high = group_delay_ms(FilterParams(zero_phase=False, order=8), FS)
    assert high > low  # sharper filters delay the signal more


# ------------------------------------------------------------------ challenge
def test_offline_score_rewards_a_good_filter():
    none = _score("Offline analysis", low_cut=0, high_cut=0, notch_on=False)["total"]
    good = _score("Offline analysis")["total"]
    assert good >= 90 > none and none <= 35


def test_offline_score_punishes_cutting_the_rhythms():
    narrow = _score("Offline analysis", low_cut=14, high_cut=16)["total"]
    assert narrow < _score("Offline analysis")["total"] - 20


def test_online_scenario_requires_a_causal_filter():
    zero = _score("Online BCI (real time)", low_cut=4, high_cut=30, order=2, zero_phase=True)
    causal = _score("Online BCI (real time)", low_cut=4, high_cut=30, order=2, zero_phase=False)
    pts = {i["key"]: i["points"] for i in zero["items"]}
    assert pts["causal"] == 0 and pts["delay"] == 0
    assert causal["total"] > zero["total"] and causal["total"] >= 90


def test_every_reference_preset_scores_excellent():
    for name, sc in SCENARIOS.items():
        vals = preset_values(sc["reference"], FS / 2, 50.0)
        kw = {k: v for k, v in vals.items() if k in FilterParams.__dataclass_fields__}
        assert _score(name, **kw)["total"] >= 90


def test_score_skips_unavailable_criteria():
    short = generate_synthetic(duration=2.0, noise_level=0, n_channels=4)
    p = FilterParams(zero_phase=False)
    x = short.data[0]
    res = score_challenge("Offline analysis", x, apply_filter(x, p, short.fs), short.fs, p, None)
    skipped = {i["key"] for i in res["items"] if i.get("skipped")}
    assert {"hum", "drift"} <= skipped and 0 <= res["total"] <= 100


def test_verdict_bands():
    assert [verdict(v) for v in (95, 80, 60, 10)] == ["Excellent", "Good", "Getting there", "Keep tuning"]


# ------------------------------------------------------------------ presets
def test_presets_are_valid_filters():
    for name, preset in PRESETS.items():
        if name == CUSTOM:
            continue
        vals = preset_values(name, FS / 2, 50.0)
        params = FilterParams(**{k: v for k, v in vals.items() if k in FilterParams.__dataclass_fields__})
        apply_filter(REC.data[0], params, FS)  # must not raise
        assert preset_matches(params, name, FS / 2) and preset["why"]


def test_preset_values_clamp_to_low_sampling_rates():
    vals = preset_values("Motor imagery (mu + beta, 8-30 Hz)", nyq=20.0, line_freq=60.0)
    assert vals["high_cut"] == 20.0 and vals["low_cut"] <= 19.0 and vals["notch_freq"] == 19.0
    assert preset_values(CUSTOM, 125.0) == {}


# ------------------------------------------------------------------ figures
def test_figures_build():
    pytest.importorskip("plotly")
    from modules.filtering.plots import stacked_figure, topomap_figure

    y = apply_filter(REC.data, FilterParams(), FS)
    coords, idx = known_positions(REC.ch_names)
    fig = topomap_figure(coords, REC.ch_names, channel_metric("power", REC.data, FS),
                         channel_metric("power", y, FS), "dB", selected=3)
    assert len(fig.data) == 4 and fig.data[0].z.shape == (70, 70)  # heatmap + markers, twice
    four = generate_synthetic(n_channels=4)
    c4, _ = known_positions(four.ch_names)
    assert len(topomap_figure(c4, four.ch_names, [1, 2, 3, 4], [1, 1, 1, 1], "µV").data) == 2  # markers only

    t = np.arange(500) / FS
    fig = stacked_figure(t, REC.data[:6, :500], y[:6, :500], REC.ch_names[:6], 100, selected="Fz")
    assert len(fig.data) == 12
    assert len(stacked_figure(t, REC.data[:6, :500], y[:6, :500], REC.ch_names[:6], 100, show="Filtered").data) == 6


# ------------------------------------------------------------------ EDF export
def test_edf_roundtrip_is_accurate_and_keeps_names():
    from modules.filtering.edf import filter_description, read_edf_bytes, to_edf_bytes

    y = apply_filter(REC.data, FilterParams(), FS)
    raw = to_edf_bytes(y, FS, REC.ch_names, filter_description(FilterParams()))
    back, fs, names = read_edf_bytes(raw)
    assert names == REC.ch_names and fs == FS and back.shape == y.shape
    step = 2 * np.abs(y).max(axis=1) / 65535
    assert np.all(np.abs(back - y).max(axis=1) < 1.5 * step + 1e-3)  # only 16-bit quantisation error
    assert raw[:8] == b"0       " and int(raw[184:192]) == 256 + 256 * len(REC.ch_names)


def test_edf_pads_partial_record_and_rejects_bad_input():
    from modules.filtering.edf import read_edf_bytes, to_edf_bytes

    x = np.sin(np.linspace(0, 20, 1030))[None] * 50
    back, fs, _ = read_edf_bytes(to_edf_bytes(x, 250.0, ["Cz"]))
    assert back.shape == (1, 1250) and np.allclose(back[0, :1030], x[0], atol=0.01)
    with pytest.raises(ValueError):
        to_edf_bytes(np.array([[1.0, np.nan]]), 250.0, ["Cz"])
    with pytest.raises(ValueError):
        to_edf_bytes(x, 250.0, ["A", "B"])


def test_edf_opens_in_mne():
    mne = pytest.importorskip("mne")
    import tempfile, os
    from modules.filtering.edf import to_edf_bytes

    y = apply_filter(REC.data, FilterParams(), FS)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "f.edf")
        open(path, "wb").write(to_edf_bytes(y, FS, REC.ch_names, "test"))
        raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    assert raw.ch_names == REC.ch_names and raw.info["sfreq"] == FS
    assert np.allclose(raw.get_data() * 1e6, y, atol=0.05)


# ---------------------------------------------------------------- line colour palettes
def test_palettes_are_valid_hex_and_complete():
    from modules.filtering.plots import PALETTES, _is_hex

    assert "Default" in PALETTES and len(PALETTES) >= 5
    for name, pal in PALETTES.items():
        assert set(pal) == {"raw", "filt", "resp"}, name
        assert all(_is_hex(c) for c in pal.values()), name
        assert pal["raw"] != pal["filt"], name  # raw and filtered lines must be told apart


def test_resolve_colors_falls_back_and_builds_band():
    from modules.filtering.plots import PALETTES, resolve_colors

    assert resolve_colors(None)["filt"] == PALETTES["Default"]["filt"]
    out = resolve_colors({"filt": "#112233", "raw": "not a colour"})
    assert out["filt"] == "#112233" and out["raw"] == PALETTES["Default"]["raw"]
    assert out["band"] == "rgba(17,34,51,0.1)"


def test_line_graphs_use_chosen_colors():
    from modules.filtering.plots import psd_figure, stacked_figure, time_figure

    colors = dict(raw="#111111", filt="#222222", resp="#333333")
    t = np.arange(500) / REC.fs
    x = REC.data[0, :500]
    y = apply_filter(REC.data, FilterParams(), REC.fs)[0, :500]
    fig = time_figure(t, x, y, "Cz", colors)
    assert [tr.line.color for tr in fig.data] == ["#111111", "#222222"]

    f, p_raw = compute_psd(x, REC.fs)
    _, p_filt = compute_psd(y, REC.fs)
    f_resp, resp_db = frequency_response(FilterParams(), REC.fs)
    fig = psd_figure(f, p_raw, p_filt, f_resp, resp_db, FilterParams(), REC.fs, 80, colors)
    assert [tr.line.color for tr in fig.data] == ["#111111", "#222222", "#333333"]

    yy = apply_filter(REC.data, FilterParams(), REC.fs)
    fig = stacked_figure(t, REC.data[:3, :500], yy[:3, :500], REC.ch_names[:3], 100, colors=colors)
    assert {tr.line.color for tr in fig.data} == {"#111111", "#222222"}


def test_default_colors_unchanged_when_not_given():
    from modules.filtering.plots import PALETTES, time_figure

    t = np.arange(10) / 250
    fig = time_figure(t, np.zeros(10), np.zeros(10), "Cz")
    assert fig.data[0].line.color == PALETTES["Default"]["raw"]
    assert fig.data[1].line.color == PALETTES["Default"]["filt"]
