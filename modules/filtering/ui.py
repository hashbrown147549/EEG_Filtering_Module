"""Streamlit page for the Filtering teaching module. Entry point: render()."""

import numpy as np
import streamlit as st

from .analysis import (
    REGION_ORDER,
    SCENARIOS,
    TOPO_METRICS,
    channel_metric,
    detect_line_freq,
    region_of,
    score_challenge,
    verdict,
)
from .data import generate_synthetic, known_positions, load_eegbci, load_uploaded, record_to_csv
from .edf import filter_description, to_edf_bytes
from .explain import QA, diagnostics
from .export import config_snippet, params_json, standalone_script
from .plots import psd_figure, stacked_figure, time_figure, topomap_figure
from .presets import CUSTOM, PRESETS, preset_matches, preset_values
from .processing import (
    FAMILIES,
    FilterParams,
    apply_filter,
    compute_psd,
    frequency_response,
    summary_metrics,
    validate_params,
)

K = "flt_"  # prefix for widget keys so modules do not collide


@st.cache_data(show_spinner=False)
def _synthetic(line_freq, noise_level, n_channels):
    return generate_synthetic(line_freq=line_freq, noise_level=noise_level, n_channels=n_channels)


@st.cache_data(show_spinner=False)
def _uploaded(name, raw, fs):
    return load_uploaded(name, raw, fs)


@st.cache_data(show_spinner=False)
def _eegbci(run, n_channels):
    return load_eegbci(run=run, n_channels=n_channels)


CHANNEL_SETUPS = {32: "32 channels (10-20 extended)", 4: "4 channels (Fz, Cz, Pz, Oz)"}


def _data_panel():
    sb = st.sidebar
    sb.header("1 · Data")
    source = sb.radio("Source", ["Synthetic demo", "Upload your own", "PhysioNet EEGBCI (MNE)"], key=K + "src")

    if source == "Synthetic demo":
        with sb.expander("Demo signal settings"):
            line = st.radio("Mains frequency (Hz)", [50, 60], horizontal=True, key=K + "line")
            noise = st.slider("Noise level", 0.0, 3.0, 1.0, 0.1, key=K + "noise")
            nch = st.radio("Channel setup", list(CHANNEL_SETUPS), format_func=CHANNEL_SETUPS.get, key=K + "nch")
        return _synthetic(float(line), float(noise), int(nch))

    if source == "Upload your own":
        demo = _synthetic(50.0, 1.0, 32)
        sb.download_button("Download a demo CSV to try", record_to_csv(demo), "demo_eeg.csv", "text/csv")
        up = sb.file_uploader("CSV, NPY, EDF or FIF", type=["csv", "npy", "edf", "fif"], key=K + "up")
        fs = sb.number_input("Sampling rate (Hz), if the file has no time column", 1.0, 5000.0, 250.0, key=K + "fs")
        if up is None:
            st.info("Upload a recording in the sidebar, or switch to the synthetic demo.")
            st.stop()
        try:
            return _uploaded(up.name, up.getvalue(), float(fs))
        except Exception as exc:  # show any parsing problem to the student
            st.error(f"Could not read the file: {exc}")
            st.stop()

    run = sb.radio("Condition", [1, 2], format_func=lambda r: "Eyes open" if r == 1 else "Eyes closed", key=K + "run")
    nch = sb.radio("Channel setup", list(CHANNEL_SETUPS), format_func=CHANNEL_SETUPS.get, key=K + "nch_eegbci")
    try:
        with st.spinner("Downloading from PhysioNet through MNE (first time only)..."):
            return _eegbci(int(run), int(nch))
    except Exception as exc:
        st.error(f"Could not load the MNE/PhysioNet data (needs internet and the mne package): {exc}")
        st.stop()


# FilterParams field -> widget key suffix (used when a preset writes into the sliders)
_PRESET_KEYS = {"family": "family", "low_cut": "low", "high_cut": "high", "order": "order",
                "notch_on": "notch", "notch_freq": "nf", "zero_phase": "zero"}


def _apply_preset(name):
    vals = preset_values(name, st.session_state.get(K + "nyq", 125.0), st.session_state.get(K + "line_hint"))
    for field, value in vals.items():
        st.session_state[K + _PRESET_KEYS[field]] = value


def _on_preset_change():
    _apply_preset(st.session_state[K + "preset"])


def _use_reference(name):
    st.session_state[K + "preset"] = name
    _apply_preset(name)


def _filter_panel(fs):
    sb = st.sidebar
    nyq = fs / 2
    st.session_state[K + "nyq"] = nyq
    for key, default in {"low": 1.0, "high": float(min(40.0, nyq - 1)), "order": 4, "notch": True,
                         "nf": float(min(50.0, nyq - 1)), "zero": True}.items():
        st.session_state.setdefault(K + key, default)  # defaults live in session state so presets can overwrite them
    sb.header("2 · Filter")
    sb.selectbox("Start from a preset", list(PRESETS), key=K + "preset", on_change=_on_preset_change,
                 help="Typical settings for common BCI paradigms. Every slider can still be changed afterwards.")
    preset_note = sb.empty()
    family = sb.selectbox("Filter family", FAMILIES, key=K + "family")
    low = sb.slider("High-pass cutoff (Hz), 0 = off", 0.0, float(min(30.0, nyq - 1)), step=0.1, key=K + "low")
    high = sb.slider("Low-pass cutoff (Hz), maximum = off", 0.0, float(nyq), step=0.5, key=K + "high")
    order = sb.slider("Order", 1, 10, disabled=family == "FIR (Hamming)", key=K + "order")
    ripple = sb.slider("Passband ripple (dB)", 0.1, 5.0, 1.0, 0.1, disabled=family != "Chebyshev I", key=K + "ripple")
    taps = sb.slider("FIR taps", 31, 1001, 251, 10, disabled=family != "FIR (Hamming)", key=K + "taps")
    notch_on = sb.checkbox("Notch filter", key=K + "notch")
    hint = st.session_state.get(K + "line_hint")
    sb.caption(f"Mains hum detected near {hint:g} Hz in this recording." if hint else "No clear mains hum detected.")
    nf = sb.slider("Notch frequency (Hz)", 1.0, float(nyq - 1), step=0.5, disabled=not notch_on, key=K + "nf")
    nq = sb.slider("Notch Q", 2.0, 100.0, 30.0, 1.0, disabled=not notch_on, key=K + "nq")
    zero = sb.toggle("Zero-phase (offline only)", key=K + "zero")
    params = FilterParams(family, low, high, order, ripple, taps, notch_on, nf, nq, zero)
    chosen = st.session_state.get(K + "preset", CUSTOM)
    if chosen != CUSTOM:
        if preset_matches(params, chosen, nyq):
            preset_note.info(PRESETS[chosen]["why"])
        else:
            preset_note.caption("Started from this preset, then changed.")
    return params


def _view_panel(record):
    sb = st.sidebar
    sb.header("3 · View")
    default_ch = record.ch_names.index("Oz") if "Oz" in record.ch_names else 0  # strongest alpha
    ch = sb.selectbox("Channel", range(len(record.ch_names)), index=default_ch,
                      format_func=lambda i: record.ch_names[i], key=K + f"ch{len(record.ch_names)}")
    dur = record.duration
    win_max = float(min(20.0, dur))
    win = sb.slider("Window length (s)", 1.0, win_max, float(min(5.0, win_max)), 0.5, key=K + "win")
    start_max = dur - win
    t0 = sb.slider("Window start (s)", 0.0, float(start_max), 0.0, 0.5, key=K + "t0") if start_max >= 0.5 else 0.0
    nyq = record.fs / 2
    f_lo = float(min(20.0, nyq / 2))
    f_max = sb.slider("PSD frequency range (Hz)", f_lo, float(nyq), float(min(80.0, nyq)), 5.0, key=K + "fmax")
    return ch, t0, win, f_max


def _scalp_tab(record, y_all, ch, line_hint):
    coords, idx = known_positions(record.ch_names)
    if len(idx) < 4:
        st.info("Scalp maps need standard 10-20 electrode names (Fz, Cz, Oz, ...). This recording has too few. "
                "Try the synthetic demo or the PhysioNet data.")
        return
    metric = st.radio("Map", list(TOPO_METRICS), horizontal=True, key=K + "topo")
    cfg = TOPO_METRICS[metric]
    mains = line_hint or 50.0
    raw_v = channel_metric(cfg["kind"], record.data[idx], record.fs, mains)
    filt_v = channel_metric(cfg["kind"], y_all[idx], record.fs, mains)
    selected = int(np.where(idx == ch)[0][0]) if ch in idx else None
    names = [record.ch_names[i] for i in idx]
    st.plotly_chart(topomap_figure(coords, names, raw_v, filt_v, cfg["unit"], selected), width="stretch")
    if len(idx) < 6:
        st.caption("With so few electrodes the map shows the values at the electrodes only, without interpolation.")
    st.caption(cfg["note"] + " Both maps share one colour scale. Black ring = channel selected in the sidebar. "
               "Values use the whole recording.")


def _channels_tab(record, y_all, t0, win, ch):
    names, fs = record.ch_names, record.fs
    regions = ["All"] + [r for r in REGION_ORDER if any(region_of(n) == r for n in names)]
    c1, c2, c3 = st.columns([3, 3, 2])
    region = c1.radio("Region", regions, horizontal=True, key=K + "region")
    show = c2.radio("Show", ["Raw + filtered", "Filtered", "Raw"], horizontal=True, key=K + "show")
    spacing = c3.slider("Row spacing (µV)", 20, 300, 120, 10, key=K + "spacing")
    idx = [i for i, n in enumerate(names) if region == "All" or region_of(n) == region]
    i0, i1 = int(t0 * fs), int((t0 + win) * fs)
    t = np.arange(i0, i1) / fs
    fig = stacked_figure(t, record.data[idx, i0:i1], y_all[idx, i0:i1], [names[i] for i in idx], spacing, show,
                         selected=names[ch])
    st.plotly_chart(fig, width="stretch")
    st.caption("Every row is one channel, centred on its own median, for the same window as the main plots. "
               "Look for the same blink arriving on the front channels first, and for the hum and drift vanishing everywhere.")


def _challenge_tab(x, y, params, fs, line_hint, ch_name):
    st.write(f"Tune the filter in the sidebar to clean channel **{ch_name}**. The score updates as you move the sliders.")
    scenario = st.radio("Scenario", list(SCENARIOS), horizontal=True, key=K + "scenario")
    st.caption(SCENARIOS[scenario]["brief"])
    res = score_challenge(scenario, x, y, fs, params, line_hint)
    best = st.session_state.setdefault(K + "best", {})
    best[scenario] = max(best.get(scenario, 0), res["total"])

    c = st.columns(3)
    c[0].metric("Score", f"{res['total']} / 100")
    c[1].metric("Best this session", f"{best[scenario]} / 100")
    c[2].metric("Verdict", verdict(res["total"]))
    st.progress(res["total"] / 100)

    for item in res["items"]:
        if item.get("skipped"):
            st.markdown(f":gray[–] **{item['name']}**: skipped ({item['detail']})")
            continue
        mark = ":green[✓]" if item["ok"] else ":orange[✗]"
        st.markdown(f"{mark} **{item['name']}**: {item['points']:.0f} / {item['max']} points. {item['detail']}")
    todo = [i for i in res["items"] if not i["ok"]]
    if todo:
        st.subheader("What to try next")
        for item in todo:
            st.write(f"- **{item['name']}**: {item['hint']}")

    ref = SCENARIOS[scenario]["reference"]
    with st.expander("Stuck? Use a reference solution"):
        st.write(f"The preset **{ref}** is a good answer to this scenario. Applying it moves the sidebar sliders; "
                 "compare it with your own settings to see what differs.")
        st.button("Apply the reference filter", on_click=_use_reference, args=(ref,), key=K + "apply_ref")


def _explain_tab(params, fs):
    st.subheader("What your settings are doing")
    for level, msg in diagnostics(params, fs):
        (st.warning if level == "warning" else st.info)(msg)

    st.subheader("Questions")
    for question, answer in QA:
        with st.expander(question):
            st.write(answer)


def _export_tab(params, record, ch_name, y_all):
    st.write("Take your result out of the app: the filtered recording as an EDF file, your exact configuration "
             "as JSON, and a standalone script (needs only numpy and scipy) that applies the same filter to your own data.")
    try:
        edf = to_edf_bytes(y_all, record.fs, record.ch_names, filter_description(params), record.source)
        st.download_button(f"Download filtered EEG (EDF, {y_all.shape[0]} channels, {record.duration:.0f} s)", edf,
                           "filtered_eeg.edf", "application/octet-stream", type="primary")
        st.caption("All channels, filtered with the current settings, in microvolts. The filter description is stored in the "
                   "file's prefiltering field. Opens in MNE, EDFbrowser and EEGLAB.")
    except ValueError as exc:
        st.warning(f"The EDF file could not be created: {exc}")
    c1, c2 = st.columns(2)
    c1.download_button("Download parameters (JSON)", params_json(params, record.fs, record.source, ch_name),
                       "filter_params.json", "application/json")
    c2.download_button("Download code (Python)", standalone_script(params, record.fs),
                       "exported_filter.py", "text/x-python")
    st.code(config_snippet(params, record.fs), language="python")
    st.caption("Run it with: python exported_filter.py recording.npy  (array shaped channels x samples)")


def render():
    st.title("Filtering: cleaning EEG before decoding")
    st.caption("BCI teaching module. Change anything in the sidebar: both plots, the numbers and the "
               "explanations update together.")

    record = _data_panel()
    fs = record.fs
    line_hint = detect_line_freq(record.data, fs)
    st.session_state[K + "line_hint"] = line_hint
    params = _filter_panel(fs)
    ch, t0, win, f_max = _view_panel(record)

    errors = validate_params(params, fs)
    if errors:
        for e in errors:
            st.error(e)
        st.stop()

    try:
        y_all = apply_filter(record.data, params, fs)  # every channel, for the scalp map and viewer
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    x, y = record.data[ch], y_all[ch]

    i0, i1 = int(t0 * fs), int((t0 + win) * fs)
    xw, yw = x[i0:i1], y[i0:i1]
    t = np.arange(i0, i1) / fs
    f, p_raw = compute_psd(xw, fs)
    _, p_filt = compute_psd(yw, fs)
    f_resp, resp_db = frequency_response(params, fs)
    m = summary_metrics(xw, yw, f, p_raw, p_filt, params.notch_freq)

    c = st.columns(4)
    c[0].metric("Sampling rate", f"{fs:g} Hz")
    c[1].metric("RMS raw → filtered", f"{m['rms_raw']:.1f} → {m['rms_filt']:.1f} µV")
    c[2].metric(f"Power at {params.notch_freq:g} Hz (±1)", f"{m['line_change_db']:+.1f} dB",
                help="Change in power around the notch frequency. Large negative = hum removed.")
    c[3].metric("Alpha (8-13 Hz) kept", f"{m['alpha_kept_pct']:.0f} %",
                help="Share of alpha-band power that survives the filter. Should stay near 100 %.")

    left, right = st.columns(2)
    left.plotly_chart(time_figure(t, xw, yw, record.ch_names[ch]), width="stretch")
    right.plotly_chart(psd_figure(f, p_raw, p_filt, f_resp, resp_db, params, fs, f_max), width="stretch")
    st.caption(f"Linked: both plots use the same channel, window ({t0:g}-{t0 + win:g} s) and filter. "
               f"Source: {record.source}.")

    tab_scalp, tab_all, tab_challenge, tab_explain, tab_export = st.tabs(
        ["Scalp map", "All channels", "Challenge", "Explain", "Export"]
    )
    with tab_scalp:
        _scalp_tab(record, y_all, ch, line_hint)
    with tab_all:
        _channels_tab(record, y_all, t0, win, ch)
    with tab_challenge:
        _challenge_tab(x, y, params, fs, line_hint, record.ch_names[ch])
    with tab_explain:
        _explain_tab(params, fs)
    with tab_export:
        _export_tab(params, record, record.ch_names[ch], y_all)
