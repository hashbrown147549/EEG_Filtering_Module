"""Streamlit page for the Filtering teaching module. Entry point: render()."""

import inspect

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
from .data import MAX_CHANNELS, EEGRecord, generate_synthetic, known_positions, load_eegbci, load_uploaded, record_to_csv
from .edf import filter_description, to_edf_bytes
from .explain import QA, diagnostics
from .export import config_snippet, params_json, standalone_script
from .plots import (
    CUSTOM_PALETTE,
    DEFAULT_PALETTE,
    LINE_ROLES,
    PALETTES,
    psd_figure,
    resolve_colors,
    stacked_figure,
    time_figure,
    topomap_figure,
)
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


SOURCES = {"Synthetic demo": "Demo", "Upload your own": "Upload", "PhysioNet EEGBCI (MNE)": "PhysioNet"}
FAMILY_SHORT = {"Butterworth": "Butter", "Chebyshev I": "Cheby", "Bessel": "Bessel", "FIR (Hamming)": "FIR"}

# segmented_control can be deselected by clicking the active button; newer Streamlit versions can forbid that.
_SEG_PARAMS = inspect.signature(st.segmented_control).parameters
_SEG = {"required": True} if "required" in _SEG_PARAMS else {}
_WRAP = {"wrap": True} if "wrap" in _SEG_PARAMS else {}  # let long rows of buttons continue on a second line


def _buttons(container, label, options, key, format_func=None, **kw):
    """A row of buttons (segmented control) that always has one option selected."""
    value = container.segmented_control(label, list(options), key=key, format_func=format_func or str, **_SEG, **kw)
    if value is None:  # deselected on an older Streamlit: fall back to the first option
        value = list(options)[0]
    return value


def _sidebar_css():
    """Tighter spacing so every group of options fits in the sidebar without scrolling."""
    st.markdown(
        """
        <style>
        section[data-testid="stSidebar"] { width: 24rem !important; min-width: 24rem !important; max-width: 24rem !important; }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0.6rem; padding-bottom: 0.4rem; }
        section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
        section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"],
        section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
        section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"] { font-size: 0.75rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _channel_slider(box, key, max_channels, label="Number of channels"):
    """Slider for how many channels to use (1 up to max_channels), with the default at the maximum."""
    st.session_state.setdefault(key, max_channels)
    if st.session_state[key] > max_channels:  # a new file with fewer channels
        st.session_state[key] = max_channels
    return box.slider(label, 1, int(max_channels), key=key, help="Fewer channels run faster and are easier to read.")


def _data_panel():
    box = st
    for key, default in {"src": "Synthetic demo", "line": 50, "nch": MAX_CHANNELS, "nch_eegbci": MAX_CHANNELS, "run": 1}.items():
        st.session_state.setdefault(K + key, default)  # so the first option is visibly selected on load
    source = _buttons(box, "Source", SOURCES, K + "src", SOURCES.get)

    if source == "Synthetic demo":
        line = _buttons(box, "Mains frequency (Hz)", [50, 60], K + "line")
        nch = _channel_slider(box, K + "nch", MAX_CHANNELS)
        noise = box.slider("Noise level", 0.0, 3.0, 1.0, 0.1, key=K + "noise")
        box.caption("10-20 electrodes with drift, hum, blinks and muscle noise. Fewer channels keep a spread over "
                    "the head: 4 = Fz, Cz, Pz, Oz; 8 adds the front and temples.")
        return _synthetic(float(line), float(noise), int(nch))

    if source == "Upload your own":
        demo = _synthetic(50.0, 1.0, 32)
        box.download_button("Download a demo CSV to try", record_to_csv(demo), "demo_eeg.csv", "text/csv")
        up = box.file_uploader("CSV, NPY, EDF or FIF", type=["csv", "npy", "edf", "fif"], key=K + "up")
        fs = box.number_input("Sampling rate (Hz), if the file has no time column", 1.0, 5000.0, 250.0, key=K + "fs")
        if up is None:
            st.info("Upload a recording in the sidebar, or switch to the synthetic demo.")
            st.stop()
        try:
            record = _uploaded(up.name, up.getvalue(), float(fs))
        except Exception as exc:  # show any parsing problem to the student
            st.error(f"Could not read the file: {exc}")
            st.stop()
        n_file = record.data.shape[0]
        if n_file > 1:
            n_use = _channel_slider(box, K + "nch_up", n_file, label="Channels to use (first N of the file)")
            record = EEGRecord(record.data[:n_use], record.fs, record.ch_names[:n_use], record.source)
        return record

    run = _buttons(box, "Condition", [1, 2], K + "run", lambda r: "Eyes open" if r == 1 else "Eyes closed")
    nch = _channel_slider(box, K + "nch_eegbci", MAX_CHANNELS)
    box.caption("Real recording, 60 Hz mains: set the notch to 60 Hz.")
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
    nyq = fs / 2
    ss = st.session_state
    ss[K + "nyq"] = nyq
    defaults = {"low": 1.0, "high": float(min(40.0, nyq - 1)), "order": 4, "notch": True,
                "nf": float(min(50.0, nyq - 1)), "zero": True, "family": "Butterworth", "ripple": 1.0, "taps": 251,
                "nq": 30.0}
    for key, default in defaults.items():
        ss.setdefault(K + key, default)  # defaults live in session state so presets can overwrite them
    for key in ("ripple", "taps"):  # sliders that are hidden for some families must not lose their value
        ss[K + key] = ss[K + key]

    st.selectbox("Start from a preset", list(PRESETS), key=K + "preset", on_change=_on_preset_change,
                 help="Typical settings for common BCI paradigms. Every control can still be changed afterwards.")
    preset_note = st.empty()
    family = _buttons(st, "Filter family", FAMILIES, K + "family", FAMILY_SHORT.get)

    c1, c2 = st.columns(2)
    low = c1.slider("High-pass (Hz)", 0.0, float(min(30.0, nyq - 1)), step=0.1, key=K + "low", help="0 = high-pass off")
    high = c2.slider("Low-pass (Hz)", 0.0, float(nyq), step=0.5, key=K + "high", help="Maximum = low-pass off")

    c1, c2 = st.columns(2)
    order = c1.slider("Order", 1, 10, disabled=family == "FIR (Hamming)", key=K + "order",
                      help="How sharp the cut-off is. Higher order rings more.")
    if family == "FIR (Hamming)":
        taps = c2.slider("FIR taps", 31, 1001, step=10, key=K + "taps", help="Length of the FIR filter.")
        ripple = ss[K + "ripple"]
    elif family == "Chebyshev I":
        ripple = c2.slider("Ripple (dB)", 0.1, 5.0, step=0.1, key=K + "ripple", help="Passband ripple of the Chebyshev I filter.")
        taps = ss[K + "taps"]
    else:
        c2.slider("Ripple (dB)", 0.1, 5.0, step=0.1, disabled=True, value=float(ss[K + "ripple"]),
                  help="Only used by Chebyshev I.")
        ripple, taps = ss[K + "ripple"], ss[K + "taps"]

    c1, c2 = st.columns(2)
    notch_on = _buttons(c1, "Notch", [True, False], K + "notch", lambda v: "On" if v else "Off")
    zero = _buttons(c2, "Phase", [True, False], K + "zero", lambda v: "Zero" if v else "Causal",
                    help="Zero-phase: offline only. Causal: safe for real-time BCIs.")
    c1, c2 = st.columns(2)
    nf = c1.slider("Notch (Hz)", 1.0, float(nyq - 1), step=0.5, disabled=not notch_on, key=K + "nf")
    nq = c2.slider("Notch Q", 2.0, 100.0, step=1.0, disabled=not notch_on, key=K + "nq")
    hint = ss.get(K + "line_hint")
    st.caption(f"Mains hum detected near {hint:g} Hz." if hint else "No clear mains hum detected.")

    params = FilterParams(family, low, high, order, ripple, taps, notch_on, nf, nq, zero)
    chosen = ss.get(K + "preset", CUSTOM)
    if chosen != CUSTOM:
        if preset_matches(params, chosen, nyq):
            preset_note.caption(PRESETS[chosen]["why"])
        else:
            preset_note.caption("Started from this preset, then changed.")
    return params


def _view_panel(record):
    default_ch = record.ch_names.index("Oz") if "Oz" in record.ch_names else 0  # strongest alpha
    ch = st.selectbox("Channel", range(len(record.ch_names)), index=default_ch,
                      format_func=lambda i: record.ch_names[i], key=K + f"ch{len(record.ch_names)}")
    dur = record.duration
    win_max = float(min(20.0, dur))
    start_max_for = lambda w: dur - w
    c1, c2 = st.columns(2)
    win = c1.slider("Window (s)", 1.0, win_max, float(min(5.0, win_max)), 0.5, key=K + "win")
    start_max = start_max_for(win)
    if start_max >= 0.5:
        t0 = c2.slider("Start (s)", 0.0, float(start_max), 0.0, 0.5, key=K + "t0")
    else:
        t0 = 0.0
    nyq = record.fs / 2
    f_lo = float(min(20.0, nyq / 2))
    f_max = st.slider("PSD frequency range (Hz)", f_lo, float(nyq), float(min(80.0, nyq)), 5.0, key=K + "fmax")
    return ch, t0, win, f_max


# ---------------------------------------------------------------- colours of the line graphs
PALETTE_CHOICES = [*PALETTES, CUSTOM_PALETTE]


def _on_palette_change():
    ss = st.session_state
    new = ss.get(K + "pal")
    if new == CUSTOM_PALETTE:  # start the custom pickers from the palette that was active
        base = PALETTES.get(ss.get(K + "pal_prev", DEFAULT_PALETTE), PALETTES[DEFAULT_PALETTE])
        for role, _ in LINE_ROLES:
            ss[K + "c_" + role] = base[role]
    elif new:
        ss[K + "pal_prev"] = new


def _swatch(colors):
    return "".join(
        f"<span style='display:inline-block;width:1.1rem;height:0.55rem;border-radius:3px;margin-right:4px;"
        f"background:{colors[role]}'></span>" for role, _ in LINE_ROLES
    )


def _colour_panel():
    ss = st.session_state
    ss.setdefault(K + "pal", DEFAULT_PALETTE)
    ss.setdefault(K + "pal_prev", DEFAULT_PALETTE)
    for role, _ in LINE_ROLES:
        ss.setdefault(K + "c_" + role, PALETTES[DEFAULT_PALETTE][role])
        ss[K + "c_" + role] = ss[K + "c_" + role]  # keep the custom colours while the pickers are hidden

    choice = _buttons(st, "Line colours", PALETTE_CHOICES, K + "pal", on_change=_on_palette_change, **_WRAP)
    if choice == CUSTOM_PALETTE:
        cols = st.columns(3)
        for col, (role, label) in zip(cols, LINE_ROLES):
            col.color_picker(label, key=K + "c_" + role)
        colors = {role: ss[K + "c_" + role] for role, _ in LINE_ROLES}
    else:
        colors = PALETTES[choice]
    rows = []
    for name in PALETTE_CHOICES:
        pal = colors if name == choice else PALETTES.get(name)
        if pal is None:
            continue
        weight = "700" if name == choice else "400"
        rows.append(f"<div style='margin:2px 0;font-weight:{weight}'>{_swatch(pal)} {name}</div>")
    st.markdown("<div style='font-size:0.85rem;margin-bottom:0.6rem'>" + "".join(rows) + "</div>", unsafe_allow_html=True)
    st.caption("Left to right: raw, filtered, filter gain. Used by all line graphs.")
    return resolve_colors(colors)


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


def _channels_tab(record, y_all, t0, win, ch, colors):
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
                         selected=names[ch], colors=colors)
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
    st.caption("BCI teaching module. Change anything in the sidebar (Data, Filter, View, Colours): both plots, the "
               "numbers and the explanations update together.")

    _sidebar_css()
    tab_data, tab_filter, tab_view, tab_colour = st.sidebar.tabs(["Data", "Filter", "View", "Colours"])
    with tab_data:
        record = _data_panel()
    fs = record.fs
    line_hint = detect_line_freq(record.data, fs)
    st.session_state[K + "line_hint"] = line_hint
    with tab_filter:
        params = _filter_panel(fs)
    with tab_view:
        ch, t0, win, f_max = _view_panel(record)
    with tab_colour:
        colors = _colour_panel()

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
    left.plotly_chart(time_figure(t, xw, yw, record.ch_names[ch], colors), width="stretch")
    right.plotly_chart(psd_figure(f, p_raw, p_filt, f_resp, resp_db, params, fs, f_max, colors), width="stretch")
    st.caption(f"Linked: both plots use the same channel, window ({t0:g}-{t0 + win:g} s) and filter. "
               f"Source: {record.source}.")

    tab_scalp, tab_all, tab_challenge, tab_explain, tab_export = st.tabs(
        ["Scalp map", "All channels", "Challenge", "Explain", "Export"]
    )
    with tab_scalp:
        _scalp_tab(record, y_all, ch, line_hint)
    with tab_all:
        _channels_tab(record, y_all, t0, win, ch, colors)
    with tab_challenge:
        _challenge_tab(x, y, params, fs, line_hint, record.ch_names[ch])
    with tab_explain:
        _explain_tab(params, fs)
    with tab_export:
        _export_tab(params, record, record.ch_names[ch], y_all)
