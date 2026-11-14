"""Typical filter settings for common BCI paradigms (pure data + two small helpers)."""

CUSTOM = "Custom (set it yourself)"

PRESETS = {
    CUSTOM: None,
    "Resting EEG, general (1-40 Hz)": dict(
        family="Butterworth", low_cut=1.0, high_cut=40.0, order=4, notch_on=True, zero_phase=True,
        why="A safe all-round choice: removes drift and muscle noise but keeps delta to gamma-low rhythms.",
    ),
    "Motor imagery (mu + beta, 8-30 Hz)": dict(
        family="Butterworth", low_cut=8.0, high_cut=30.0, order=4, notch_on=True, zero_phase=True,
        why="Motor imagery shows up as power changes in the mu (8-13 Hz) and beta (13-30 Hz) bands, so only those are kept.",
    ),
    "P300 / ERP (0.1-30 Hz)": dict(
        family="Butterworth", low_cut=0.1, high_cut=30.0, order=4, notch_on=True, zero_phase=True,
        why="The P300 is a slow wave. A gentle 0.1 Hz high-pass keeps it, so some drift stays: that is the price.",
    ),
    "SSVEP (5-45 Hz)": dict(
        family="Butterworth", low_cut=5.0, high_cut=45.0, order=4, notch_on=True, zero_phase=True,
        why="SSVEP responses sit at the flicker frequency and its harmonics, so a wide band from 5 to 45 Hz is kept.",
    ),
    "Online BCI, causal (4-30 Hz)": dict(
        family="Butterworth", low_cut=4.0, high_cut=30.0, order=2, notch_on=True, zero_phase=False,
        why="Real-time systems cannot use future samples, so zero-phase is off. A low order keeps the delay small (under 20 ms here).",
    ),
}

# preset field -> FilterParams field names that are compared when checking "still the preset?"
_COMPARE = ("family", "low_cut", "high_cut", "order", "notch_on", "zero_phase")


def preset_values(name, nyq, line_freq=None):
    """Filter settings of a preset, clamped to what the sliders allow at this sampling rate."""
    p = PRESETS.get(name)
    if not p:
        return {}
    vals = {k: p[k] for k in _COMPARE}
    vals["low_cut"] = float(min(vals["low_cut"], max(0.0, min(30.0, nyq - 1))))
    vals["high_cut"] = float(min(vals["high_cut"], nyq))
    vals["order"] = int(vals["order"])
    vals["notch_freq"] = float(min(max(line_freq or 50.0, 1.0), nyq - 1))
    return vals


def preset_matches(params, name, nyq):
    """True when the current settings still equal the preset (ignoring the notch frequency)."""
    want = preset_values(name, nyq)
    return bool(want) and all(
        (abs(getattr(params, k) - want[k]) < 1e-9) if isinstance(want[k], float) else getattr(params, k) == want[k]
        for k in _COMPARE
    )
