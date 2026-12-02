"""Analysis helpers for the scalp map, all-channel viewer and clean-up challenge (numpy + scipy only)."""

import numpy as np
from scipy import signal
from scipy.integrate import trapezoid

from .processing import band_power, compute_psd, design_stages

EPS = 1e-12

# ---------------------------------------------------------------- scalp-map metrics
TOPO_METRICS = {
    "Alpha power (8-13 Hz)": dict(
        kind="power", unit="dB (µV²)",
        note="Alpha is strongest over the back of the head (O1, Oz, O2). A good filter leaves it almost unchanged.",
    ),
    "Mains hum power": dict(
        kind="hum", unit="dB (µV²)",
        note="Hum is nearly the same on every electrode, so the raw map is flat. The right-hand map shows how far the notch pushes it down.",
    ),
    "Peak amplitude (blinks + drift)": dict(
        kind="peak", unit="µV",
        note="Blinks are largest at the front (Fp1, Fp2). Filtering removes the drift but only part of each blink, "
             "because blinks overlap with EEG frequencies. Removing them properly needs ICA or regression.",
    ),
    "RMS amplitude": dict(
        kind="rms", unit="µV",
        note="Overall signal size around its mean. Slow drift and muscle noise inflate it; filtering shrinks it everywhere.",
    ),
}


def channel_metric(kind, data, fs, line_freq=50.0):
    """One number per channel (rows of `data`) for the scalp map."""
    data = np.atleast_2d(np.asarray(data, dtype=float))
    if kind in ("power", "hum"):
        lo, hi = (8.0, 13.0) if kind == "power" else (line_freq - 1.0, line_freq + 1.0)
        f, p = compute_psd(data, fs)
        mask = (f >= lo) & (f <= hi)
        if mask.sum() < 2:
            return np.full(data.shape[0], np.nan)
        return 10 * np.log10(trapezoid(p[:, mask], f[mask], axis=-1) + EPS)
    if kind == "peak":
        return np.abs(data - np.median(data, axis=-1, keepdims=True)).max(axis=-1)
    if kind == "rms":
        return data.std(axis=-1)
    raise ValueError(f"Unknown metric '{kind}'.")


def detect_line_freq(data, fs, min_ratio=4.0):
    """50 or 60 Hz, whichever shows a clear spectral peak, or None if there is no obvious hum."""
    data = np.atleast_2d(np.asarray(data, dtype=float))
    nyq = fs / 2
    f, p = signal.welch(data, fs=fs, nperseg=int(min(data.shape[-1], round(fs * 2))))
    p = p.mean(axis=0)
    best, best_ratio = None, min_ratio
    for c in (50.0, 60.0):
        if c + 1 >= nyq:
            continue
        peak_mask = (f >= c - 1) & (f <= c + 1)
        base_mask = ((f >= c - 6) & (f <= c - 2)) | ((f >= c + 2) & (f <= min(c + 6, nyq)))
        if not peak_mask.any() or not base_mask.any():
            continue
        ratio = p[peak_mask].max() / max(np.median(p[base_mask]), EPS)
        if ratio > best_ratio:
            best, best_ratio = c, ratio
    return best


# ---------------------------------------------------------------- all-channel viewer
REGION_ORDER = ("Frontal", "Central", "Posterior")


def region_of(name):
    """Rough scalp region from the electrode name ('Other' when it is not a 10-20 name)."""
    n = name.strip().upper()
    if n.startswith("CH") or not n:
        return "Other"
    if n.startswith(("FC", "CP")):
        return "Central"
    if n.startswith(("FP", "AF", "F")):
        return "Frontal"
    if n.startswith(("PO", "P", "O")):
        return "Posterior"
    if n.startswith(("C", "T")):
        return "Central"
    return "Other"


# ---------------------------------------------------------------- clean-up challenge
SCENARIOS = {
    "Offline analysis": dict(
        brief="You have a finished recording and will analyse it later. Remove the hum, the drift and the muscle noise, "
              "but keep the brain rhythms (theta, alpha, beta). Zero-phase filtering is allowed.",
        weights=dict(hum=25, drift=25, muscle=20, rhythms=30),
        reference="Resting EEG, general (1-40 Hz)",
    ),
    "Online BCI (real time)": dict(
        brief="The filter runs live, sample by sample, so it must be causal (zero-phase off) and must not add much delay. "
              "Clean the signal without making the BCI feel laggy.",
        weights=dict(hum=20, drift=15, muscle=10, rhythms=25, causal=15, delay=15),
        reference="Online BCI, causal (4-30 Hz)",
    ),
}


def group_delay_ms(params, fs, f0=10.0, df=0.25):
    """Delay of the whole cascade at f0 (0 for zero-phase filtering)."""
    if params.zero_phase:
        return 0.0
    stages = design_stages(params, fs)
    if not stages:
        return 0.0
    freqs = np.array([f0 - df, f0 + df])
    h = np.ones(2, dtype=complex)
    for kind, coef in stages:
        if kind == "sos":
            _, hs = signal.sosfreqz(coef, worN=freqs, fs=fs)
        else:
            _, hs = signal.freqz(coef, 1, worN=freqs, fs=fs)
        h = h * hs
    ph = np.unwrap(np.angle(h))
    return float(-(ph[1] - ph[0]) / (2 * np.pi * (freqs[1] - freqs[0])) * 1000)


def _removed_db(f, p_raw, p_filt, lo, hi):
    return 10 * np.log10((band_power(f, p_raw, lo, hi) + EPS) / (band_power(f, p_filt, lo, hi) + EPS))


def _ramp(value, lo, hi):
    return float(np.clip((value - lo) / (hi - lo), 0.0, 1.0))


def score_challenge(scenario, x, y, fs, params, line_freq):
    """Score a filter (0-100) on one channel: x = raw, y = filtered, full recording."""
    w = SCENARIOS[scenario]["weights"]
    nyq = fs / 2
    f, p_raw = signal.periodogram(x, fs=fs)
    _, p_filt = signal.periodogram(y, fs=fs)
    items = []

    def add(key, name, frac, detail, hint):
        items.append(dict(key=key, name=name, max=w[key], points=w[key] * frac, detail=detail, hint=hint, ok=frac >= 0.95))

    def skip(key, name, why):
        items.append(dict(key=key, name=name, max=0, points=0.0, detail=why, hint="", ok=True, skipped=True))

    # mains hum
    if line_freq and line_freq + 1 < nyq:
        r = _removed_db(f, p_raw, p_filt, line_freq - 1, line_freq + 1)
        add("hum", f"Mains hum removed ({line_freq:g} Hz)", _ramp(r, 0, 20), f"{r:.0f} dB removed (aim: 20 dB)",
            f"Switch the notch on at {line_freq:g} Hz. Hum is a narrow line, so a narrow notch (Q around 30) removes it cheaply.")
    else:
        skip("hum", "Mains hum removed", "no clear hum in this recording")

    # slow drift
    if len(x) / fs >= 4:
        r = _removed_db(f, p_raw, p_filt, 0.0, 0.7)
        add("drift", "Slow drift removed (< 0.7 Hz)", _ramp(r, 0, 20), f"{r:.0f} dB removed (aim: 20 dB)",
            "Raise the high-pass edge towards 1 Hz, or raise the order, so the slow wander is cut.")
    else:
        skip("drift", "Slow drift removed", "recording too short")

    # muscle noise
    hi = min(110.0, nyq)
    if hi - 70.0 >= 15:
        r = _removed_db(f, p_raw, p_filt, 70.0, hi)
        add("muscle", "Muscle noise removed (70+ Hz)", _ramp(r, 0, 15), f"{r:.0f} dB removed (aim: 15 dB)",
            "Lower the low-pass edge (30-45 Hz is typical) so high-frequency muscle noise is cut.")
    else:
        skip("muscle", "Muscle noise removed", "sampling rate too low to see it")

    # brain rhythms kept
    kept = 100 * band_power(f, p_filt, 4, 30) / max(band_power(f, p_raw, 4, 30), EPS)
    add("rhythms", "Brain rhythms kept (4-30 Hz)", _ramp(kept, 50, 90), f"{kept:.0f}% of the power kept (aim: 90%+)",
        "You are cutting into theta, alpha or beta. Widen the pass band, lower the order, or move the edges outward.")

    if "causal" in w:
        ok = not params.zero_phase
        add("causal", "Causal (no future samples)", 1.0 if ok else 0.0,
            "yes, usable in real time" if ok else "zero-phase needs future samples, so it cannot run live",
            "Turn zero-phase off: a live system only has samples that have already arrived.")
    if "delay" in w:
        d = group_delay_ms(params, fs) if not params.zero_phase else None
        frac = 0.0 if d is None else _ramp(120 - d, 0, 80)
        add("delay", "Low delay at 10 Hz", frac,
            "not applicable with zero-phase" if d is None else f"{d:.0f} ms (aim: 40 ms or less)",
            "Lower the order or widen the band: sharper filters delay the signal more. This trade-off is why Bessel filters exist.")

    total_max = sum(i["max"] for i in items)
    total = round(100 * sum(i["points"] for i in items) / total_max) if total_max else 0
    return dict(total=int(total), items=items)


def verdict(total):
    if total >= 90:
        return "Excellent"
    if total >= 75:
        return "Good"
    if total >= 50:
        return "Getting there"
    return "Keep tuning"
