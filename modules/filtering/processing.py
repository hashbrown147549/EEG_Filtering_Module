"""Signal-processing core for the Filtering teaching module.

Depends only on numpy and scipy so that the script exported from the app
(see export.py) is fully standalone.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy import signal
from scipy.integrate import trapezoid

FAMILIES = ("Butterworth", "Chebyshev I", "Bessel", "FIR (Hamming)")

EEG_BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


@dataclass
class FilterParams:
    """All user-adjustable filter settings."""

    family: str = "Butterworth"
    low_cut: float = 1.0      # Hz. High-pass edge. 0 = no high-pass.
    high_cut: float = 40.0    # Hz. Low-pass edge. 0 or >= Nyquist = no low-pass.
    order: int = 4            # IIR order (per band edge).
    ripple_db: float = 1.0    # Chebyshev I passband ripple.
    fir_taps: int = 251       # FIR length (forced odd).
    notch_on: bool = True
    notch_freq: float = 50.0  # Hz
    notch_q: float = 30.0     # Quality factor = f0 / bandwidth.
    zero_phase: bool = True   # forward-backward filtering (offline only).

    def to_dict(self):
        return asdict(self)


def _has_low(p):
    return p.low_cut > 0


def _has_high(p, fs):
    return 0 < p.high_cut < fs / 2


def validate_params(p, fs):
    """Return a list of human-readable problems (empty list = valid)."""
    if fs <= 0:
        return ["Sampling rate must be positive."]
    nyq = fs / 2
    errors = []
    if p.family not in FAMILIES:
        errors.append(f"Unknown filter family '{p.family}'.")
    if p.low_cut < 0 or p.low_cut >= nyq:
        errors.append(f"High-pass cutoff must be in [0, {nyq:g}) Hz.")
    if p.high_cut < 0:
        errors.append("Low-pass cutoff cannot be negative.")
    if _has_low(p) and _has_high(p, fs) and p.low_cut >= p.high_cut:
        errors.append("High-pass cutoff must be below the low-pass cutoff.")
    if not 1 <= int(p.order) <= 10:
        errors.append("Order must be between 1 and 10.")
    if p.family == "Chebyshev I" and p.ripple_db <= 0:
        errors.append("Chebyshev ripple must be greater than 0 dB.")
    if p.family == "FIR (Hamming)" and int(p.fir_taps) < 3:
        errors.append("FIR needs at least 3 taps.")
    if p.notch_on:
        if not 0 < p.notch_freq < nyq:
            errors.append(f"Notch frequency must be in (0, {nyq:g}) Hz.")
        if p.notch_q <= 0:
            errors.append("Notch Q must be positive.")
    return errors


def design_stages(p, fs):
    """Design the cascade. Returns a list of ('sos' | 'fir', coefficients)."""
    errors = validate_params(p, fs)
    if errors:
        raise ValueError("; ".join(errors))

    nyq = fs / 2
    stages = []
    lo, hi = _has_low(p), _has_high(p, fs)
    if lo or hi:
        if lo and hi:
            btype, wn = "bandpass", [p.low_cut, p.high_cut]
        elif lo:
            btype, wn = "highpass", p.low_cut
        else:
            btype, wn = "lowpass", p.high_cut

        order = int(p.order)
        if p.family == "Butterworth":
            sos = signal.butter(order, wn, btype, output="sos", fs=fs)
            stages.append(("sos", sos))
        elif p.family == "Chebyshev I":
            sos = signal.cheby1(order, p.ripple_db, wn, btype, output="sos", fs=fs)
            stages.append(("sos", sos))
        elif p.family == "Bessel":
            sos = signal.bessel(order, wn, btype, output="sos", fs=fs)
            stages.append(("sos", sos))
        else:
            taps = signal.firwin(
                int(p.fir_taps) | 1,
                wn,
                pass_zero=(btype == "lowpass"),
                window="hamming",
                fs=fs,
            )
            stages.append(("fir", taps))

    if p.notch_on:
        b, a = signal.iirnotch(p.notch_freq, p.notch_q, fs=fs)
        stages.append(("sos", signal.tf2sos(b, a)))
    return stages


def _min_samples(stages):
    need = 0
    for kind, coef in stages:
        n = 3 * (2 * len(coef) + 1) if kind == "sos" else 3 * len(coef)
        need = max(need, n)
    return need


def apply_filter(x, p, fs):
    """Filter x (1-D or channels x samples) along the last axis."""
    x = np.asarray(x, dtype=float)
    stages = design_stages(p, fs)
    if not stages:
        return x.copy()
    if p.zero_phase and x.shape[-1] <= _min_samples(stages):
        raise ValueError(
            "Signal is too short for zero-phase filtering with these settings "
            "(try fewer FIR taps, a lower order, or a longer recording)."
        )
    y = x
    for kind, coef in stages:
        if kind == "sos":
            y = signal.sosfiltfilt(coef, y, axis=-1) if p.zero_phase else signal.sosfilt(coef, y, axis=-1)
        else:
            y = signal.filtfilt(coef, [1.0], y, axis=-1) if p.zero_phase else signal.lfilter(coef, [1.0], y, axis=-1)
    return y


def frequency_response(p, fs, n_points=2048):
    """Magnitude response (dB) of the whole cascade, as actually applied."""
    freqs = np.linspace(0, fs / 2, n_points)
    h = np.ones(n_points, dtype=complex)
    for kind, coef in design_stages(p, fs):
        if kind == "sos":
            _, hs = signal.sosfreqz(coef, worN=freqs, fs=fs)
        else:
            _, hs = signal.freqz(coef, 1, worN=freqs, fs=fs)
        h = h * hs
    mag = np.abs(h) ** (2 if p.zero_phase else 1)  # filtfilt applies the filter twice
    return freqs, 20 * np.log10(np.maximum(mag, 1e-6))


def compute_psd(x, fs, segment_s=2.0):
    """Welch power spectral density (units^2 / Hz)."""
    x = np.asarray(x, dtype=float)
    nperseg = int(min(x.shape[-1], round(fs * segment_s)))
    return signal.welch(x, fs=fs, nperseg=nperseg)


def band_power(f, pxx, lo, hi):
    """Integrate the PSD between lo and hi Hz."""
    mask = (f >= lo) & (f <= hi)
    if mask.sum() < 2:
        return 0.0
    return float(trapezoid(pxx[mask], f[mask]))


def summary_metrics(x, y, f, p_raw, p_filt, line_freq):
    """Numbers shown above the plots."""
    eps = 1e-20
    line_raw = band_power(f, p_raw, line_freq - 1, line_freq + 1)
    line_filt = band_power(f, p_filt, line_freq - 1, line_freq + 1)
    a_lo, a_hi = EEG_BANDS["alpha"]
    alpha_raw = band_power(f, p_raw, a_lo, a_hi)
    alpha_filt = band_power(f, p_filt, a_lo, a_hi)
    return {
        "rms_raw": float(np.sqrt(np.mean(np.square(x)))),
        "rms_filt": float(np.sqrt(np.mean(np.square(y)))),
        "line_change_db": float(10 * np.log10((line_filt + eps) / (line_raw + eps))),
        "alpha_kept_pct": float(100 * alpha_filt / max(alpha_raw, eps)),
    }
