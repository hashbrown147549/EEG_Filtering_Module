import io
import sys
import types

import numpy as np
import pytest

from modules.filtering.data import MONTAGE_32, generate_synthetic, load_uploaded, record_to_csv
from modules.filtering.explain import diagnostics
from modules.filtering.export import standalone_script
from modules.filtering.processing import (
    FilterParams,
    apply_filter,
    band_power,
    compute_psd,
    design_stages,
    frequency_response,
    validate_params,
)

FS = 250.0


def tone(freq, dur=10.0, fs=FS):
    t = np.arange(int(dur * fs)) / fs
    return np.sin(2 * np.pi * freq * t)


def rms_mid(x):
    k = len(x) // 10
    return float(np.sqrt(np.mean(x[k:-k] ** 2)))


def no_notch(**kw):
    return FilterParams(notch_on=False, **kw)


# ---------------------------------------------------------------- correctness


@pytest.mark.parametrize("family", ["Butterworth", "Chebyshev I", "Bessel", "FIR (Hamming)"])
def test_bandpass_keeps_inband_and_rejects_outofband(family):
    p = no_notch(family=family, low_cut=8, high_cut=13, order=4, fir_taps=501)
    assert rms_mid(apply_filter(tone(10), p, FS)) > 0.8 * rms_mid(tone(10))
    assert rms_mid(apply_filter(tone(1), p, FS)) < 0.05
    assert rms_mid(apply_filter(tone(40), p, FS)) < 0.05


def test_notch_removes_mains_and_keeps_alpha():
    p = FilterParams(low_cut=0, high_cut=0, notch_on=True, notch_freq=50, notch_q=30)
    x = tone(50) + tone(10)
    y = apply_filter(x, p, FS)
    assert rms_mid(apply_filter(tone(50), p, FS)) < 1e-3
    assert rms_mid(apply_filter(tone(10), p, FS)) > 0.95 * rms_mid(tone(10))
    assert rms_mid(y) == pytest.approx(rms_mid(tone(10)), rel=0.05)


def test_zero_phase_has_no_lag_but_causal_filter_does():
    x = tone(15)
    base = dict(low_cut=0, high_cut=20, order=4, notch_on=False)

    def lag(y):
        mid = slice(len(x) // 4, -len(x) // 4)
        scores = {s: np.dot(np.roll(x, s)[mid], y[mid]) for s in range(-8, 9)}
        return max(scores, key=scores.get)

    assert lag(apply_filter(x, FilterParams(zero_phase=True, **base), FS)) == 0
    assert lag(apply_filter(x, FilterParams(zero_phase=False, **base), FS)) >= 1


def test_frequency_response_matches_theory_and_measurement():
    causal = no_notch(low_cut=0, high_cut=20, order=4, zero_phase=False)
    f, db = frequency_response(causal, FS)
    assert np.interp(20, f, db) == pytest.approx(-3.01, abs=0.1)  # Butterworth -3 dB at cutoff

    zero = no_notch(low_cut=0, high_cut=20, order=4, zero_phase=True)
    f, db = frequency_response(zero, FS)
    assert np.interp(20, f, db) == pytest.approx(-6.02, abs=0.2)  # filtfilt squares the response

    measured = rms_mid(apply_filter(tone(30), causal, FS)) / rms_mid(tone(30))
    predicted = 10 ** (np.interp(30, *frequency_response(causal, FS)) / 20)
    assert measured == pytest.approx(predicted, rel=0.05)


# ----------------------------------------------------------------- validation


def test_invalid_parameters_are_rejected():
    assert validate_params(FilterParams(), FS) == []
    assert validate_params(FilterParams(low_cut=40, high_cut=10), FS)
    assert validate_params(FilterParams(low_cut=130), FS)  # above Nyquist
    assert validate_params(FilterParams(notch_freq=200), FS)
    assert validate_params(FilterParams(order=0), FS)
    with pytest.raises(ValueError):
        design_stages(FilterParams(low_cut=40, high_cut=10), FS)


def test_too_short_signal_for_zero_phase_gives_clear_error():
    with pytest.raises(ValueError, match="too short"):
        apply_filter(np.zeros(50), FilterParams(family="FIR (Hamming)", fir_taps=501), FS)


def test_diagnostics_flag_risky_settings():
    risky = FilterParams(low_cut=5, high_cut=0, notch_on=False, notch_freq=50)  # 50 Hz inside passband
    msgs = " ".join(m for _, m in diagnostics(risky, FS))
    assert "slow cortical" in msgs
    assert "Mains hum will pass" in msgs

    # With a 40 Hz low-pass the 50 Hz line is already outside the passband: no hum warning.
    safe = " ".join(m for _, m in diagnostics(FilterParams(notch_on=False), FS))
    assert "Mains hum" not in safe


# ----------------------------------------------------------------------- data


def test_synthetic_data_is_deterministic_and_hum_is_removed_by_notch():
    a, b = generate_synthetic(), generate_synthetic()
    assert a.data.shape == (32, 5000) and np.array_equal(a.data, b.data)
    assert a.ch_names == list(MONTAGE_32)
    assert generate_synthetic(n_channels=4).ch_names == ["Fz", "Cz", "Pz", "Oz"]
    for bad in (0, 33, 2.5, -1):
        with pytest.raises(ValueError):
            generate_synthetic(n_channels=bad)

    x = a.data[0]
    y = apply_filter(x, FilterParams(low_cut=0, high_cut=0, notch_on=True), FS)
    f, p0 = compute_psd(x, FS)
    _, p1 = compute_psd(y, FS)
    assert band_power(f, p1, 49, 51) < 0.05 * band_power(f, p0, 49, 51)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8, 10, 16, 24, 31])
def test_any_channel_count_up_to_32(n):
    rec = generate_synthetic(duration=3.0, n_channels=n)
    assert rec.data.shape == (n, int(3.0 * FS))
    assert len(rec.ch_names) == n == len(set(rec.ch_names))
    assert set(rec.ch_names) <= set(MONTAGE_32)
    assert np.isfinite(rec.data).all()


def test_smaller_setups_keep_a_useful_spread_of_electrodes():
    eight = generate_synthetic(duration=3.0, n_channels=8).ch_names
    assert {"Oz", "Fp1", "Fp2", "T7", "T8"} <= set(eight)  # back (alpha), front (blinks), temples (muscle)
    # each smaller setup is a subset of the next one up
    assert set(generate_synthetic(duration=3.0, n_channels=12).ch_names) >= set(eight)


def test_csv_and_npy_upload_roundtrip():
    rec = generate_synthetic(duration=10)
    from_csv = load_uploaded("x.csv", record_to_csv(rec))
    assert from_csv.fs == pytest.approx(FS, rel=1e-3)
    assert from_csv.ch_names == rec.ch_names
    assert np.allclose(from_csv.data, rec.data, atol=1e-5)

    buf = io.BytesIO()
    np.save(buf, rec.data.T)  # samples x channels is auto-detected
    from_npy = load_uploaded("x.npy", buf.getvalue(), fs=FS)
    assert from_npy.data.shape == rec.data.shape

    with pytest.raises(ValueError):
        load_uploaded("x.txt", b"nope")


# --------------------------------------------------------------------- export


def test_exported_script_reproduces_the_filter_exactly():
    p = FilterParams(family="Chebyshev I", low_cut=2, high_cut=35, order=3, ripple_db=0.5,
                     notch_on=True, notch_freq=50, zero_phase=False)
    module = types.ModuleType("exported_filter")
    sys.modules[module.__name__] = module
    exec(compile(standalone_script(p, FS), "exported_filter.py", "exec"), module.__dict__)

    x = generate_synthetic(duration=10).data[1]
    assert np.allclose(module.apply_filter(x, module.PARAMS, module.FS), apply_filter(x, p, FS))


def test_32_channel_demo_has_realistic_topography():
    rec = generate_synthetic()
    f, idx = None, {n: i for i, n in enumerate(rec.ch_names)}
    alpha, blink = {}, {}
    for n in ("Oz", "Fz", "Fp1"):
        x = rec.data[idx[n]]
        f, p = compute_psd(x, FS)
        alpha[n] = band_power(f, p, 8, 13)
        blink[n] = np.abs(x - np.median(x)).max()
    assert alpha["Oz"] > alpha["Fz"]    # alpha is posterior
    assert blink["Fp1"] > blink["Fz"] * 0.9  # blinks are frontal
