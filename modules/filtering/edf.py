"""Minimal EDF writer (numpy only), so filtered EEG can be opened in MNE, EDFbrowser, EEGLAB, etc.

Format: classic EDF, 16-bit samples, one data record per second (or per `spr` samples when the
sampling rate is not a whole number). Each channel gets its own physical range, so the 16-bit
quantisation error is at most (2 * peak amplitude) / 65535 per channel, well below EEG noise.
"""

import re
from datetime import datetime

import numpy as np

DIG_MIN, DIG_MAX = -32768, 32767


def _ascii(text, width):
    text = re.sub(r"[^\x20-\x7e]", "?", str(text))
    return text[:width].ljust(width).encode("ascii")


def _num(value, width):
    """Number as a fixed-width ASCII field, keeping as many digits as fit."""
    for digits in range(8, -1, -1):
        s = f"{value:.{digits}f}"
        if len(s) <= width:
            return s.ljust(width).encode("ascii")
    return str(int(round(value)))[:width].ljust(width).encode("ascii")


def filter_description(params):
    """Short ASCII summary of the filter, stored in the EDF 'prefiltering' field."""
    parts = [params.family if params.family != "FIR (Hamming)" else f"FIR {params.fir_taps} taps"]
    if params.low_cut > 0:
        parts.append(f"HP {params.low_cut:g}Hz")
    if params.high_cut > 0:
        parts.append(f"LP {params.high_cut:g}Hz")
    if params.notch_on:
        parts.append(f"Notch {params.notch_freq:g}Hz Q{params.notch_q:g}")
    parts.append("zero-phase" if params.zero_phase else "causal")
    return " ".join(parts)


def to_edf_bytes(data, fs, ch_names, prefilter="", recording="BCI filtering module"):
    """Encode `data` (channels x samples, microvolts) as EDF bytes."""
    data = np.atleast_2d(np.asarray(data, dtype=float))
    ns, n = data.shape
    if ns == 0 or n == 0:
        raise ValueError("Nothing to export: the recording is empty.")
    if ns > 9999 or len(ch_names) != ns:
        raise ValueError("Channel names must match the number of channels (max 9999).")
    if not np.all(np.isfinite(data)):
        raise ValueError("The data contains NaN or infinite values and cannot be written as EDF.")

    spr = max(1, int(round(fs)))                 # samples per data record (one second)
    record_dur = spr / fs                        # exactly 1.0 for whole-number sampling rates
    n_rec = int(np.ceil(n / spr))
    if n_rec * spr > n:                          # pad the last record with the final value
        data = np.pad(data, ((0, 0), (0, n_rec * spr - n)), mode="edge")

    # per-channel symmetric physical range (1 % headroom) and the matching digital scaling
    pmax = np.array([float(_num(max(np.abs(ch).max() * 1.01, 1e-3), 8)) for ch in data])
    pmax = np.maximum(pmax, np.abs(data).max(axis=1))  # field rounding must never clip
    pmax = np.array([float(_num(np.ceil(v * 1000) / 1000, 8)) for v in pmax])
    gain = (DIG_MAX - DIG_MIN) / (2 * pmax)
    dig = np.clip(np.round((data + pmax[:, None]) * gain[:, None] + DIG_MIN), DIG_MIN, DIG_MAX).astype("<i2")

    now = datetime.now()
    head = b"".join([
        _ascii("0", 8),
        _ascii("X X X X", 80),
        _ascii(f"Startdate {now:%d-%b-%Y}".upper() + f" X X {recording}", 80),
        _ascii(now.strftime("%d.%m.%y"), 8),
        _ascii(now.strftime("%H.%M.%S"), 8),
        _ascii(str(256 + 256 * ns), 8),
        _ascii("", 44),
        _ascii(str(n_rec), 8),
        _num(record_dur, 8),
        _ascii(str(ns), 4),
    ])
    sig = b"".join(
        [_ascii(nm, 16) for nm in ch_names]
        + [_ascii("EEG electrode", 80)] * ns
        + [_ascii("uV", 8)] * ns
        + [_num(-v, 8) for v in pmax]
        + [_num(v, 8) for v in pmax]
        + [_num(DIG_MIN, 8)] * ns
        + [_num(DIG_MAX, 8)] * ns
        + [_ascii(prefilter, 80)] * ns
        + [_ascii(str(spr), 8)] * ns
        + [_ascii("", 32)] * ns
    )
    # data records: record r holds samples [r*spr, (r+1)*spr) of every channel, channel after channel
    body = dig.reshape(ns, n_rec, spr).transpose(1, 0, 2).tobytes()
    return head + sig + body


def read_edf_bytes(raw):
    """Tiny reader for files written by `to_edf_bytes` (used by the tests): returns (data_uV, fs, names)."""
    ns = int(raw[252:256])
    n_rec, dur = int(raw[236:244]), float(raw[244:252])
    off = 256

    def field(width):
        nonlocal off
        out = [raw[off + i * width: off + (i + 1) * width].decode().strip() for i in range(ns)]
        off += ns * width
        return out

    names = field(16); field(80); field(8)
    pmin, pmax, dmin, dmax = ([float(v) for v in field(8)] for _ in range(4))
    field(80)
    spr = [int(v) for v in field(8)]; field(32)
    flat = np.frombuffer(raw, dtype="<i2", offset=off).reshape(n_rec, ns, spr[0])
    dig = flat.transpose(1, 0, 2).reshape(ns, -1).astype(float)
    pmin, pmax, dmin, dmax = (np.array(v)[:, None] for v in (pmin, pmax, dmin, dmax))
    return (dig - dmin) * (pmax - pmin) / (dmax - dmin) + pmin, spr[0] / dur, names
