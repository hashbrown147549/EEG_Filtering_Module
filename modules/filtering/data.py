"""Sample data generation and loading of user files."""

import io
import os
import tempfile
from dataclasses import dataclass

import numpy as np
from scipy import signal

MAX_CHANNELS = 32
MAX_SECONDS = 120.0

# Approximate scalp position of each electrode: (x, y) with x = left(-)/right(+) and
# y = back(-)/front(+), both scaled to about -1..1. Used to give each synthetic channel a
# realistic mix of alpha (strongest at the back), blinks (strongest at the front) and
# muscle noise (strongest over the temples).
MONTAGE_32 = {
    "Fp1": (-0.3, 0.95), "Fp2": (0.3, 0.95),
    "AF3": (-0.3, 0.75), "AF4": (0.3, 0.75),
    "F7": (-0.8, 0.5), "F3": (-0.4, 0.5), "Fz": (0.0, 0.5), "F4": (0.4, 0.5), "F8": (0.8, 0.5),
    "FC5": (-0.65, 0.25), "FC1": (-0.2, 0.25), "FC2": (0.2, 0.25), "FC6": (0.65, 0.25),
    "T7": (-1.0, 0.0), "C3": (-0.5, 0.0), "Cz": (0.0, 0.0), "C4": (0.5, 0.0), "T8": (1.0, 0.0),
    "CP5": (-0.65, -0.25), "CP1": (-0.2, -0.25), "CP2": (0.2, -0.25), "CP6": (0.65, -0.25),
    "P7": (-0.8, -0.5), "P3": (-0.4, -0.5), "Pz": (0.0, -0.5), "P4": (0.4, -0.5), "P8": (0.8, -0.5),
    "PO3": (-0.3, -0.75), "PO4": (0.3, -0.75),
    "O1": (-0.3, -1.0), "Oz": (0.0, -1.0), "O2": (0.3, -1.0),
}
MONTAGE_4 = ["Fz", "Cz", "Pz", "Oz"]

# Order in which electrodes are added when fewer than 32 channels are wanted, so any count keeps a sensible spread:
# the midline first (alpha at the back), then the front (blinks), the temples (muscle), and so on.
ELECTRODE_PRIORITY = [
    "Oz", "Fz", "Cz", "Pz",
    "Fp1", "Fp2", "T7", "T8",
    "C3", "C4", "O1", "O2",
    "F3", "F4", "P3", "P4",
    "F7", "F8", "P7", "P8",
    "FC1", "FC2", "CP1", "CP2",
    "AF3", "AF4", "PO3", "PO4",
    "FC5", "FC6", "CP5", "CP6",
]
assert sorted(ELECTRODE_PRIORITY) == sorted(MONTAGE_32)


def montage_names(n_channels):
    """Electrode names for a setup of 1 to 32 channels (4 = Fz, Cz, Pz, Oz; 32 = the full layout)."""
    if isinstance(n_channels, bool) or int(n_channels) != n_channels or not 1 <= n_channels <= len(MONTAGE_32):
        raise ValueError(f"n_channels must be a whole number from 1 to {len(MONTAGE_32)}.")
    n = int(n_channels)
    if n == 4:
        return list(MONTAGE_4)
    chosen = set(ELECTRODE_PRIORITY[:n])
    return [name for name in MONTAGE_32 if name in chosen]  # front-to-back scalp order


@dataclass
class EEGRecord:
    data: np.ndarray        # (n_channels, n_samples), microvolts
    fs: float               # Hz
    ch_names: list
    source: str

    @property
    def duration(self):
        return self.data.shape[1] / self.fs


def _finalize(data, fs, names, source):
    data = np.atleast_2d(np.asarray(data, dtype=float))
    if data.ndim != 2:
        raise ValueError("Expected a 2-D array (channels x samples).")
    if fs is None or fs <= 0:
        raise ValueError("A positive sampling rate is required.")
    data = np.nan_to_num(data[:MAX_CHANNELS, : int(MAX_SECONDS * fs)])
    if data.shape[1] < 2 * fs:
        raise ValueError("Recording must be at least 2 seconds long.")
    names = list(names)[: data.shape[0]]
    names += [f"Ch{i + 1}" for i in range(len(names), data.shape[0])]
    return EEGRecord(data, float(fs), names, source)


def _pink_noise(n, rng):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return x / x.std()


def generate_synthetic(duration=20.0, fs=250.0, line_freq=50.0, noise_level=1.0, seed=7, n_channels=32):
    """EEG-like signal (1 to 32 channels of the 10-20 setup) with known, removable artifacts.

    Contains: theta/alpha/beta rhythms (the 'brain' part), 1/f background,
    slow drift (<0.5 Hz), mains hum plus harmonic, eye blinks (frontal),
    and high-frequency muscle (EMG) noise. Alpha is strongest over the back of the head,
    blinks over the front and muscle noise over the temples, as in real recordings.
    """
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    t = np.arange(n) / fs
    names = montage_names(n_channels)
    blink_times = np.linspace(0.15 * duration, 0.85 * duration, 3)
    hp = signal.butter(4, 60, "highpass", output="sos", fs=fs)

    data = np.zeros((len(names), n))
    for i, name in enumerate(names):
        cx, cy = MONTAGE_32[name]
        alpha_gain = float(np.clip(0.6 - 0.8 * cy, 0.2, 1.5))
        blink_gain = float(min(1.8, np.exp((cy - 0.5) / 0.5)))
        emg_gain = 1.0 + 1.5 * max(0.0, abs(cx) - 0.5) / 0.5
        ph = rng.uniform(0, 2 * np.pi, 6)
        envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 0.15 * t + ph[0])
        x = 6 * alpha_gain * envelope * np.sin(2 * np.pi * 10 * t + ph[1])
        x += 2.0 * np.sin(2 * np.pi * 6 * t + ph[2])
        x += 1.5 * np.sin(2 * np.pi * 20 * t + ph[3])
        x += 8 * _pink_noise(n, rng)
        x += 25 * np.sin(2 * np.pi * 0.1 * t + ph[4]) + 15 * np.sin(2 * np.pi * 0.3 * t + ph[5])
        x += 6 * noise_level * np.sin(2 * np.pi * line_freq * t + ph[0])
        if 2 * line_freq < fs / 2:
            x += 2 * noise_level * np.sin(2 * np.pi * 2 * line_freq * t + ph[1])
        x += signal.sosfilt(hp, 1.5 * noise_level * rng.standard_normal(n)) * 3 * emg_gain
        for tb in blink_times:
            x += 80 * blink_gain * np.exp(-0.5 * ((t - tb) / 0.12) ** 2)
        data[i] = x
    return EEGRecord(data, float(fs), names, f"synthetic, {len(names)} channels (mains {line_freq:g} Hz)")


def record_to_csv(record):
    """CSV bytes (time column + one column per channel) for the demo download."""
    t = np.arange(record.data.shape[1]) / record.fs
    table = np.column_stack([t, record.data.T])
    header = ",".join(["time"] + list(record.ch_names))
    buf = io.StringIO()
    np.savetxt(buf, table, delimiter=",", header=header, comments="", fmt="%.6f")
    return buf.getvalue().encode()


def _from_csv(raw, fs, name):
    import pandas as pd

    df = pd.read_csv(io.BytesIO(raw)).select_dtypes(include=[np.number])
    time_col = next(
        (c for c in df.columns if str(c).strip().lower() in ("time", "t", "timestamp", "time_s")),
        None,
    )
    if time_col is not None:
        dt = float(np.median(np.diff(df[time_col].to_numpy())))
        if dt <= 0:
            raise ValueError("Time column must be increasing (seconds).")
        fs = 1.0 / dt
        df = df.drop(columns=[time_col])
    if df.shape[1] == 0:
        raise ValueError("No numeric channel columns found.")
    return _finalize(df.to_numpy().T, fs, [str(c) for c in df.columns], name)


def _from_npy(raw, fs, name):
    arr = np.load(io.BytesIO(raw), allow_pickle=False)
    arr = np.atleast_2d(arr)
    if arr.shape[0] > arr.shape[1]:  # looks like samples x channels
        arr = arr.T
    return _finalize(arr, fs, [f"Ch{i + 1}" for i in range(arr.shape[0])], name)


def _from_mne_file(raw_bytes, suffix, name):
    import mne

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "upload" + suffix)
        with open(path, "wb") as fh:
            fh.write(raw_bytes)
        reader = mne.io.read_raw_edf if suffix == ".edf" else mne.io.read_raw_fif
        raw = reader(path, preload=True, verbose="ERROR")
    if len(mne.pick_types(raw.info, eeg=True)) > 0:
        raw.pick("eeg")
    return _finalize(raw.get_data() * 1e6, raw.info["sfreq"], raw.ch_names, name)


def load_uploaded(name, raw_bytes, fs=None):
    """Load a user file. CSV: columns = channels. NPY: channels x samples."""
    suffix = os.path.splitext(name)[1].lower()
    if suffix == ".csv":
        return _from_csv(raw_bytes, fs, name)
    if suffix == ".npy":
        return _from_npy(raw_bytes, fs, name)
    if suffix in (".edf", ".fif"):
        return _from_mne_file(raw_bytes, suffix, name)
    raise ValueError(f"Unsupported file type '{suffix}'. Use CSV, NPY, EDF or FIF.")


def load_eegbci(subject=1, run=1, n_channels=32):
    """PhysioNet EEG Motor Movement/Imagery recording via MNE (downloads ~3 MB).

    Run 1 = eyes-open baseline, run 2 = eyes-closed (stronger alpha).
    Recorded in the US, so mains hum is at 60 Hz. The 64-channel recording is cut down
    to the same 1 to 32 electrodes as the synthetic demo.
    """
    import mne
    from mne.datasets import eegbci

    path = eegbci.load_data(subject, [run], verbose="ERROR")[0]
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    raw.rename_channels(lambda n: n.strip(".").upper().replace("Z", "z").replace("FP", "Fp"))
    wanted = [c for c in montage_names(n_channels) if c in raw.ch_names] or raw.ch_names[:n_channels]
    raw.pick(wanted)
    raw.reorder_channels(wanted)
    return _finalize(raw.get_data() * 1e6, raw.info["sfreq"], raw.ch_names, f"PhysioNet EEGBCI S{subject} R{run}")


_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}  # older 10-20 names


def known_positions(ch_names):
    """Scalp (x, y) of every channel whose name is a known 10-20 electrode.

    Returns (coords, idx): an (n, 2) array and the matching channel indices.
    """
    lookup = {k.upper(): v for k, v in MONTAGE_32.items()}
    coords, idx = [], []
    for i, name in enumerate(ch_names):
        key = name.strip().upper()
        key = _ALIASES.get(key, key)
        if key in lookup:
            coords.append(lookup[key])
            idx.append(i)
    return np.array(coords, dtype=float).reshape(-1, 2), np.array(idx, dtype=int)
