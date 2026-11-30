"""Controlled signal-quality degradations, applied to preprocessed (robust-z) EEG of shape (N, C, T).

Only the valid (non-padded) part of each sentence is changed, so the degradations never alter sentence length.
Each condition is reproducible (fixed seed per condition).
"""
import zlib

import numpy as np
from scipy.signal import butter, sosfiltfilt

from paths import FS

_SOS_EMG = butter(4, [20, 45], btype="band", fs=FS, output="sos")

# name -> (kind, level). Kept short because every condition costs a full CBraMod pass on the test set.
CONDITIONS = {
    "clean": ("none", 0),
    "white_snr5": ("white", 5),        # Gaussian noise, signal-to-noise ratio in dB
    "white_snr0": ("white", 0),
    "white_snr-5": ("white", -5),
    "chan_drop25": ("drop", 0.25),     # fraction of channels lost (flat, e.g. bridged / detached electrodes)
    "chan_drop50": ("drop", 0.50),
    "muscle_snr0": ("emg", 0),         # 20-45 Hz bursts on 30% of channels (muscle artefact)
    "line_50hz": ("line", 1.0),        # 50 Hz sinusoid, amplitude = 1 x signal std
}


def _valid_mask(x):
    return (np.abs(x).sum(1, keepdims=True) > 0)            # (N, 1, T): padded samples are all-zero


def degrade(x, kind, level, seed=0):
    x = np.asarray(x, np.float32)
    if kind == "none":
        return x.copy()
    rng = np.random.default_rng(seed)
    mask = _valid_mask(x)
    sig = np.sqrt((x ** 2).sum((1, 2), keepdims=True) / (mask.sum((1, 2), keepdims=True) * x.shape[1] + 1e-9))
    y = x.copy()
    if kind == "white":
        y += rng.standard_normal(x.shape).astype(np.float32) * sig * 10 ** (-level / 20)
    elif kind == "drop":
        n_drop = int(round(level * x.shape[1]))
        for i in range(x.shape[0]):
            y[i, rng.choice(x.shape[1], n_drop, replace=False)] = 0.0
    elif kind == "emg":
        n = rng.standard_normal(x.shape).astype(np.float32)
        n = sosfiltfilt(_SOS_EMG, n, axis=2).astype(np.float32)
        n /= n.std((1, 2), keepdims=True) + 1e-9
        env = (rng.random((x.shape[0], 1, x.shape[2] // FS + 1)) < 0.5).repeat(FS, 2)[..., : x.shape[2]]
        chans = rng.random((x.shape[0], x.shape[1], 1)) < 0.3
        y += n * env * chans * sig * 10 ** (-level / 20) * 2
    elif kind == "line":
        t = np.arange(x.shape[2]) / FS
        phase = rng.uniform(0, 2 * np.pi, (x.shape[0], x.shape[1], 1))
        y += (level * sig * np.sin(2 * np.pi * 50 * t + phase)).astype(np.float32)
    else:
        raise ValueError(kind)
    return (y * mask).astype(np.float32)


def degrade_condition(x, name, seed=0):
    kind, level = CONDITIONS[name]
    return degrade(x, kind, level, seed=seed + zlib.crc32(name.encode()) % 1000)


def random_degrade(x, seed=0):
    """Mixed degradations for augmentation: each sentence gets one random non-clean condition (or stays clean)."""
    rng = np.random.default_rng(seed)
    names = list(CONDITIONS)
    pick = rng.integers(0, len(names), x.shape[0])
    out = np.empty_like(x, dtype=np.float32)
    for j, nm in enumerate(names):
        idx = np.where(pick == j)[0]
        if len(idx):
            out[idx] = degrade(x[idx], *CONDITIONS[nm], seed=seed * 31 + j)
    return out
