"""Step 1: pull the sentence-level EEG out of a ZuCo resultsXXX_NR.mat file.

ZuCo 1.0 files are MATLAB v7 (read with scipy), ZuCo 2.0 files are MATLAB v7.3 / HDF5 (read with h5py).
For every sentence we keep:
  text       the sentence that was read
  eeg        rawData (105 channels, authors' Automagic/ICA-cleaned), resampled 500 -> 200 Hz, float16
  dur_s      reading time of the sentence in seconds
  omission   eye-tracking omission rate (fraction of words not fixated; a recording-quality proxy)
  band       the authors' sentence-level band power features (t1 t2 a1 a2 b1 b2 g1 g2) x 105 channels
Sentences the authors marked as missing (rawData = NaN) are kept with eeg = None so that indices stay aligned.

Usage:  python src/extract_zuco.py data/raw/resultsZAB_NR.mat [more files ...]
"""
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import EXTRACTED, FS, FS_RAW  # noqa: E402

BANDS = ["mean_t1", "mean_t2", "mean_a1", "mean_a2", "mean_b1", "mean_b2", "mean_g1", "mean_g2"]


def _resample(raw):
    raw = np.asarray(raw, dtype=np.float64)
    raw = np.nan_to_num(raw, nan=0.0)
    return resample_poly(raw, FS, FS_RAW, axis=1).astype(np.float16)


def _sentence_record(text, raw, omission, band):
    ok = isinstance(raw, np.ndarray) and raw.ndim == 2 and raw.shape[1] > 10
    return {
        "text": str(text).strip(),
        "eeg": _resample(raw) if ok else None,
        "dur_s": raw.shape[1] / FS_RAW if ok else np.nan,
        "nan_frac": float(np.isnan(raw).mean()) if ok else np.nan,
        "omission": float(omission) if np.ndim(omission) == 0 and omission is not None else np.nan,
        "band": band,
    }


def read_v7(path):
    import scipy.io as sio
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    out = []
    for s in m["sentenceData"]:
        raw = s.rawData
        band = None
        if isinstance(raw, np.ndarray):
            try:
                band = np.stack([np.asarray(getattr(s, b), dtype=np.float32) for b in BANDS])
            except Exception:
                band = None
        om = s.omissionRate if np.ndim(s.omissionRate) == 0 else np.nan
        out.append(_sentence_record(s.content, raw, om, band))
    return out


def read_v73(path):
    import h5py
    out = []
    with h5py.File(path, "r") as f:
        sd = f["sentenceData"]
        n = sd["content"].shape[0] * sd["content"].shape[1]
        refs = {k: np.asarray(sd[k]).reshape(-1) for k in ["content", "rawData", "omissionRate"] + BANDS}

        def get(k, i):
            return np.asarray(f[refs[k][i]])

        for i in range(n):
            text = "".join(chr(c) for c in get("content", i).reshape(-1))
            raw = get("rawData", i)
            if raw.ndim == 2 and min(raw.shape) > 1:
                raw = raw.T                                   # HDF5 stores MATLAB arrays transposed
                if raw.shape[0] != 105 and raw.shape[1] == 105:
                    raw = raw.T
                band = np.stack([get(b, i).reshape(-1).astype(np.float32) for b in BANDS])
            else:
                raw, band = np.nan, None
            om = get("omissionRate", i).reshape(-1)
            out.append(_sentence_record(text, raw, om[0] if om.size == 1 else np.nan, band))
    return out


def extract(path):
    path = Path(path)
    subject = path.stem.replace("results", "").replace("_NR", "")
    dataset = "ZuCo1" if subject.startswith("Z") else "ZuCo2"
    with open(path, "rb") as fh:
        is_hdf5 = b"MATLAB 7.3" in fh.read(128)
    sents = read_v73(path) if is_hdf5 else read_v7(path)
    for i, s in enumerate(sents):
        s.update(subject=subject, dataset=dataset, sent_idx=i)
    dst = EXTRACTED / f"{subject}.pkl"
    with open(dst, "wb") as fh:
        pickle.dump(sents, fh, protocol=pickle.HIGHEST_PROTOCOL)
    n_ok = sum(s["eeg"] is not None for s in sents)
    print(f"{subject} ({dataset}): {len(sents)} sentences, {n_ok} with EEG -> {dst.name}")
    return dst


if __name__ == "__main__":
    for p in sys.argv[1:]:
        extract(p)
