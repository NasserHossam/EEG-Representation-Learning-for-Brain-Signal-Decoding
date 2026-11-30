"""Step 2: clean, standardize and window the sentence EEG; compute signal-quality metrics.

Input : data/extracted/*.pkl  (sentence EEG at 200 Hz, already cleaned by the ZuCo authors with Automagic + ICA)
Output: data/processed/eeg.npy   float16 (N, 105, 800)   4 s window from sentence onset, robust-z per subject
        data/processed/meta.csv  one row per sentence: subject, dataset, text, duration, quality metrics, split

Our preprocessing, per sentence:
  1. NaN -> 0, linear detrend per channel
  2. 0.5-45 Hz band-pass (4th order Butterworth, zero phase) to remove drift, 50 Hz line noise and muscle tail
  3. common average reference
  4. first 4 s from sentence onset; shorter sentences are zero-padded (the duration-only control measures how much
     the padding / reading time alone explains)
Per subject: each channel is robust-z scored with the subject's median / IQR over all its sentences, then clipped
to +-8. This removes subject-specific gain differences (unsupervised, uses no labels).

Quality metrics (computed before scaling, relative to the subject's own typical values):
  hf_ratio      20-45 Hz power / 1-45 Hz power   (muscle artefact)
  line_ratio    48-52 Hz power / 1-45 Hz power   (line noise in the stored data, before our filter)
  amp_z         max |amplitude| / subject median channel std
  bad_ch_frac   channels whose std is < 0.2x or > 4x the sentence's median channel std
  omission      eye-tracking omission rate (from ZuCo)
quality = 1 - mean percentile rank of these five metrics (1 = cleanest sentence, 0 = noisiest)
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, detrend, sosfiltfilt, welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import EXTRACTED, FS, N_CH, PROCESSED, WINDOW_S  # noqa: E402

WIN = FS * WINDOW_S
SOS = butter(4, [0.5, 45], btype="band", fs=FS, output="sos")
MIN_DUR = 0.5   # seconds; shorter "sentences" are recording glitches


def band_ratio(x, lo, hi, ref=(1, 45)):
    f, p = welch(x, fs=FS, nperseg=min(256, x.shape[1]), axis=1)
    p = p.mean(0)
    return p[(f >= lo) & (f <= hi)].sum() / (p[(f >= ref[0]) & (f <= ref[1])].sum() + 1e-12)


def clean_sentence(raw):
    x = np.nan_to_num(raw.astype(np.float64))
    x = detrend(x, axis=1)
    q = {"line_ratio": band_ratio(x, 48, 52), "hf_ratio": band_ratio(x, 20, 45)}
    padlen = min(3 * 13, x.shape[1] - 1)
    x = sosfiltfilt(SOS, x, axis=1, padlen=padlen)
    x = x - x.mean(0, keepdims=True)
    sd = x.std(1)
    med = np.median(sd) + 1e-9
    q["bad_ch_frac"] = float(((sd < 0.2 * med) | (sd > 4 * med)).mean())
    out = np.zeros((x.shape[0], WIN), np.float32)
    n = min(WIN, x.shape[1])
    out[:, :n] = x[:, :n]
    return out, n, q


def main():
    rows, arrays = [], []
    for pkl in sorted(EXTRACTED.glob("*.pkl")):
        sents = pickle.load(open(pkl, "rb"))
        subj_rows, subj_x = [], []
        for s in sents:
            if s["eeg"] is None or s["dur_s"] < MIN_DUR or s["eeg"].shape[0] != N_CH:
                continue
            x, n, q = clean_sentence(s["eeg"])
            subj_x.append(x)
            subj_rows.append({"subject": s["subject"], "dataset": s["dataset"], "sent_idx": s["sent_idx"],
                              "text": s["text"], "dur_s": s["dur_s"], "n_valid": n, "omission": s["omission"],
                              "nan_frac": s["nan_frac"], **q})
        if not subj_x:
            continue
        X = np.stack(subj_x)
        # subject-level robust scaling per channel (only over the valid, non-padded samples)
        valid = np.zeros(X.shape[::2], bool)
        for i, r in enumerate(subj_rows):
            valid[i, : r["n_valid"]] = True
        vals = X.transpose(1, 0, 2)[:, valid]                      # (C, total valid samples)
        med = np.median(vals, axis=1)[None, :, None]
        iqr = (np.percentile(vals, 75, axis=1) - np.percentile(vals, 25, axis=1))[None, :, None] / 1.349 + 1e-6
        typical_sd = float(np.median(iqr))
        for i, r in enumerate(subj_rows):
            r["amp_z"] = float(np.abs(X[i, :, : r["n_valid"]]).max() / typical_sd)
        X = (X - med) / iqr
        X[~np.broadcast_to(valid[:, None, :], X.shape)] = 0.0
        X = np.clip(X, -8, 8)
        arrays.append(X.astype(np.float16))
        rows += subj_rows
        print(f"{pkl.stem}: {len(subj_rows)} sentences kept", flush=True)

    meta = pd.DataFrame(rows)
    om = meta["omission"].fillna(meta["omission"].median())
    ranks = pd.concat([meta[c].rank(pct=True) for c in ["hf_ratio", "line_ratio", "amp_z", "bad_ch_frac"]]
                      + [om.rank(pct=True)], axis=1)
    meta["quality"] = 1 - ranks.mean(1)
    meta["text_id"] = pd.factorize(meta["text"].str.strip().str.lower())[0]
    np.save(PROCESSED / "eeg.npy", np.concatenate(arrays))
    meta.to_csv(PROCESSED / "meta.csv", index=False)
    print(f"saved {len(meta)} sentences from {meta.subject.nunique()} subjects, "
          f"{meta.text_id.nunique()} unique sentences")


if __name__ == "__main__":
    main()
