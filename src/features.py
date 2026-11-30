"""Step 3: EEG representations.

Methods
  duration      reading time only (3 numbers)                                  confound control, no EEG
  bandpower     log Welch power in delta/theta/alpha/beta/gamma per channel    classic hand-crafted baseline (525-d)
  cbramod       pretrained CBraMod, frozen                                     foundation-model representation
  cbramod_ssl   CBraMod after self-supervised masked-reconstruction on ZuCo    ZuCo-adapted representation
  cbramod_dn    CBraMod after denoising masked reconstruction on ZuCo          quality-aware SSL variant (step 5)
Each method can be run on the real EEG, on a degraded copy (see degrade.py) or on the noise-input control
(Gaussian noise with exactly the same valid length as the real sentence, so only the EEG content is removed).

Output: data/features/<method>__<condition>.npz with arrays  idx (row numbers in meta.csv)  and  F (features)

Usage:  python src/features.py --methods bandpower cbramod --conditions clean noise --rows all
        python src/features.py --methods cbramod --conditions white_snr0 chan_drop50 --rows test
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import welch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cbramod import CBraMod, load_cbramod, pool_tokens  # noqa: E402
from common import load_eeg, load_meta  # noqa: E402
from degrade import CONDITIONS, degrade_condition, random_degrade  # noqa: E402
from paths import CBRAMOD_SSL, CBRAMOD_WEIGHTS, FEATURES, FS, MODELS, N_PATCH  # noqa: E402

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
CB_SCALE = 0.2          # robust-z EEG -> CBraMod input scale (pretraining data was in units of 100 uV)
torch.set_num_threads(4)


def n_valid_of(x):
    v = np.abs(x).sum(1) > 0                                # (N, T)
    return np.where(v.any(1), v.shape[1] - np.argmax(v[:, ::-1], axis=1), 0)


def feat_duration(x, meta_rows):
    d = meta_rows["dur_s"].to_numpy()
    return np.stack([d, np.log(d), np.minimum(d, 4.0)], 1).astype(np.float32)


def feat_bandpower(x, meta_rows=None):
    nv = n_valid_of(x)
    out = np.zeros((len(x), x.shape[1] * len(BANDS)), np.float32)
    for i in range(len(x)):
        seg = x[i, :, : max(nv[i], 64)].astype(np.float64)
        f, p = welch(seg, fs=FS, nperseg=min(200, seg.shape[1]), axis=1)
        out[i] = np.log(np.stack([p[:, (f >= lo) & (f < hi)].mean(1) for lo, hi in BANDS], 1) + 1e-8).ravel()
    return out


def feat_quality(x, meta_rows=None):
    """Signal-quality descriptors measured on the (possibly degraded) input itself, so they are also available for
    a degraded test signal: high-frequency ratio, 45-55 Hz ratio, max |z|, fraction of flat / extreme channels,
    fraction of samples beyond |z| > 5."""
    nv = n_valid_of(x)
    out = np.zeros((len(x), 5), np.float32)
    for i in range(len(x)):
        seg = x[i, :, : max(nv[i], 64)].astype(np.float64)
        f, p = welch(seg, fs=FS, nperseg=min(200, seg.shape[1]), axis=1)
        pm = p.mean(0)
        tot = pm[(f >= 1) & (f <= 70)].sum() + 1e-12
        sd = seg.std(1)
        med = np.median(sd) + 1e-9
        out[i] = [pm[(f >= 20) & (f <= 45)].sum() / tot, pm[(f >= 45) & (f <= 55)].sum() / tot,
                  np.abs(seg).max(), ((sd < 0.2 * med) | (sd > 4 * med)).mean(), (np.abs(seg) > 5).mean()]
    return out


def load_model(method):
    if method == "cbramod":
        return load_cbramod(CBRAMOD_WEIGHTS)
    path = {"cbramod_ssl": CBRAMOD_SSL, "cbramod_dn": MODELS / "cbramod_denoise_zuco.pth"}[method]
    m = CBraMod()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


@torch.inference_mode()
def feat_cbramod(x, model, bs=32):
    out = []
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(np.asarray(x[i:i + bs], np.float32) * CB_SCALE)
        xb = xb.reshape(xb.shape[0], xb.shape[1], N_PATCH, FS)
        out.append(pool_tokens(model.tokens(xb)).numpy())
    return np.concatenate(out).astype(np.float32)


def noise_like(x, seed=0):
    rng = np.random.default_rng(seed)
    nv = n_valid_of(x)
    z = rng.standard_normal(x.shape).astype(np.float32)
    z *= (np.arange(x.shape[2])[None, None, :] < nv[:, None, None])   # zero the padding, like the real input
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=["clean"])
    ap.add_argument("--rows", default="all", choices=["all", "test", "train"])
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()
    meta = load_meta()
    X = load_eeg()
    rows = {"all": np.arange(len(meta)), "test": np.where(meta.subj_split == "test")[0],
            "train": np.where(meta.subj_split != "test")[0]}[a.rows]
    for method in a.methods:
        model = load_model(method) if method.startswith("cbramod") else None
        for cond in a.conditions:
            dst = FEATURES / f"{method}__{cond}.npz"
            if dst.exists():
                print(f"[skip] {dst.name}")
                continue
            t, parts = time.time(), []
            for c0 in range(0, len(rows), a.chunk):
                r = rows[c0:c0 + a.chunk]
                x = np.asarray(X[r], np.float32)
                if cond == "noise":
                    x = noise_like(x, seed=c0)
                elif cond == "mix":                       # random degradation per sentence (augmentation)
                    x = random_degrade(x, seed=c0 + 1)
                elif cond != "clean":
                    x = degrade_condition(x, cond, seed=c0)
                if method == "duration":
                    parts.append(feat_duration(x, meta.iloc[r]))
                elif method == "bandpower":
                    parts.append(feat_bandpower(x))
                elif method == "quality":
                    parts.append(feat_quality(x))
                else:
                    parts.append(feat_cbramod(x, model))
                print(f"  {method}/{cond}: {min(c0 + a.chunk, len(rows))}/{len(rows)} "
                      f"({time.time() - t:.0f} s)", flush=True)
            np.savez(dst, idx=rows, F=np.concatenate(parts))
            print(f"saved {dst.name}  shape={np.concatenate(parts).shape}  {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    assert set(CONDITIONS) >= {"clean"}
    main()
