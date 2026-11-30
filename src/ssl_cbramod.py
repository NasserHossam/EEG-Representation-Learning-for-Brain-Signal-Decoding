"""Self-supervised adaptation of CBraMod to ZuCo (no labels, no text).

Objective = CBraMod's own pretraining objective: randomly mask 50% of the (channel, 1-s patch) tokens and
reconstruct the masked raw patches (MSE on masked, non-padded patches).
--denoise turns it into a quality-aware variant: the *input* is additionally corrupted with a random signal
degradation (white noise, channel loss, muscle bursts, line noise; see degrade.py) while the *target* stays the
clean patch, so the model learns to produce representations that ignore those artefacts.

Data: ZuCo 1.0 training subjects only (validation subject for early stopping). ZuCo 2.0 and all test subjects are
never seen, so applying the adapted model to ZuCo 2.0 is a genuine cross-dataset transfer test.
CPU budget: the bottom 8 of 12 transformer layers and the patch embedding stay frozen; only the top 4 layers and the
reconstruction head are trained.
Dropout is kept OFF during adaptation (model.eval()): with CBraMod's dropout active, the frozen pretrained layers
reconstruct ZuCo worse than predicting zero (MSE 0.071 vs 0.019 in eval mode; target variance 0.039), and training
against that degraded regime makes the eval-mode model worse. With dropout off the validation loss falls steadily.

Usage:  python src/ssl_cbramod.py [--denoise] [--minutes 60]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cbramod import load_cbramod  # noqa: E402
from common import load_eeg, load_meta  # noqa: E402
from degrade import random_degrade  # noqa: E402
from features import CB_SCALE  # noqa: E402
from paths import CBRAMOD_SSL, CBRAMOD_WEIGHTS, FS, LOGS, MODELS, N_PATCH  # noqa: E402

N_TRAIN_LAYERS = 4
MASK_RATIO = 0.5


def to_patches(x):
    x = torch.from_numpy(np.asarray(x, np.float32) * CB_SCALE)
    return x.reshape(x.shape[0], x.shape[1], N_PATCH, FS)


def ssl_loss(model, clean, corrupted, rng):
    valid = clean.abs().sum(-1) > 0                                  # (B, C, P) non-padded patches
    mask = (torch.from_numpy(rng.random(valid.shape) < MASK_RATIO) & valid).float()
    with torch.no_grad():                                            # frozen part
        h = model.patch_embedding(corrupted, mask)
        for layer in model.encoder.layers[: -N_TRAIN_LAYERS]:
            h = layer(h)
    for layer in model.encoder.layers[-N_TRAIN_LAYERS:]:
        h = layer(h)
    rec = model.proj_out(h)
    m = mask.bool()
    return ((rec[m] - clean[m]) ** 2).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--denoise", action="store_true")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    a = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    meta = load_meta()
    X = load_eeg()
    tr = np.where((meta.dataset == "ZuCo1") & (meta.subj_split == "train"))[0]
    va = np.where((meta.dataset == "ZuCo1") & (meta.subj_split == "val"))[0]
    va = np.random.default_rng(1).permutation(va)[:128]
    model = load_cbramod(CBRAMOD_WEIGHTS)
    for p in model.parameters():
        p.requires_grad = False
    params = list(model.encoder.layers[-N_TRAIN_LAYERS:].parameters()) + list(model.proj_out.parameters())
    for p in params:
        p.requires_grad = True
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    Xva = np.asarray(X[va], np.float32)
    Xva_in = random_degrade(Xva, seed=123) if a.denoise else Xva

    def val_loss():
        model.eval()
        vrng = np.random.default_rng(7)
        with torch.no_grad():
            ls = [ssl_loss(model, to_patches(Xva[i:i + 32]), to_patches(Xva_in[i:i + 32]), vrng).item()
                  for i in range(0, len(va), 32)]
        model.eval()   # dropout stays off (see note at top)
        return float(np.mean(ls))

    name = "denoise" if a.denoise else "masked"
    dst = MODELS / "cbramod_denoise_zuco.pth" if a.denoise else CBRAMOD_SSL
    log = {"objective": name, "n_train": len(tr), "val_loss": [val_loss()], "train_loss": [], "steps": [0]}
    print(f"[{name}] {len(tr)} training sentences, initial val loss {log['val_loss'][0]:.5f}", flush=True)
    best = log["val_loss"][0]
    torch.save(model.state_dict(), dst)
    t0, step, epoch = time.time(), 0, 0
    model.eval()   # dropout stays off (see note at top)
    while time.time() - t0 < a.minutes * 60:
        epoch += 1
        order = rng.permutation(tr)
        run = []
        for i in range(0, len(order) - a.bs + 1, a.bs):
            xb = np.asarray(X[np.sort(order[i:i + a.bs])], np.float32)
            xin = random_degrade(xb, seed=step) if a.denoise else xb
            loss = ssl_loss(model, to_patches(xb), to_patches(xin), rng)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            run.append(loss.item())
            step += 1
            if step % 50 == 0:
                v = val_loss()
                log["train_loss"].append(float(np.mean(run[-50:])))
                log["val_loss"].append(v)
                log["steps"].append(step)
                print(f"  epoch {epoch} step {step}: train {np.mean(run[-50:]):.5f}  val {v:.5f}  "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
                if v < best:
                    best = v
                    torch.save(model.state_dict(), dst)
            if time.time() - t0 > a.minutes * 60:
                break
    log.update(best_val=best, epochs=epoch, total_steps=step, minutes=(time.time() - t0) / 60)
    json.dump(log, open(LOGS / f"ssl_{name}.json", "w"), indent=1)
    print(f"done: best val loss {best:.5f} (initial {log['val_loss'][0]:.5f}) -> {dst.name}")


if __name__ == "__main__":
    main()
