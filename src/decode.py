"""Step 4: connect EEG representations to sentence representations.

Two decoders map an EEG representation into the MiniLM sentence-embedding space; a sentence is then "decoded" by
ranking candidate sentences by cosine similarity (retrieval).
  ridge   linear ridge regression EEG -> sentence embedding (alpha chosen on validation subjects)
  clip    contrastive alignment (InfoNCE, CLIP-style): an MLP on the EEG side and a linear map on the text side are
          trained so that matching (EEG, sentence) pairs score higher than non-matching ones. EEG samples of the same
          sentence from different subjects are treated as positives of each other (soft targets).
Both use only training subjects; validation subjects choose the hyper-parameter / early-stopping point.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import retrieval_metrics

ALPHAS = [1e1, 1e2, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6]


class Standardizer:
    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        return self

    def __call__(self, X):
        return np.nan_to_num((X - self.mu) / self.sd).astype(np.float32)


# ------------------------------------------------------------------------------------------------- ridge
class RidgeDecoder:
    def __init__(self, alphas=ALPHAS):
        self.alphas = alphas

    def fit(self, Xtr, ttr, Xva, tva, cand_va, T, w=None):
        self.sc = Standardizer().fit(Xtr)
        X, Y = self.sc(Xtr), T[ttr]
        if w is not None:
            sw = np.sqrt(w / w.mean())[:, None].astype(np.float32)
            X, Y = X * sw, Y * sw
        self.ym = Y.mean(0)
        U, s, Vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        self.xm = X.mean(0)
        UtY = U.T @ (Y - self.ym)
        best = None
        self.val_curve = {}
        for a in self.alphas:
            W = Vt.T @ ((s / (s ** 2 + a))[:, None] * UtY)
            r = retrieval_metrics((self.sc(Xva) - self.xm) @ W + self.ym, tva, cand_va, T)["norm_rank"]
            self.val_curve[a] = r
            if best is None or r < best[0]:
                best = (r, a, W)
        self.val_norm_rank, self.alpha, self.W = best
        return self

    def predict(self, X):
        return (self.sc(X) - self.xm) @ self.W + self.ym


# -------------------------------------------------------------------------------------------------- clip
class _EEGHead(nn.Module):
    def __init__(self, d_in, d_out=256, hidden=512, p=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hidden, d_out))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class ClipDecoder:
    def __init__(self, d_out=256, epochs=150, bs=256, lr=1e-3, wd=1e-2, patience=20, seed=0):
        self.kw = dict(d_out=d_out, epochs=epochs, bs=bs, lr=lr, wd=wd, patience=patience, seed=seed)

    def _embed_text(self, T):
        with torch.no_grad():
            return F.normalize(self.txt(torch.from_numpy(T)), dim=-1)

    def fit(self, Xtr, ttr, Xva, tva, cand_va, T, w=None):
        k = self.kw
        torch.manual_seed(k["seed"])
        rng = np.random.default_rng(k["seed"])
        self.sc = Standardizer().fit(Xtr)
        X, Xv = torch.from_numpy(self.sc(Xtr)), torch.from_numpy(self.sc(Xva))
        ttr = np.asarray(ttr)
        Tt = torch.from_numpy(T.astype(np.float32))
        self.eeg = _EEGHead(X.shape[1], k["d_out"])
        self.txt = nn.Linear(T.shape[1], k["d_out"])
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
        params = list(self.eeg.parameters()) + list(self.txt.parameters()) + [self.logit_scale]
        opt = torch.optim.AdamW(params, lr=k["lr"], weight_decay=k["wd"])
        wt = torch.from_numpy((w / w.mean()).astype(np.float32)) if w is not None else None
        best, bad, state = np.inf, 0, None
        self.val_curve = []
        for ep in range(k["epochs"]):
            self.eeg.train()
            perm = rng.permutation(len(X))
            for i in range(0, len(X) - k["bs"] // 2, k["bs"]):
                idx = perm[i:i + k["bs"]]
                ids = ttr[idx]
                uniq, inv = np.unique(ids, return_inverse=True)
                ze = self.eeg(X[idx])
                zt = F.normalize(self.txt(Tt[uniq]), dim=-1)
                logits = self.logit_scale.exp().clamp(max=100) * ze @ zt.T          # (B, n_unique)
                target = torch.from_numpy(inv)
                l_e = F.cross_entropy(logits, target, reduction="none")
                # text -> EEG direction: each sentence should pick one of its own EEG samples
                pos = torch.zeros(len(uniq), len(idx))
                pos[target, torch.arange(len(idx))] = 1.0
                l_t = -(F.log_softmax(logits.T, dim=1) * pos / pos.sum(1, keepdim=True)).sum(1)
                if wt is not None:
                    l_e = l_e * wt[idx]
                loss = 0.5 * (l_e.mean() + l_t.mean())
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.eeg.eval()
            with torch.no_grad():
                r = retrieval_metrics(self.eeg(Xv).numpy(), tva, cand_va, self._space(T))["norm_rank"]
            self.val_curve.append(r)
            if r < best - 1e-4:
                best, bad = r, 0
                state = ({kk: v.clone() for kk, v in self.eeg.state_dict().items()},
                         {kk: v.clone() for kk, v in self.txt.state_dict().items()})
            else:
                bad += 1
                if bad >= k["patience"]:
                    break
        self.eeg.load_state_dict(state[0])
        self.txt.load_state_dict(state[1])
        self.eeg.eval()
        self.val_norm_rank, self.epochs_run = best, ep + 1
        return self

    def _space(self, T):
        return self._embed_text(T.astype(np.float32)).numpy()

    def predict(self, X):
        with torch.no_grad():
            return self.eeg(torch.from_numpy(self.sc(X))).numpy()


def make_decoder(name):
    return {"ridge": RidgeDecoder, "clip": ClipDecoder}[name]()


def evaluate(dec, X, ids, cand, T):
    """Retrieval metrics in the decoder's own sentence space (MiniLM space for ridge, learned space for clip).
    The semantic-similarity numbers are always measured in the original MiniLM space."""
    space = dec._space(T) if isinstance(dec, ClipDecoder) else T
    m = retrieval_metrics(dec.predict(X), ids, cand, space)
    if space is not T:   # recompute semantic similarity of the retrieved sentence in MiniLM space
        P = dec.predict(X)
        S = P @ space[np.asarray(cand)].T
        top = np.asarray(cand)[S.argmax(1)]
        m["sem_sim_top1"] = float((T[top] * T[ids]).sum(1).mean())
        m["sem_sim_chance"] = float((T[ids] @ T[np.asarray(cand)].T).mean())
    return m


def permutation_p(rank, n_cand, n_perm=2000, seed=0):
    """p-value of the observed mean normalised rank under the null 'the EEG carries no information about which
    sentence was read', i.e. every rank equally likely (exact for retrieval among n_cand candidates)."""
    rng = np.random.default_rng(seed)
    obs = (rank / (n_cand - 1)).mean()
    null = rng.integers(0, n_cand, (n_perm, len(rank))) / (n_cand - 1)
    return float((null.mean(1) <= obs).mean() + 1 / n_perm)


def cluster_bootstrap_ci(values, clusters, n_boot=2000, seed=0):
    """95% CI of the mean, resampling whole sentences (the same sentence read by several test subjects is one
    cluster, so repeated readings are not counted as independent evidence)."""
    rng = np.random.default_rng(seed)
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    uniq, inv = np.unique(clusters, return_inverse=True)
    sums, cnts = np.bincount(inv, values), np.bincount(inv)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        bs.append(sums[pick].sum() / cnts[pick].sum())
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
