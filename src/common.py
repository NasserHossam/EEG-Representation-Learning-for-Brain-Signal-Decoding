"""Shared helpers: data loading, the subject / sentence split, and retrieval metrics."""
import numpy as np
import pandas as pd

from paths import FEATURES, PROCESSED

SEED = 0
# Fixed subject split (decided once, before looking at any result). Test subjects are never used for training,
# model selection or self-supervised adaptation.
SPLIT_SIZES = {"ZuCo1": {"val": 1, "test": 3}, "ZuCo2": {"val": 1, "test": 2}}
SENT_FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}


def load_meta():
    meta = pd.read_csv(PROCESSED / "meta.csv")
    rng = np.random.default_rng(SEED)
    meta["subj_split"] = "train"
    for ds, sz in SPLIT_SIZES.items():
        subs = sorted(meta.loc[meta.dataset == ds, "subject"].unique())
        subs = list(rng.permutation(subs))
        test, val = subs[: sz["test"]], subs[sz["test"]: sz["test"] + sz["val"]]
        meta.loc[meta.subject.isin(test), "subj_split"] = "test"
        meta.loc[meta.subject.isin(val), "subj_split"] = "val"
    # sentence split over unique sentences (shared by both datasets when a sentence appears in both)
    ids = np.array(sorted(meta.text_id.unique()))
    ids = np.random.default_rng(SEED + 1).permutation(ids)
    n_tr, n_va = int(SENT_FRAC["train"] * len(ids)), int(SENT_FRAC["val"] * len(ids))
    lab = {**{i: "train" for i in ids[:n_tr]}, **{i: "val" for i in ids[n_tr:n_tr + n_va]},
           **{i: "test" for i in ids[n_tr + n_va:]}}
    meta["sent_split"] = meta.text_id.map(lab)
    return meta


def load_eeg(mmap=True):
    return np.load(PROCESSED / "eeg.npy", mmap_mode="r" if mmap else None)


def load_text():
    """MiniLM sentence embeddings, mean-centred over all sentences and re-normalised. Centring removes the component
    every sentence shares, which otherwise makes 'average-looking' sentences win every retrieval (hubness)."""
    E = np.load(FEATURES / "text_emb.npy")
    E = E - E.mean(0)
    return (E / np.linalg.norm(E, axis=1, keepdims=True)).astype(np.float32)


# ----------------------------------------------------------------------------------------------- metrics
def retrieval_metrics(pred, true_ids, cand_ids, text_emb):
    """pred: (n, d) predicted sentence embeddings; true_ids: (n,) text_id of each EEG sample;
    cand_ids: candidate sentence ids (the closed set to rank). Returns top-1/top-5 accuracy, mean reciprocal rank,
    normalised rank (0 = best, 0.5 = chance), and the semantic similarity of the top-1 retrieved sentence."""
    cand_ids = np.asarray(cand_ids)
    C = text_emb[cand_ids]
    P = pred / (np.linalg.norm(pred, axis=1, keepdims=True) + 1e-9)
    S = P @ C.T                                                  # (n, n_cand)
    pos = {c: j for j, c in enumerate(cand_ids)}
    tj = np.array([pos[t] for t in true_ids])
    true_s = S[np.arange(len(tj)), tj]
    rank = (S > true_s[:, None]).sum(1)                          # 0 = correct sentence ranked first
    top1 = C[S.argmax(1)]
    sem = (top1 * text_emb[true_ids]).sum(1)                     # cosine(top-1 retrieved, true sentence)
    sem_chance = (text_emb[true_ids] @ C.T).mean(1)              # expected cosine for a random candidate
    n = len(cand_ids)
    return {
        "n_test": len(tj), "n_cand": n,
        "top1": float((rank == 0).mean()), "top5": float((rank < 5).mean()),
        "mrr": float((1 / (rank + 1)).mean()),
        "norm_rank": float((rank / (n - 1)).mean()),
        "sem_sim_top1": float(sem.mean()), "sem_sim_chance": float(sem_chance.mean()),
        "chance_top1": 1 / n, "chance_top5": min(5, n) / n,
        "_rank": rank,
    }


def rsa(pred, true_ids, text_emb, max_n=1500, seed=0):
    """Spearman correlation between EEG-predicted and true sentence-similarity structure (upper triangle)."""
    from scipy.stats import spearmanr
    idx = np.random.default_rng(seed).permutation(len(true_ids))[:max_n]
    P = pred[idx] / (np.linalg.norm(pred[idx], axis=1, keepdims=True) + 1e-9)
    T = text_emb[np.asarray(true_ids)[idx]]
    iu = np.triu_indices(len(idx), 1)
    same = (np.asarray(true_ids)[idx][:, None] == np.asarray(true_ids)[idx][None])[iu]
    a, b = (P @ P.T)[iu][~same], (T @ T.T)[iu][~same]           # different-sentence pairs only
    return float(spearmanr(a, b).statistic)
