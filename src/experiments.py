"""Steps 4-7: all decoding experiments. Each experiment writes CSV tables to results/tables.

  python src/experiments.py decoding         main comparison + noise-input and duration controls  (step 4, 7)
  python src/experiments.py generalization   unseen vs seen subjects, cross-dataset transfer, subject identity (6)
  python src/experiments.py robustness       degraded EEG, natural quality, quality-aware strategies (5)

Settings
  closed  unseen subjects, seen sentences: decoders train on the training subjects reading all sentences; test
          subjects' EEG must be matched to the right sentence among all sentences of its dataset (~300 / ~349).
          Asks: does EEG from a NEW person carry sentence-specific information that transfers across people?
  open    unseen subjects AND unseen sentences: decoders train on 70% of sentences; test EEG must be matched among
          the held-out 15% test sentences, which no decoder has seen. Only possible through semantic content
          generalising via the sentence-embedding space (zero-shot).
Main metric: normalised rank of the correct sentence (0 = always first, 0.5 = chance); also top-1 / top-5, MRR.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_meta, load_text, rsa  # noqa: E402
from decode import cluster_bootstrap_ci, evaluate, make_decoder, permutation_p  # noqa: E402
from degrade import CONDITIONS  # noqa: E402
from paths import FEATURES, TABLES  # noqa: E402

REPS = ["duration", "bandpower", "cbramod", "cbramod_ssl"]


def load_feat(method, cond="clean", n=None):
    p = FEATURES / f"{method}__{cond}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    F = np.full((n, z["F"].shape[1]), np.nan, np.float32)
    F[z["idx"]] = z["F"]
    return F


def split_rows(meta, setting, datasets=("ZuCo1", "ZuCo2")):
    ds = meta.dataset.isin(datasets)
    if setting == "closed":
        return (np.where(ds & (meta.subj_split == "train"))[0], np.where(ds & (meta.subj_split == "val"))[0],
                np.where(ds & (meta.subj_split == "test"))[0])
    return tuple(np.where(ds & (meta.subj_split == s) & (meta.sent_split == s))[0] for s in ("train", "val", "test"))


def candidates(meta, rows, setting):
    """Candidate set for each dataset among the given rows."""
    out = {}
    for d in meta.dataset.iloc[rows].unique():
        if setting == "closed":
            out[d] = np.sort(meta.loc[meta.dataset == d, "text_id"].unique())
        else:
            out[d] = np.sort(meta.loc[(meta.dataset == d) & (meta.sent_split == "test"), "text_id"].unique())
    return out


def fit_eval(F, meta, T, tr, va, te, setting, decoder, w=None, Fte=None, cand_override=None):
    """Fit on tr (select on va), evaluate on te per dataset. Returns (list of metric rows, per-sample frame)."""
    ids = meta.text_id.to_numpy()
    cand_va = np.unique(ids[va])
    dec = make_decoder(decoder).fit(F[tr], ids[tr], F[va], ids[va], cand_va, T, w=w)
    Fte = F if Fte is None else Fte
    cands = cand_override or candidates(meta, te, setting)
    rows, per = [], []
    for d, cand in cands.items():
        r = te[(meta.dataset.iloc[te] == d).to_numpy() & np.isin(ids[te], cand)]
        if len(r) == 0:
            continue
        m = evaluate(dec, Fte[r], ids[r], cand, T)
        rank = m.pop("_rank")
        nr = rank / (len(cand) - 1)
        lo, hi = cluster_bootstrap_ci(nr, ids[r])
        m.update(dataset=d, norm_rank_lo=lo, norm_rank_hi=hi, p_value=permutation_p(rank, len(cand)),
                 val_norm_rank=dec.val_norm_rank,
                 rsa=rsa(dec.predict(Fte[r]), ids[r], T) if setting == "closed" else np.nan)
        rows.append(m)
        per.append(pd.DataFrame({"row": r, "rank": rank, "norm_rank": nr, "dataset": d}))
    return rows, (pd.concat(per) if per else pd.DataFrame()), dec


# ---------------------------------------------------------------------------------------------- step 4/7
def exp_decoding(meta, T, decoders=("ridge", "clip")):
    n = len(meta)
    out, per_all = [], []
    feats = {}
    for rep in REPS:
        for cond in ("clean", "noise"):
            F = load_feat(rep, cond, n)
            if F is not None and not (rep == "duration" and cond == "noise"):
                feats[(rep, cond)] = F
    for setting in ("closed", "open"):
        tr, va, te = split_rows(meta, setting)
        for (rep, cond), F in feats.items():
            for decoder in decoders:
                t = time.time()
                rows, per, _ = fit_eval(F, meta, T, tr, va, te, setting, decoder)
                for r in rows:
                    r.update(setting=setting, representation=rep, input="noise" if cond == "noise" else "EEG",
                             decoder=decoder)
                out += rows
                per["setting"], per["representation"], per["input"], per["decoder"] = setting, rep, cond, decoder
                per_all.append(per)
                s = " | ".join(f"{r['dataset']}: nr={r['norm_rank']:.3f} top1={r['top1']:.3f}" for r in rows)
                print(f"[{setting}] {rep:12s} {cond:5s} {decoder:5s} {s}  ({time.time() - t:.0f}s)", flush=True)
    df = pd.DataFrame(out)
    cols = ["setting", "representation", "input", "decoder", "dataset", "n_test", "n_cand", "norm_rank",
            "norm_rank_lo", "norm_rank_hi", "p_value", "top1", "chance_top1", "top5", "chance_top5", "mrr",
            "sem_sim_top1", "sem_sim_chance", "rsa", "val_norm_rank"]
    df[cols].to_csv(TABLES / "decoding_main.csv", index=False)
    pd.concat(per_all).to_csv(TABLES / "decoding_per_sample.csv", index=False)
    print(df[cols].round(3).to_string())


# ------------------------------------------------------------------------------------------------ step 6
def exp_generalization(meta, T):
    n = len(meta)
    ids = meta.text_id.to_numpy()
    out = []
    for rep in REPS:
        F = load_feat(rep, "clean", n)
        if F is None:
            continue
        # (a) unseen vs seen subjects, closed setting, same test samples. "Seen": the test subjects' readings of the
        #     other half of the sentences are added to training (2 folds over sentences).
        tr, va, te = split_rows(meta, "closed")
        sent = np.sort(meta.text_id.unique())
        half = np.random.default_rng(5).permutation(sent)
        folds = [set(half[: len(half) // 2]), set(half[len(half) // 2:])]
        res = {"unseen": [], "seen": []}
        for k in range(2):
            te_k = te[np.isin(ids[te], list(folds[k]))]
            add = te[np.isin(ids[te], list(folds[1 - k]))]
            for mode, trk in (("unseen", tr), ("seen", np.concatenate([tr, add]))):
                rows, per, _ = fit_eval(F, meta, T, trk, va, te_k, "closed", "ridge")
                res[mode].append(per)
        for mode in res:
            per = pd.concat(res[mode])
            per["subject"] = meta.subject.iloc[per.row].to_numpy()
            for (d, s), g in per.groupby(["dataset", "subject"]):
                out.append(dict(experiment="subject", representation=rep, train_subjects=mode, dataset=d, subject=s,
                                norm_rank=g.norm_rank.mean(), top1=(g["rank"] == 0).mean(), n_test=len(g)))
        # (b) cross-dataset transfer, zero-shot retrieval among all sentences of the target dataset that never
        #     appear in the source dataset. In-dataset reference uses the same targets/candidates.
        for src, tgt in (("ZuCo1", "ZuCo2"), ("ZuCo2", "ZuCo1")):
            src_ids = set(meta.loc[meta.dataset == src, "text_id"])
            novel = np.sort([i for i in meta.loc[meta.dataset == tgt, "text_id"].unique() if i not in src_ids])
            te_t = np.where((meta.dataset == tgt) & (meta.subj_split == "test") & np.isin(ids, novel))[0]
            # target-dataset test sentences only, to compare with in-dataset training on the other sentences
            te_t_open = te_t[meta.sent_split.iloc[te_t].to_numpy() == "test"]
            cand_open = {tgt: np.sort(np.unique(ids[te_t_open]))}
            # cross: train on source (train subjects), validate on source val subjects
            tr_s = np.where((meta.dataset == src) & (meta.subj_split == "train"))[0]
            va_s = np.where((meta.dataset == src) & (meta.subj_split == "val"))[0]
            tr_t = np.where((meta.dataset == tgt) & (meta.subj_split == "train") & (meta.sent_split == "train"))[0]
            va_t = np.where((meta.dataset == tgt) & (meta.subj_split == "val") & (meta.sent_split == "val"))[0]
            for mode, (trx, vax) in {"cross-dataset": (tr_s, va_s), "within-dataset": (tr_t, va_t),
                                     "both": (np.concatenate([tr_s, tr_t]), va_t)}.items():
                rows, per, _ = fit_eval(F, meta, T, trx, vax, te_t_open, "open", "ridge", cand_override=cand_open)
                for r in rows:
                    out.append(dict(experiment="dataset", representation=rep, source=src if mode != "within-dataset"
                                    else tgt, target=tgt, train_data=mode, norm_rank=r["norm_rank"],
                                    norm_rank_lo=r["norm_rank_lo"], norm_rank_hi=r["norm_rank_hi"],
                                    top1=r["top1"], top5=r["top5"], n_cand=r["n_cand"], n_test=r["n_test"],
                                    p_value=r["p_value"]))
        # (c) how much subject / dataset identity the representation carries (5-fold CV logistic regression)
        out += identity_probe(F, meta, rep)
        print(f"generalization done: {rep}", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(TABLES / "generalization.csv", index=False)
    summ = (df[df.experiment == "subject"].groupby(["representation", "train_subjects"])[["norm_rank", "top1"]]
            .mean().round(4))
    summ.to_csv(TABLES / "generalization_subject_summary.csv")
    print(summ.to_string())
    print(df[df.experiment == "dataset"].round(3).to_string())
    print(df[df.experiment == "identity"].round(3).to_string())


def identity_probe(F, meta, rep):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    rows = []
    ok = ~np.isnan(F).any(1)
    rng = np.random.default_rng(0)
    for target in ("subject", "dataset"):
        idx = np.where(ok)[0]
        idx = rng.permutation(idx)[:3000]
        y = meta[target].to_numpy()[idx]
        clf = make_pipeline(StandardScaler(), PCA(min(50, F.shape[1]), random_state=0),
                            LogisticRegression(max_iter=2000, C=1.0))
        acc = cross_val_score(clf, F[idx], y, cv=5).mean()
        chance = pd.Series(y).value_counts(normalize=True).max()
        rows.append(dict(experiment="identity", representation=rep, target=target, accuracy=acc, chance=chance,
                         n_classes=len(set(y))))
    return rows


# ------------------------------------------------------------------------------------------------ step 5
def exp_robustness(meta, T):
    n = len(meta)
    ids = meta.text_id.to_numpy()
    tr, va, te = split_rows(meta, "closed")
    out, stab = [], []
    Q = load_feat("quality", "clean", n)
    for rep in ["bandpower", "cbramod", "cbramod_ssl", "cbramod_dn"]:
        F = load_feat(rep, "clean", n)
        if F is None:
            continue
        Fmix = load_feat(rep, "mix", n)
        Qmix = load_feat("quality", "mix", n)
        qual = meta.quality.to_numpy()
        strategies = {"standard": dict(F=F, w=None)}
        strategies["quality-weighted"] = dict(F=F, w=0.25 + qual ** 2)
        if Q is not None:
            strategies["quality-input"] = dict(F=np.concatenate([F, Q], 1), w=None, q=True)
        if Fmix is not None:
            strategies["degradation-augmented"] = dict(F=F, w=None, aug=Fmix)
        for strat, cfg in strategies.items():
            Ftrain = cfg["F"]
            trx, Ffit = tr, Ftrain
            if "aug" in cfg:                       # clean + randomly degraded copies of the training subjects
                Ffit = np.concatenate([Ftrain, cfg["aug"]])
                trx = np.concatenate([tr, n + tr])
                ids2 = np.concatenate([ids, ids])
                meta2 = pd.concat([meta, meta], ignore_index=True)
            else:
                ids2, meta2 = ids, meta
            w = None if cfg["w"] is None else np.concatenate([cfg["w"], cfg["w"]])[trx] if "aug" in cfg \
                else cfg["w"][trx]
            dec = make_decoder("ridge").fit(Ffit[trx], ids2[trx], Ffit[va], ids2[va], np.unique(ids[va]), T, w=w)
            for cond in CONDITIONS:
                Fc = F if cond == "clean" else load_feat(rep, cond, n)
                if Fc is None:
                    continue
                if cfg.get("q"):
                    Qc = Q if cond == "clean" else load_feat("quality", cond, n)
                    if Qc is None:
                        continue
                    Fc = np.concatenate([Fc, Qc], 1)
                for d in ("ZuCo1", "ZuCo2"):
                    cand = np.sort(meta.loc[meta.dataset == d, "text_id"].unique())
                    r = te[(meta.dataset.iloc[te] == d).to_numpy()]
                    m = evaluate(dec, Fc[r], ids[r], cand, T)
                    m.pop("_rank")
                    out.append(dict(representation=rep, strategy=strat, condition=cond, dataset=d,
                                    norm_rank=m["norm_rank"], top1=m["top1"], top5=m["top5"], mrr=m["mrr"]))
                if strat == "standard" and cond != "clean":   # representation stability
                    sc_mu, sc_sd = F[tr].mean(0), F[tr].std(0) + 1e-6
                    a, b = (F[te] - sc_mu) / sc_sd, (Fc[te] - sc_mu) / sc_sd
                    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
                    stab.append(dict(representation=rep, condition=cond, cosine_clean_vs_degraded=float(cos.mean())))
            print(f"robustness: {rep} / {strat} done", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(TABLES / "robustness.csv", index=False)
    pd.DataFrame(stab).to_csv(TABLES / "representation_stability.csv", index=False)
    piv = df.groupby(["representation", "strategy", "condition"]).norm_rank.mean().unstack("condition")
    piv = piv[[c for c in CONDITIONS if c in piv.columns]]
    piv.round(4).to_csv(TABLES / "robustness_summary.csv")
    print(piv.round(3).to_string())
    natural_quality(meta)


def natural_quality(meta):
    """Does decoding work worse on sentences whose recording quality is naturally lower? (clean test data)"""
    p = TABLES / "decoding_per_sample.csv"
    if not p.exists():
        return
    per = pd.read_csv(p)
    per = per[(per.setting == "closed") & (per.input == "clean")]
    per["quality"] = meta.quality.to_numpy()[per.row]
    per["quality_tertile"] = pd.qcut(per.quality, 3, labels=["low", "mid", "high"])
    t = per.groupby(["representation", "decoder", "quality_tertile"], observed=True).norm_rank.mean().unstack()
    from scipy.stats import spearmanr
    t["spearman_quality_vs_rank"] = per.groupby(["representation", "decoder"]).apply(
        lambda g: spearmanr(g.quality, g.norm_rank).statistic)
    t.round(4).to_csv(TABLES / "natural_quality.csv")
    print(t.round(3).to_string())


if __name__ == "__main__":
    meta, T = load_meta(), load_text()
    what = sys.argv[1] if len(sys.argv) > 1 else "decoding"
    {"decoding": exp_decoding, "generalization": exp_generalization, "robustness": exp_robustness}[what](meta, T)
