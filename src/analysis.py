"""Follow-up analyses of the decoding results (run after experiments.py decoding).

1. EEG minus noise: paired per-sample difference in normalised rank between the real-EEG and the noise-input
   version of the same representation and decoder (negative = real EEG better). 95% CI by bootstrap over sentences.
   This isolates what the EEG content adds beyond sentence length.
2. Full-window sentences: the same comparison restricted to test sentences read for >= 4 s, whose 4 s window is
   completely filled with EEG (no zero-padding), so the representation cannot see the sentence length.
3. Averaging over test subjects: the ridge predictions of all test subjects who read the same sentence are averaged
   before retrieval (a standard way to raise the signal-to-noise ratio of EEG). If a weak sentence-specific signal
   exists, it should appear here.

Output: results/tables/eeg_vs_noise.csv, results/tables/subject_averaged.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_meta, load_text, retrieval_metrics  # noqa: E402
from decode import cluster_bootstrap_ci, make_decoder  # noqa: E402
from experiments import candidates, load_feat, split_rows  # noqa: E402
from paths import TABLES  # noqa: E402

REPS = ["bandpower", "cbramod", "cbramod_ssl"]


def eeg_vs_noise(meta):
    per = pd.read_csv(TABLES / "decoding_per_sample.csv")
    per["text_id"] = meta.text_id.to_numpy()[per.row]
    per["full_window"] = meta.dur_s.to_numpy()[per.row] >= 4.0
    out = []
    for (setting, rep, dec), g in per[per.representation.isin(REPS)].groupby(["setting", "representation",
                                                                               "decoder"]):
        e = g[g.input == "clean"].set_index(["row", "dataset"])
        n = g[g.input == "noise"].set_index(["row", "dataset"])
        j = e.join(n, rsuffix="_noise", how="inner")
        for subset, m in (("all", np.ones(len(j), bool)), ("full 4 s window", j.full_window.to_numpy())):
            for ds in ("ZuCo1", "ZuCo2", "both"):
                k = m & ((j.index.get_level_values("dataset") == ds) if ds != "both" else True)
                if k.sum() < 10:
                    continue
                d = (j.norm_rank - j.norm_rank_noise).to_numpy()[k]
                lo, hi = cluster_bootstrap_ci(d, j.text_id.to_numpy()[k])
                out.append(dict(setting=setting, representation=rep, decoder=dec, subset=subset, dataset=ds,
                                n=int(k.sum()), norm_rank_eeg=j.norm_rank.to_numpy()[k].mean(),
                                norm_rank_noise=j.norm_rank_noise.to_numpy()[k].mean(), diff=d.mean(),
                                diff_lo=lo, diff_hi=hi))
    df = pd.DataFrame(out)
    df.to_csv(TABLES / "eeg_vs_noise.csv", index=False)
    print(df.round(4).to_string())


def subject_averaged(meta, T):
    ids = meta.text_id.to_numpy()
    tr, va, te = split_rows(meta, "closed")
    out = []
    for rep in REPS + ["duration"]:
        for cond in ("clean", "noise"):
            F = load_feat(rep, cond, len(meta))
            if F is None:
                continue
            dec = make_decoder("ridge").fit(F[tr], ids[tr], F[va], ids[va], np.unique(ids[va]), T)
            P = dec.predict(F)
            for ds, cand in candidates(meta, te, "closed").items():
                r = te[(meta.dataset.iloc[te] == ds).to_numpy()]
                g = pd.DataFrame(P[r]).groupby(ids[r]).mean()
                m = retrieval_metrics(g.to_numpy(), g.index.to_numpy(), cand, T)
                m.pop("_rank")
                out.append(dict(representation=rep, input="noise" if cond == "noise" else "EEG", dataset=ds,
                                n_subjects_averaged=meta.subject.iloc[r].nunique(), n_sentences=len(g),
                                norm_rank=m["norm_rank"], top1=m["top1"], top5=m["top5"],
                                chance_top1=m["chance_top1"]))
    df = pd.DataFrame(out)
    df.to_csv(TABLES / "subject_averaged.csv", index=False)
    print(df.round(4).to_string())


def seen_subject_noise(meta, T):
    """Control for the 'seen vs unseen subjects' comparison in experiments.py generalization: repeat it with the
    noise-input features. A gain from seeing the test subject that also appears with noise is not EEG information."""
    from experiments import fit_eval
    ids = meta.text_id.to_numpy()
    tr, va, te = split_rows(meta, "closed")
    half = np.random.default_rng(5).permutation(np.sort(meta.text_id.unique()))
    folds = [set(half[: len(half) // 2]), set(half[len(half) // 2:])]
    out = []
    for rep in REPS:
        for cond in ("clean", "noise"):
            F = load_feat(rep, cond, len(meta))
            for mode in ("unseen", "seen"):
                pers = []
                for k in range(2):
                    te_k = te[np.isin(ids[te], list(folds[k]))]
                    add = te[np.isin(ids[te], list(folds[1 - k]))]
                    trk = tr if mode == "unseen" else np.concatenate([tr, add])
                    pers.append(fit_eval(F, meta, T, trk, va, te_k, "closed", "ridge")[1])
                per = pd.concat(pers)
                out.append(dict(representation=rep, input="noise" if cond == "noise" else "EEG",
                                train_subjects=mode, norm_rank=per.norm_rank.mean()))
    df = pd.DataFrame(out).pivot_table(index=["representation", "input"], columns="train_subjects",
                                       values="norm_rank")
    df["gain_from_seeing_subject"] = df["unseen"] - df["seen"]
    df.round(4).to_csv(TABLES / "seen_subject_noise_control.csv")
    print(df.round(4).to_string())


if __name__ == "__main__":
    meta, T = load_meta(), load_text()
    what = sys.argv[1:] or ["noise", "average", "seen"]
    if "noise" in what:
        eeg_vs_noise(meta)
    if "average" in what:
        subject_averaged(meta, T)
    if "seen" in what:
        seen_subject_noise(meta, T)
