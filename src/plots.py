"""All figures (PNG, results/figures). Run after src/experiments.py."""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_meta  # noqa: E402
from paths import FIGURES, LOGS, TABLES  # noqa: E402

COL = {"duration": "#9aa0a6", "bandpower": "#e8710a", "cbramod": "#1a73e8", "cbramod_ssl": "#188038",
       "cbramod_dn": "#a142f4"}
NAME = {"duration": "Duration only", "bandpower": "Band power", "cbramod": "CBraMod (pretrained)",
        "cbramod_ssl": "CBraMod + ZuCo SSL", "cbramod_dn": "CBraMod + denoising SSL"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


def fig_decoding():
    p = TABLES / "decoding_main.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    for metric, lab, chance in (("norm_rank", "Normalised rank of correct sentence (lower = better)", 0.5),
                                ("top1", "Top-1 retrieval accuracy", None)):
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharey="row" if metric == "norm_rank" else False)
        for i, setting in enumerate(("closed", "open")):
            for j, dec in enumerate(("ridge", "clip")):
                ax = axes[i, j]
                d = df[(df.setting == setting) & (df.decoder == dec)]
                reps = [r for r in COL if r in d.representation.unique()]
                x = np.arange(len(reps))
                for k, (ds, off) in enumerate((("ZuCo1", -0.2), ("ZuCo2", 0.2))):
                    for inp, alpha, hatch in (("EEG", 1.0, None), ("noise", 0.35, "//")):
                        vals, lo, hi = [], [], []
                        for r in reps:
                            row = d[(d.representation == r) & (d.dataset == ds) & (d.input == inp)]
                            vals.append(row[metric].iloc[0] if len(row) else np.nan)
                            if metric == "norm_rank" and len(row):
                                lo.append(row[metric].iloc[0] - row.norm_rank_lo.iloc[0])
                                hi.append(row.norm_rank_hi.iloc[0] - row[metric].iloc[0])
                            else:
                                lo.append(0), hi.append(0)
                        w = 0.18
                        xo = x + off + (-w / 2 if inp == "EEG" else w / 2)
                        ax.bar(xo, vals, w, color=[COL[r] for r in reps], alpha=alpha, hatch=hatch,
                               edgecolor="k" if k else "white", linewidth=0.6,
                               yerr=[lo, hi] if metric == "norm_rank" else None, capsize=2,
                               label=f"{ds} {'EEG' if inp == 'EEG' else 'noise input'}")
                if chance is not None:
                    ax.axhline(chance, color="k", ls="--", lw=0.8)
                    ax.set_ylim(min(0.3, np.nanmin(d[metric]) - 0.03), 0.56)
                else:
                    ch = d.groupby("dataset").chance_top1.first()
                    for ds, c in ch.items():
                        ax.axhline(c, color="k", ls=":" if ds == "ZuCo2" else "--", lw=0.8)
                ax.set_xticks(x, [NAME[r] for r in reps], rotation=15, fontsize=7.5)
                ax.set_title(f"{'Unseen subjects, seen sentences' if setting == 'closed' else 'Unseen subjects + unseen sentences'} ({dec})", fontsize=9)
                if j == 0:
                    ax.set_ylabel(lab if i == 0 else lab.split(" (")[0], fontsize=8)
        axes[0, 0].legend(fontsize=6.5, ncol=2, loc="lower left")
        fig.suptitle("EEG-to-sentence retrieval on unseen test subjects. Left bar of each pair: ZuCo 1.0, right: "
                     "ZuCo 2.0 (black edge). Hatched = noise-input control. Dashed line = chance.", fontsize=8.5)
        save(fig, f"decoding_{metric}.png")


def fig_robustness():
    p = TABLES / "robustness.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    conds = list(dict.fromkeys(df.condition))
    std = df[df.strategy == "standard"].groupby(["representation", "condition"]).norm_rank.mean().unstack()[conds]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for r in std.index:
        ax[0].plot(conds, std.loc[r], "o-", color=COL[r], label=NAME[r])
    ax[0].axhline(0.5, color="k", ls="--", lw=0.8)
    ax[0].set_ylabel("Normalised rank (lower = better)")
    ax[0].set_title("Decoding under degraded test EEG (decoder trained on clean)")
    ax[0].tick_params(axis="x", rotation=35)
    ax[0].legend(fontsize=7)
    st = TABLES / "representation_stability.csv"
    if st.exists():
        s = pd.read_csv(st).pivot(index="representation", columns="condition", values="cosine_clean_vs_degraded")
        s = s[[c for c in conds if c in s.columns]]
        for r in s.index:
            ax[1].plot(s.columns, s.loc[r], "o-", color=COL[r], label=NAME[r])
        ax[1].set_ylabel("cosine(clean, degraded) representation")
        ax[1].set_title("Representation stability")
        ax[1].tick_params(axis="x", rotation=35)
    save(fig, "robustness_conditions.png")

    # quality-aware strategies: mean over degraded conditions
    deg = df[df.condition != "clean"].groupby(["representation", "strategy"]).norm_rank.mean().unstack()
    cln = df[df.condition == "clean"].groupby(["representation", "strategy"]).norm_rank.mean().unstack()
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a, tab, title in ((ax[0], cln, "Clean test EEG"), (ax[1], deg, "Degraded test EEG (mean of 7 conditions)")):
        tab.rename(index=NAME).plot.bar(ax=a, rot=12, width=0.8, colormap="tab10")
        a.axhline(0.5, color="k", ls="--", lw=0.8)
        a.set_title(title)
        a.set_ylim(min(0.3, np.nanmin(tab.values) - 0.03), 0.55)
        a.legend(fontsize=7, title="training strategy", title_fontsize=7)
    ax[0].set_ylabel("Normalised rank (lower = better)")
    save(fig, "robustness_strategies.png")


def fig_quality():
    meta = load_meta()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for d, c in (("ZuCo1", "#1a73e8"), ("ZuCo2", "#e8710a")):
        q = meta[meta.dataset == d]
        ax[0].hist(q.quality, bins=30, alpha=0.6, color=c, label=d)
        ax[1].hist(q.dur_s.clip(upper=15), bins=40, alpha=0.6, color=c, label=d)
    ax[0].set_title("Composite signal-quality score")
    ax[1].axvline(4, color="k", ls="--", lw=0.8)
    ax[1].set_title("Sentence reading time (s); dashed = 4 s window")
    ax[0].legend()
    sq = meta.groupby(["dataset", "subject"]).quality.mean().reset_index()
    ax[2].bar(sq.subject, sq.quality, color=["#1a73e8" if d == "ZuCo1" else "#e8710a" for d in sq.dataset])
    ax[2].tick_params(axis="x", rotation=90, labelsize=7)
    ax[2].set_title("Mean quality per subject")
    save(fig, "data_quality.png")
    p = TABLES / "natural_quality.csv"
    if p.exists():
        t = pd.read_csv(p)
        fig, ax = plt.subplots(figsize=(6, 3.2))
        t = t[t.decoder == "ridge"].set_index("representation")[["low", "mid", "high"]]
        for r in t.index:
            ax.plot(t.columns, t.loc[r], "o-", color=COL.get(r, "k"), label=NAME.get(r, r))
        ax.axhline(0.5, color="k", ls="--", lw=0.8)
        ax.set_xlabel("recording-quality tertile of the test sentence")
        ax.set_ylabel("Normalised rank")
        ax.set_title("Decoding vs natural signal quality (ridge, unseen subjects)")
        ax.legend(fontsize=7)
        save(fig, "natural_quality.png")


def fig_generalization():
    p = TABLES / "generalization.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    s = df[df.experiment == "subject"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    reps = [r for r in COL if r in s.representation.unique()]
    for i, r in enumerate(reps):
        for j, mode in enumerate(("unseen", "seen")):
            v = s[(s.representation == r) & (s.train_subjects == mode)].norm_rank
            ax[0].scatter(np.full(len(v), i + (j - 0.5) * 0.3) + np.random.default_rng(0).uniform(-.05, .05, len(v)),
                          v, color=COL[r], marker="o" if mode == "unseen" else "^", alpha=0.8, s=18)
            ax[0].plot([i + (j - 0.5) * 0.3 - 0.1, i + (j - 0.5) * 0.3 + 0.1], [v.mean()] * 2, color="k")
    ax[0].axhline(0.5, color="k", ls="--", lw=0.8)
    ax[0].set_xticks(range(len(reps)), [NAME[r] for r in reps], rotation=12, fontsize=7.5)
    ax[0].set_ylabel("Normalised rank per test subject")
    ax[0].set_title("Test subjects: circles = never seen in training, triangles = their other sentences in training",
                    fontsize=8)
    d = df[df.experiment == "dataset"]
    lab = d.source + "→" + d.target + "\n" + d.train_data
    piv = d.assign(lab=lab).pivot_table(index="lab", columns="representation", values="norm_rank")
    piv = piv[[r for r in COL if r in piv.columns]].rename(columns=NAME)
    piv.plot.bar(ax=ax[1], rot=0, color=[COL[r] for r in COL if NAME[r] in piv.columns], width=0.8)
    ax[1].axhline(0.5, color="k", ls="--", lw=0.8)
    ax[1].set_ylim(0.3, 0.6)
    ax[1].tick_params(axis="x", labelsize=6.5)
    ax[1].set_xlabel("")
    ax[1].set_title("Cross-dataset zero-shot retrieval (unseen sentences)", fontsize=9)
    ax[1].legend(fontsize=6.5)
    save(fig, "generalization.png")


def fig_ssl():
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    for name, c in (("masked", "#188038"), ("denoise", "#a142f4")):
        p = LOGS / f"ssl_{name}.json"
        if p.exists():
            log = json.load(open(p))
            ax.plot(log["steps"], log["val_loss"], "o-", color=c, ms=3, label=f"{name}: validation")
            ax.plot(log["steps"][1:], log["train_loss"], "-", color=c, alpha=0.4, label=f"{name}: train")
    ax.set_xlabel("optimisation step (batch of 16 sentences)")
    ax.set_ylabel("masked-patch reconstruction MSE")
    ax.set_title("Self-supervised adaptation of CBraMod on ZuCo 1.0")
    ax.legend(fontsize=7)
    save(fig, "ssl_training.png")


if __name__ == "__main__":
    fig_quality()
    fig_ssl()
    fig_decoding()
    fig_robustness()
    fig_generalization()
