# EEG Representation Learning for Brain Signal Decoding

Can modern EEG representation models pick up language information from EEG recorded while people read sentences?
And are those representations still useful on **unseen subjects**, on **another dataset**, and when the **signal
quality drops**? This project answers these questions on ZuCo 1.0 and ZuCo 2.0 (Normal Reading task).
The brief is in `docs/EEG project description.pdf`. Results and discussion are in `docs/REPORT.md`.

- **Data:** ZuCo 1.0 NR (12 subjects, 300 sentences) + ZuCo 2.0 NR (8 of 18 subjects, 349 sentences), sentence-level EEG, 105 channels
- **Representations:** duration-only control, band power (hand-crafted baseline), **CBraMod** pretrained EEG foundation model (frozen), CBraMod **self-supervised on ZuCo** (masked patch reconstruction), CBraMod with **denoising SSL** (quality-aware)
- **Decoding:** EEG representation → MiniLM sentence embedding (ridge regression and CLIP-style contrastive alignment), evaluated by sentence retrieval
- **Controls:** noise-input control (Gaussian noise with the real sentence's length) and duration-only baseline
- CPU only, Python 3.12 (tested with torch 2.9.1, transformers 5.15, scipy 1.17)

## Main findings (details in `docs/REPORT.md`)

- On **unseen subjects**, no representation decodes the read sentence better than a **length-matched noise input**:
  band power, pretrained CBraMod and ZuCo-SSL CBraMod all fail this test. Above-chance scores (e.g. CBraMod,
  normalised rank 0.36 vs chance 0.5, p < 0.001) come from **sentence length**; reading time alone does even better (0.28).
- The one EEG-specific signal is **subject-specific**: band power beats its noise control only when the decoder has
  seen other sentences from the same person. Representations identify the *subject* at 60–92 % (chance 6 %).
- ZuCo self-supervised adaptation cuts CBraMod's reconstruction error by 44 % and lowers subject identifiability
  (71 → 60 %), but does not improve decoding.
- Robustness: CBraMod representations survive channel loss and muscle artefacts better than band power. Denoising SSL
  and degradation-augmented training help; quality weighting does not.

![EEG-to-sentence retrieval on unseen subjects](results/figures/decoding_norm_rank.png)

*Sentence retrieval on unseen test subjects (lower = better, dashed line = chance). Solid bars use the real EEG,
hatched bars use the noise-input control with the same sentence length. Real EEG and noise score the same for every
representation, and reading time alone (grey) does best, so the above-chance scores come from sentence length, not
from language content in the EEG.*

## Setup (Windows)

```
python -m venv .venv
.venv\Scripts\activate.bat
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Pretrained models (downloaded once into `models/`):
- CBraMod weights: `https://huggingface.co/weighting666/CBraMod/resolve/main/pretrained_weights.pth` → `models/cbramod_pretrained_weights.pth` (MIT licence, architecture code in `src/cbramod.py` from github.com/wjq-learning/CBraMod)
- Sentence encoder: `sentence-transformers/all-MiniLM-L6-v2` → `models/all-MiniLM-L6-v2/`

## Run

```
python src/download_zuco.py          # stream ZuCo from OSF: download, extract, delete the .mat (~21 GB transfer, ~1.5 GB kept)
python src/run_all.py                # preprocess -> embeddings -> SSL -> features -> experiments -> figures
python src/analysis.py               # EEG-vs-noise differences, subject averaging, seen-subject noise control
```

`run_all.py` skips anything already saved, so it can be re-run after an interruption. Individual steps:

| Step (brief) | Script | Output |
|---|---|---|
| 1 Data | `download_zuco.py`, `extract_zuco.py` | `data/extracted/<subject>.pkl` |
| 2 Preprocessing + quality | `preprocess.py` | `data/processed/eeg.npy`, `meta.csv` |
| 3 Representations | `text_embed.py`, `ssl_cbramod.py`, `features.py` | `models/*.pth`, `data/features/*.npz` |
| 4 Decoding + controls | `experiments.py decoding` | `results/tables/decoding_main.csv` |
| 5 Quality + robustness | `degrade.py`, `experiments.py robustness` | `results/tables/robustness*.csv`, `natural_quality.csv` |
| 6 Generalization | `experiments.py generalization` | `results/tables/generalization*.csv` |
| 7 Figures | `plots.py` | `results/figures/*.png` |

## Evaluation design

- **Subject split (fixed, `src/common.py`):** ZuCo 1.0: 8 train / 1 validation / 3 test subjects; ZuCo 2.0: 5 / 1 / 2. Test subjects are never used for training, model selection or self-supervised adaptation.
- **Sentence split:** 70 / 15 / 15 % of unique sentences.
- **Closed setting (unseen subjects, seen sentences):** match a test subject's EEG to the right sentence among all ~300 (ZuCo 1.0) or ~349 (ZuCo 2.0) sentences.
- **Open setting (unseen subjects and unseen sentences):** match among held-out sentences that no decoder saw (zero-shot through the sentence-embedding space).
- **Main metric:** normalised rank of the correct sentence (0 = always first, 0.5 = chance), with 95 % CIs from a bootstrap over sentences. Also top-1, top-5, MRR, semantic similarity of the retrieved sentence, and RSA.
- The ZuCo self-supervised adaptation uses **only ZuCo 1.0 training subjects**, so its use on ZuCo 2.0 is a cross-dataset transfer test.

## Project structure

```
EEG Representation Learning for Brain Signal Decoding/
├── README.md, requirements.txt
├── docs/            project brief (PDF) and REPORT.md
├── src/
│   ├── paths.py           all folders and signal constants
│   ├── download_zuco.py   streaming OSF download + extraction (resumable)
│   ├── extract_zuco.py    reads MATLAB v7 (ZuCo 1.0) and v7.3/HDF5 (ZuCo 2.0) result files
│   ├── preprocess.py      filtering, re-referencing, 4 s windows, subject-wise robust scaling, quality metrics
│   ├── text_embed.py      MiniLM sentence embeddings
│   ├── cbramod.py         CBraMod model (official architecture) + pooling
│   ├── ssl_cbramod.py     self-supervised adaptation on ZuCo (masked / denoising reconstruction)
│   ├── degrade.py         controlled degradations: white noise, channel loss, muscle bursts, 50 Hz line noise
│   ├── features.py        all EEG representations, on clean, degraded or noise input
│   ├── decode.py          ridge and contrastive (CLIP) decoders, bootstrap CIs, permutation p-values
│   ├── common.py          data loading, subject / sentence split, retrieval metrics, RSA
│   ├── experiments.py     decoding, generalization and robustness experiments
│   ├── analysis.py        follow-up controls: EEG minus noise, subject averaging, seen-subject noise control
│   ├── plots.py           figures
│   └── run_all.py         whole pipeline
├── models/          pretrained and adapted model weights (not in git)
├── data/            raw / extracted / processed EEG and features (not in git)
└── results/
    ├── tables/      CSV results
    ├── figures/     PNG figures
    └── logs/        download and SSL training logs
```
