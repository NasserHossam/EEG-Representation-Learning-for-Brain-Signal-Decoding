"""Every folder and shared constant used by the project, defined in one place.

Run every script from the project folder, for example:  python src/extract_zuco.py
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW = DATA / "raw"                 # downloaded resultsXXX_NR.mat files (deleted after extraction)
EXTRACTED = DATA / "extracted"     # one .pkl per subject: sentence EEG at 200 Hz + text + quality info
PROCESSED = DATA / "processed"     # preprocessed fixed-length tensors + metadata table
FEATURES = DATA / "features"       # EEG representations (one .npy per method) + sentence embeddings

MODELS = ROOT / "models"
CBRAMOD_WEIGHTS = MODELS / "cbramod_pretrained_weights.pth"
CBRAMOD_SSL = MODELS / "cbramod_ssl_zuco.pth"
TEXT_MODEL = MODELS / "all-MiniLM-L6-v2"

RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
LOGS = RESULTS / "logs"

# Signal constants
FS_RAW = 500          # ZuCo sampling rate
FS = 200              # target rate (CBraMod was pretrained at 200 Hz, 1 s patches)
WINDOW_S = 4          # fixed analysis window from sentence onset, in seconds
N_PATCH = WINDOW_S    # one CBraMod patch per second
N_CH = 105            # ZuCo channels after the authors' bad-channel / outer-ring removal

for _p in (RAW, EXTRACTED, PROCESSED, FEATURES, MODELS, TABLES, FIGURES, LOGS):
    _p.mkdir(parents=True, exist_ok=True)
