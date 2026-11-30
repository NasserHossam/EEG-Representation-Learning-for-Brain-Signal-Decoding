"""Run the whole pipeline after the data is downloaded (python src/download_zuco.py). Each step skips work that is
already saved, so the script can be re-run after an interruption.

    python src/run_all.py [--ssl-minutes 60]
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

from paths import CBRAMOD_SSL, FEATURES, MODELS, PROCESSED, ROOT

PY = sys.executable
SRC = ROOT / "src"
DEGRADED = ["white_snr5", "white_snr0", "white_snr-5", "chan_drop25", "chan_drop50", "muscle_snr0", "line_50hz"]


def run(*args):
    t = time.time()
    print(f"\n=== {' '.join(map(str, args))}", flush=True)
    subprocess.run([PY, *map(str, args)], check=True, cwd=ROOT)
    print(f"=== done in {(time.time() - t) / 60:.1f} min", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ssl-minutes", type=float, default=60)
    a = ap.parse_args()
    if not (PROCESSED / "meta.csv").exists() or "--redo-preprocess" in sys.argv:
        run(SRC / "preprocess.py")
    if not (FEATURES / "text_emb.npy").exists():
        run(SRC / "text_embed.py")
    if not CBRAMOD_SSL.exists():
        run(SRC / "ssl_cbramod.py", "--minutes", a.ssl_minutes)
    if not (MODELS / "cbramod_denoise_zuco.pth").exists():
        run(SRC / "ssl_cbramod.py", "--denoise", "--minutes", a.ssl_minutes)
    f = SRC / "features.py"
    run(f, "--methods", "duration", "--conditions", "clean")
    run(f, "--methods", "bandpower", "cbramod", "cbramod_ssl", "--conditions", "clean", "noise")
    run(f, "--methods", "cbramod_dn", "quality", "--conditions", "clean")
    run(f, "--methods", "bandpower", "cbramod", "cbramod_ssl", "cbramod_dn", "quality", "--conditions", *DEGRADED,
        "--rows", "test")
    run(f, "--methods", "bandpower", "cbramod", "cbramod_ssl", "cbramod_dn", "quality", "--conditions", "mix",
        "--rows", "train")
    for exp in ("decoding", "generalization", "robustness"):
        run(SRC / "experiments.py", exp)
    run(SRC / "plots.py")


if __name__ == "__main__":
    main()
