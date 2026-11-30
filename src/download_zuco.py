"""Stream the ZuCo Normal Reading (NR) files from OSF: download one subject, extract it, delete the .mat.

The C: drive is small, so at most `--parallel` .mat files exist at any moment (peak ~2.5 GB each for ZuCo 2.0).
Subjects already present in data/extracted are skipped, so the script can be stopped and restarted.
If extraction fails the .mat file is kept for inspection and the script moves on.

Usage:  python src/download_zuco.py [--parallel 2] [--min-free-gb 4]
"""
import argparse
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import EXTRACTED, RAW, ROOT  # noqa: E402

# (subject, OSF download id, size in bytes). ZuCo 1.0 = task2-NR, ZuCo 2.0 = task1-NR, "Matlab files" folders.
ZUCO1 = [
    ("ZJS", "qwzr3", 378063605), ("ZDN", "pc9hk", 529878452), ("ZDM", "8xzbc", 659355241),
    ("ZAB", "uzve3", 666425687), ("ZMG", "cnakr", 676766949), ("ZPH", "gsf56", 800279943),
    ("ZKH", "9s6az", 814857725), ("ZGW", "4b7dm", 923423902), ("ZKB", "pfdh5", 1001713609),
    ("ZJM", "5p4yd", 1091852017), ("ZJN", "jn7x9", 1382518984), ("ZKW", "m7afd", 1421554292),
]
# The 8 smallest ZuCo 2.0 subjects (the agreed subset, ~11.9 GB)
ZUCO2 = [
    ("YAK", "8r94t", 1235552076), ("YHS", "kypmc", 1290663769), ("YAC", "6g23c", 1340390157),
    ("YFS", "zwqjc", 1404067839), ("YDR", "wpn38", 1541159278), ("YRH", "25edz", 1544909024),
    ("YDG", "g7cnq", 1748510042), ("YSD", "rjhze", 1835711329),
]


def free_gb():
    return shutil.disk_usage(RAW).free / 1e9


def fetch(subject, osf_id, size, min_free_gb):
    if (EXTRACTED / f"{subject}.pkl").exists():
        print(f"[skip] {subject} already extracted", flush=True)
        return True
    dst = RAW / f"results{subject}_NR.mat"
    while free_gb() - size / 1e9 < min_free_gb:
        print(f"[wait] {subject}: only {free_gb():.1f} GB free", flush=True)
        time.sleep(60)
    for attempt in range(5):
        if dst.exists() and dst.stat().st_size == size:
            break
        t = time.time()
        # -C - resumes a partial download
        subprocess.run(["curl", "-sL", "-C", "-", "--retry", "5", "-o", str(dst),
                        f"https://osf.io/download/{osf_id}/"], check=False)
        got = dst.stat().st_size if dst.exists() else 0
        print(f"[get ] {subject}: {got/1e6:.0f}/{size/1e6:.0f} MB in {time.time()-t:.0f} s", flush=True)
    if not dst.exists() or dst.stat().st_size != size:
        print(f"[FAIL] {subject}: download incomplete", flush=True)
        return False
    r = subprocess.run([sys.executable, str(ROOT / "src" / "extract_zuco.py"), str(dst)],
                       capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip()[-2000:], flush=True)
    if r.returncode == 0 and (EXTRACTED / f"{subject}.pkl").exists():
        dst.unlink()
        return True
    print(f"[FAIL] {subject}: extraction failed, kept {dst.name}", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=4.0)
    ap.add_argument("--only", nargs="*", help="subset of subject codes")
    a = ap.parse_args()
    # One ZuCo 2.0 file first so the HDF5 reader is exercised early, then the rest.
    jobs = [ZUCO2[0]] + ZUCO1 + ZUCO2[1:]
    if a.only:
        jobs = [j for j in jobs if j[0] in a.only]
    with ThreadPoolExecutor(a.parallel) as ex:
        res = list(ex.map(lambda j: fetch(*j, a.min_free_gb), jobs))
    print(f"done: {sum(res)}/{len(res)} subjects extracted, {free_gb():.1f} GB free")


if __name__ == "__main__":
    main()
