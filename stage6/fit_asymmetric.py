"""Builds data/stage6_asym_fits/<family>_<spec>.csv for GJR and EGARCH (4 specs each).
Run from stage6/:  python fit_asymmetric.py [n_workers]
About 30k daily re-estimations; ~25 minutes on two cores. The notebook reads the CSVs."""
import os, sys, time, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import pandas as pd
from multiprocessing import Pool
import garch_family as gf

warnings.filterwarnings("ignore")
OUT = "data/stage6_asym_fits"
r = gf.load_returns("../stage2/data/raw/sp500_raw.csv")
dates = pd.read_csv("../stage2/data/raw/stage2_final.csv", parse_dates=["Date"])["Date"]
POS = r.index.get_indexer(dates)
assert (POS >= gf.W_ROLL - 1).all()


def job(args):
    fam, spec = args
    path = os.path.join(OUT, f"{fam}_{spec}.csv")
    if os.path.exists(path):
        return path, 0.0
    warnings.filterwarnings("ignore")
    t0 = time.time()
    df = gf.build(r, POS, fam, spec, log=lambda m: print(m, f"{time.time() - t0:.0f}s", flush=True))
    df.to_csv(path + ".tmp"); os.replace(path + ".tmp", path)
    return path, time.time() - t0


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(f, s) for f in ("egarch", "gjr") for s in gf.SPECS]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 2) as pool:
        for path, sec in pool.imap_unordered(job, jobs):
            print("DONE", path, f"{sec:.0f}s", flush=True)
