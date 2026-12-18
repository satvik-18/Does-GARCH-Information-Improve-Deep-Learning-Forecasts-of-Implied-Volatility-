"""Trains every Stage 6 LSTM once and caches its forecasts in results/lstm_cache/.
Run from stage6/:  python run_lstms.py [group ...]   (groups: main, lookback)
The notebook reads the cache, and calls the same s6lib.lstm_run for anything missing."""
import os, sys, time
import numpy as np
import torch
import s6lib as S

torch.set_num_threads(1)
CACHE = "results/lstm_cache"
SEEDS = range(10)


def key(L, H, col, seed):
    return os.path.join(CACHE, f"L{L}_H{H}_{col or 'none'}_s{seed}.npz")


def jobs(group, have_asym):
    out = []
    if group == "main":
        for H in S.HORIZONS:
            cols = [None, S.gcol("garch", "exp_t", H)]
            if have_asym:
                cols += [S.gcol("gjr", "exp_t", H), S.gcol("egarch", "exp_t", H)]
            out += [(21, H, c, s) for s in SEEDS for c in cols]
    elif group == "lookback":
        for L in (5, 10, 20):
            for H in (1, 22):
                out += [(L, H, c, s) for s in range(5) for c in (None, S.gcol("garch", "exp_t", H))]
    return out


if __name__ == "__main__":
    os.makedirs(CACHE, exist_ok=True)
    have_asym = os.path.exists("data/stage6_asym_fits/egarch_exp_t.csv") and os.path.exists("data/stage6_asym_fits/gjr_exp_t.csv")
    df, _ = S.load_frame(need_asym=have_asym)
    designs = {}
    groups = [a for a in sys.argv[1:] if not a.startswith("--")] or ["main"]
    todo = [j for g in groups for j in jobs(g, have_asym) if not os.path.exists(key(*j))]
    if "--reverse" in sys.argv:          # a second worker takes the list from the other end
        todo = todo[::-1]
    print(f"{len(todo)} networks to train (asymmetric features available: {have_asym})", flush=True)
    t0 = time.time()
    for n, (L, H, col, seed) in enumerate(todo, 1):
        lock = key(L, H, col, seed) + ".lock"
        if os.path.exists(key(L, H, col, seed)) or os.path.exists(lock):
            continue                     # finished, or claimed by the other worker
        open(lock, "w").close()
        d = designs.setdefault((L, H), S.Design(df, L, H))
        Gs = d.garch(col)[0] if col else None
        r = S.lstm_run(d, Gs, seed)
        np.savez(key(L, H, col, seed), val_pred=r["val_pred"], test_pred=r["test_pred"], stopped=r["stopped"])
        os.remove(lock)
        print(f"[{n}/{len(todo)}] L{L} H{H} {col or 'VIX only':22s} seed {seed}: test {r['test_rmse']:.4f} "
              f"ep {r['stopped']}  ({time.time() - t0:.0f}s)", flush=True)
