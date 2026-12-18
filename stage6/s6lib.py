"""Stage 6 forecasting engine: the Stage 5 procedure, generalised to horizon H and lookback L.

Nothing in the procedure changes from Stage 5; only H, L and the GARCH column are arguments.
* Target VIX_{t+H} (direct forecast, levels). Features VIX_{t-L+1..t} (oldest first) and,
  for the GARCH models, G_{t-L+1..t} built by the same sliding operation.
* Split: chronological 70/15/15 on sample index with EMBARGO = L - 1 + H dropped at the start
  of validation and test (the Stage 3 rule). With H = 1, L = 21 this is exactly Stage 5's
  2,561 / 528 / 528 split. The embargo guarantees that every training target is dated before
  the first validation input, and every validation target before the first test input.
* Scaling: one pooled training mean/sd for the VIX block (also applied to the target); the
  GARCH block gets its own pooled training mean/sd.
* Ridge: 40-point grid 1e-4..1e4, alpha with lowest validation RMSE. HAR: OLS on VIX_t and
  its 5- and 21-day averages (only defined for L = 21).
* LSTM: 1 layer, 32 units, linear head; Adam 1e-3, batch 64, clip 1, <= 300 epochs,
  early stopping on validation MSE (patience 25), best epoch restored; same seed and same
  shuffling generator for the pair.
* DM: Newey-West long-run variance with H-1 lags, Harvey-Leybourne-Newbold correction, t_{T-1}
  (Stage 3/5 function, unchanged). Clark-West uses the same HAC variance.
"""
import copy
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.linear_model import LinearRegression, Ridge
from scipy.stats import t as tdist, norm

ALPHAS = np.logspace(-4, 4, 40)


# ---------------------------------------------------------------- data
FAMS = ("garch", "gjr", "egarch")
SPEC_NAMES = ("roll_t", "roll_n", "exp_t", "exp_n")
HORIZONS = (1, 5, 10, 22)


def gcol(fam, spec, h):
    return f"{fam}_{spec}_gv{h}"


def load_frame(root="..", asym_dir="data/stage6_asym_fits", need_asym=True):
    """VIX (Stage 2) + every GARCH-family feature, one row per trading day, columns
    <family>_<spec>_gv<h>.  Symmetric GARCH: gv1 and gv22 are Stage 4's stored columns
    unchanged (so h = 1 reproduces Stage 5 bit for bit); gv5 and gv10 follow from Stage 4's
    stored parameter paths in closed form. GJR / EGARCH: Stage 6 fits (fit_asymmetric.py)."""
    import os
    import pandas as pd
    import garch_family as gf
    vix = pd.read_csv(f"{root}/stage2/data/raw/stage2_final.csv", parse_dates=["Date"])[["Date", "VIX"]]
    f4 = pd.read_csv(f"{root}/stage4/data/stage4_garch_features.csv", parse_dates=["Date"])
    df = vix.merge(f4[["Date", "split_stage3"] + [c for c in f4 if c.startswith("garchvol")]],
                   on="Date", how="inner", validate="one_to_one")
    pp = pd.read_csv(f"{root}/stage4/data/stage4_param_paths.csv", parse_dates=["Date"])
    for spec in SPEC_NAMES:
        p = pp[pp["spec"] == spec].sort_values("Date").reset_index(drop=True)
        assert (p["Date"].to_numpy() == df["Date"].to_numpy()).all()
        hm = gf.symmetric_from_stage4(p)
        assert np.abs(hm[1] - df[f"garchvol1_{spec}"]).max() < 1e-6
        assert np.abs(hm[22] - df[f"garchvol22_{spec}"]).max() < 1e-6
        df[gcol("garch", spec, 1)] = df[f"garchvol1_{spec}"]
        df[gcol("garch", spec, 5)] = hm[5]
        df[gcol("garch", spec, 10)] = hm[10]
        df[gcol("garch", spec, 22)] = df[f"garchvol22_{spec}"]
    params = {}
    if need_asym:
        for fam in ("gjr", "egarch"):
            for spec in SPEC_NAMES:
                a = pd.read_csv(os.path.join(asym_dir, f"{fam}_{spec}.csv"), parse_dates=["Date", "win_start", "win_end"])
                assert (a["Date"].to_numpy() == df["Date"].to_numpy()).all()
                for h in HORIZONS:
                    df[gcol(fam, spec, h)] = a[f"gv{h}"].to_numpy()
                params[(fam, spec)] = a
    df = df.drop(columns=[c for c in df if c.startswith("garchvol")])
    return df, params


class Design:
    """Windows, targets and split for one (L, H) on the merged frame df (Date, VIX, G columns)."""

    def __init__(self, df, L=21, H=1):
        self.df, self.L, self.H = df, L, H
        vix = df["VIX"].to_numpy()
        self.X = sliding_window_view(vix, L)[:-H].copy()
        self.y = vix[L - 1 + H:]
        self.origin = df["Date"].to_numpy()[L - 1: len(df) - H]       # forecast origin t
        self.target_date = df["Date"].to_numpy()[L - 1 + H:]           # t + H
        n = len(self.X)
        i_tr, i_va = int(0.70 * n), int(0.85 * n)
        emb = L - 1 + H
        self.sl = {"train": slice(None, i_tr), "val": slice(i_tr + emb, i_va), "test": slice(i_va + emb, None)}
        tr = self.X[self.sl["train"]]
        self.mu, self.sd = tr.mean(), tr.std()
        self.Xs = {k: (self.X[s] - self.mu) / self.sd for k, s in self.sl.items()}
        self.yv = {k: self.y[s] for k, s in self.sl.items()}
        self.ys = {k: (self.y[s] - self.mu) / self.sd for k, s in self.sl.items()}
        self.rw = self.X[self.sl["test"], -1]
        # no target of an earlier block may be dated on/after the first input of a later block
        for a, b in [("train", "val"), ("val", "test")]:
            last_target = self.target_date[self.sl[a]][-1]
            first_input = self.df["Date"].to_numpy()[self.sl[b].start]       # row of oldest lag
            assert last_target < first_input, (a, b)

    def unscale(self, z):
        return z * self.sd + self.mu

    def sizes(self):
        return {k: len(self.y[s]) for k, s in self.sl.items()}

    def garch(self, col):
        G = sliding_window_view(self.df[col].to_numpy(), self.L)[:-self.H].copy()
        gtr = G[self.sl["train"]]
        gm, gs = gtr.mean(), gtr.std()
        return {k: (G[s] - gm) / gs for k, s in self.sl.items()}, G


# ---------------------------------------------------------------- linear models
def har_features(M):
    return np.column_stack([M[:, -1], M[:, -5:].mean(axis=1), M[:, -21:].mean(axis=1)])


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def fit_ridge(d, Ftr, Fva):
    best = None
    for a in ALPHAS:
        m = Ridge(alpha=a).fit(Ftr, d.ys["train"])
        v = rmse(d.unscale(m.predict(Fva)), d.yv["val"])
        if best is None or v < best[1]:
            best = (a, v, m)
    return best


def linear_suite(d, gcols):
    """HAR, Ridge, and for each GARCH column: Ridge+G, same-alpha Ridge control, HAR+G."""
    out = {"Random walk": {"pred": d.rw}}
    if d.L >= 21:
        har = LinearRegression().fit(har_features(d.X[d.sl["train"]]), d.yv["train"])
        out["HAR"] = {"pred": har.predict(har_features(d.X[d.sl["test"]])), "coef": har.coef_}
    a0, v0, r0 = fit_ridge(d, d.Xs["train"], d.Xs["val"])
    out["Ridge"] = {"pred": d.unscale(r0.predict(d.Xs["test"])), "alpha": a0, "val": v0, "coef": r0.coef_}
    for col in gcols:
        Gs, Graw = d.garch(col)
        a1, v1, r1 = fit_ridge(d, np.hstack([d.Xs["train"], Gs["train"]]), np.hstack([d.Xs["val"], Gs["val"]]))
        out[f"Ridge+G|{col}"] = {"pred": d.unscale(r1.predict(np.hstack([d.Xs["test"], Gs["test"]]))),
                                 "alpha": a1, "val": v1, "coef": r1.coef_}
        ctrl = Ridge(alpha=a1).fit(d.Xs["train"], d.ys["train"])
        out[f"Ridge(a)|{col}"] = {"pred": d.unscale(ctrl.predict(d.Xs["test"])), "alpha": a1,
                                  "val": rmse(d.unscale(ctrl.predict(d.Xs["val"])), d.yv["val"])}
        if d.L >= 21:
            Ftr = np.column_stack([har_features(d.X[d.sl["train"]]), Graw[d.sl["train"]][:, -1]])
            Fte = np.column_stack([har_features(d.X[d.sl["test"]]), Graw[d.sl["test"]][:, -1]])
            hg = LinearRegression().fit(Ftr, d.yv["train"])
            out[f"HAR+G|{col}"] = {"pred": hg.predict(Fte), "coef": hg.coef_}
    return out


# ---------------------------------------------------------------- metrics and tests
def metrics(pred, d):
    y, e = d.yv["test"], pred - d.yv["test"]
    return {"rmse": rmse(pred, y), "mae": float(np.mean(np.abs(e))),
            "r2": float(1 - np.sum(e ** 2) / np.sum((y - d.yv["train"].mean()) ** 2)),
            "r2_rw": float(1 - np.sum(e ** 2) / np.sum((d.rw - y) ** 2))}


def _lrv(u, nlags):
    v = np.mean(u ** 2)
    for k in range(1, nlags + 1):
        v += 2 * (1 - k / (nlags + 1)) * np.mean(u[k:] * u[:-k])
    return v


def dm_test(e1, e2, h=1, power=2, nlags=None):
    """Identical to Stages 3 and 5. Negative = first forecast more accurate."""
    d = np.abs(e1) ** power - np.abs(e2) ** power
    T = len(d); dbar = d.mean()
    lrv = _lrv(d - dbar, h - 1 if nlags is None else nlags)
    stat = dbar / np.sqrt(lrv / T)
    stat *= np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(stat), float(2 * (1 - tdist.cdf(abs(stat), df=T - 1)))


def clark_west(y, p_small, p_big, h=1):
    """Clark-West (2007) for nested models, one-sided (H1: big model better), HAC with h-1 lags."""
    f = (y - p_small) ** 2 - ((y - p_big) ** 2 - (p_small - p_big) ** 2)
    T = len(f)
    stat = f.mean() / np.sqrt(_lrv(f - f.mean(), h - 1) / T)
    return float(stat), float(1 - norm.cdf(stat))


# ---------------------------------------------------------------- LSTM
def lstm_run(d, Gs, seed, epochs=300, patience=25, lr=1e-3, batch=64):
    """Trains one network (Gs=None -> VIX only) with the Stage 5 rule; returns val/test forecasts."""
    import torch, torch.nn as nn
    from torch.utils.data import TensorDataset, DataLoader

    class LSTMForecaster(nn.Module):
        def __init__(self, n_inputs=1, hidden=32, layers=1):
            super().__init__()
            self.lstm = nn.LSTM(input_size=n_inputs, hidden_size=hidden, num_layers=layers, batch_first=True)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :])

    T_ = lambda a: torch.tensor(a, dtype=torch.float32)
    if Gs is None:
        seqs = {k: T_(d.Xs[k]).unsqueeze(-1) for k in d.Xs}
    else:
        seqs = {k: T_(np.stack([d.Xs[k], Gs[k]], axis=-1)) for k in d.Xs}
    ytr, yva = T_(d.ys["train"]).unsqueeze(-1), T_(d.ys["val"]).unsqueeze(-1)
    lossf = nn.MSELoss()
    torch.manual_seed(seed); np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(seqs["train"], ytr), batch_size=batch, shuffle=True, generator=g)
    model = LSTMForecaster(seqs["train"].shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, bad, stopped = float("inf"), None, 0, epochs
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in dl:
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(seqs["val"]), yva).item()
        if vl < best_val - 1e-7:
            best_val, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= patience:
            stopped = ep; break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pv = d.unscale(model(seqs["val"]).squeeze(-1).numpy())
        pt = d.unscale(model(seqs["test"]).squeeze(-1).numpy())
    return {"val_pred": pv, "test_pred": pt, "stopped": stopped,
            "val_rmse": rmse(pv, d.yv["val"]), "test_rmse": rmse(pt, d.yv["test"])}


# ---------------------------------------------------------------- regimes
def regime_test(e_g, e_0, high, h=1, power=2):
    """Conditional predictive ability by regime (Giacomini-White style).
    d_t = |e_g|^p - |e_0|^p regressed on [1(normal), 1(high)] with Newey-West(h-1) errors.
    Negative coefficient = the GARCH model is more accurate in that regime. Also returns the
    Wald p-value for equal mean loss differential in the two regimes."""
    import statsmodels.api as sm
    d = np.abs(e_g) ** power - np.abs(e_0) ** power
    Z = np.column_stack([~high, high]).astype(float)
    m = sm.OLS(d, Z).fit(cov_type="HAC", cov_kwds={"maxlags": max(h - 1, 0)})
    w = m.t_test([1, -1])
    return {"d_normal": m.params[0], "t_normal": m.tvalues[0], "p_normal": m.pvalues[0],
            "d_high": m.params[1], "t_high": m.tvalues[1], "p_high": m.pvalues[1],
            "p_equal": float(w.pvalue)}


def recursive_linear(df, H, gcols, first_year=2017, L=21, val_frac=0.15):
    """Pseudo out-of-sample, re-estimated once a year (linear models only).
    For each calendar year Y, forecasts every target dated in Y. Models are estimated on
    all earlier samples with the Stage 3 rule applied inside that history: the last 15% is the
    validation block for Ridge's alpha, with an embargo of L-1+H before it and before Y.
    Returns a frame of forecasts (one row per target), comparable across models."""
    import pandas as pd
    vix = df["VIX"].to_numpy()
    X = sliding_window_view(vix, L)[:-H].copy(); y = vix[L - 1 + H:]
    tdate = pd.to_datetime(df["Date"].to_numpy()[L - 1 + H:])
    G = {c: sliding_window_view(df[c].to_numpy(), L)[:-H].copy() for c in gcols}
    emb = L - 1 + H
    rows = []
    for Y in range(first_year, tdate[-1].year + 1):
        oos = np.where(tdate.year == Y)[0]
        if len(oos) == 0:
            continue
        n_hist = oos[0] - emb                          # samples 0..n_hist-1 are history
        n_fit = int((1 - val_frac) * n_hist)
        fit, val = slice(0, n_fit), slice(n_fit + emb, n_hist)
        mu, sd = X[fit].mean(), X[fit].std()
        sc = lambda A: (A - mu) / sd
        un = lambda z: z * sd + mu
        pred = {"Random walk": X[oos, -1]}
        har = LinearRegression().fit(har_features(X[fit]), y[fit])     # same block as Ridge (Stage 3 rule)
        pred["HAR"] = har.predict(har_features(X[oos]))

        def ridge(Ffit, Fval, Foos):
            best = None
            for a in ALPHAS:
                m = Ridge(alpha=a).fit(Ffit, sc(y[fit]))
                v = rmse(un(m.predict(Fval)), y[val])
                if best is None or v < best[0]:
                    best = (v, m, a)
            return un(best[1].predict(Foos)), best[2]

        pred["Ridge"], _ = ridge(sc(X[fit]), sc(X[val]), sc(X[oos]))
        for c in gcols:
            gm, gs = G[c][fit].mean(), G[c][fit].std()
            gsc = lambda A: (A - gm) / gs
            pred[f"Ridge+G|{c}"], _ = ridge(np.hstack([sc(X[fit]), gsc(G[c][fit])]),
                                            np.hstack([sc(X[val]), gsc(G[c][val])]),
                                            np.hstack([sc(X[oos]), gsc(G[c][oos])]))
            hg = LinearRegression().fit(np.column_stack([har_features(X[fit]), G[c][fit][:, -1]]), y[fit])
            pred[f"HAR+G|{c}"] = hg.predict(np.column_stack([har_features(X[oos]), G[c][oos, -1]]))
        # the last history target must be dated before the first OOS input
        assert tdate[n_hist - 1] < pd.Timestamp(df["Date"].iloc[oos[0]])
        rows.append(pd.DataFrame({"target_date": tdate[oos], "VIX_t": X[oos, -1], "y": y[oos], "year": Y, **pred}))
    return pd.concat(rows, ignore_index=True)
