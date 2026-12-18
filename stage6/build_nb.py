"""Writes Stage6_Robustness_Extensions.ipynb from the cell list below (code + prose).
Prose cells marked with {{KEY}} are filled from notes.json after the first execution."""
import json, sys, os
import nbformat as nbf

NOTES = json.load(open("notes.json")) if os.path.exists("notes.json") else {}
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))
def note(key):
    md(NOTES.get(key, f"*[{key}: interpretation written after execution]*"))

# =====================================================================================
md(r"""
# Stage 6 — Robustness and Extensions

**Does GARCH Information Improve Deep-Learning Forecasts of Implied Volatility?**

---

**Main question.** Stage 5 found that, one day ahead, a symmetric GARCH(1,1) variable adds
nothing to past VIX (Ridge: small, insignificant gain; LSTM: significantly worse). Stage 6 asks
whether GARCH becomes useful **under other horizons or better volatility specifications**.

| Part | Brief | What is done here |
|---|---|---|
| 6.1 | Longer horizons | $h = 5, 10, 22$ (and $h=1$ as the Stage 5 anchor). Same pairs: VIX-only vs VIX + GARCH, for HAR, Ridge and LSTM. GARCH variable is the **horizon-matched** expected volatility $\mathrm{GARCHVOL}_{t,h}$; at $h=22$ that is exactly the Stage 4 22-day measure. RMSE, MAE, OOS $R^2$, DM. |
| 6.2 | Asymmetric GARCH | GJR-GARCH(1,1,1) and EGARCH(1,1,1) re-estimated **every day** on returns up to $t$, exactly as Stage 4. Symmetric vs GJR vs EGARCH on identical samples, at every horizon, in Ridge and in the LSTM. |
| 6.3 | Market regimes | Calm vs high-volatility days (VIX$_t \ge 25$ at the forecast origin, ≈ the training 90th percentile; 20 as a check). Conditional (Giacomini–White style) tests on the test block, and a **recursive 2017–2026 evaluation** of the linear models so that COVID and 2022 are in the stress sample. |
| 6.4 | Limited robustness | Lookbacks of 5, 10 and 20 days; rolling vs expanding GARCH and Gaussian vs Student-$t$ for all three families; 1-day vs horizon-matched vs 22-day measure. |

**What is held fixed from Stage 5.** The split rule (70/15/15 chronological, embargo $L-1+H$),
the scaling, the Ridge grid and validation rule, the LSTM architecture and training rule, the
ten paired seeds, the DM function, and the GARCH specification chosen on validation in Stage 5
(**expanding window, Student-$t$**) as the headline for every family. At $h=1$, $L=21$ the
symmetric results reproduce Stage 5 exactly; that is checked below.

**Code layout.** `garch_family.py` (GARCH / GJR / EGARCH real-time estimation and multi-step
variance forecasts), `fit_asymmetric.py` (runs the ~29,000 daily GJR and EGARCH fits and
writes `data/stage6_asym_fits/`), `s6lib.py` (the Stage 5 forecasting procedure with $h$, $L$
and the GARCH column as arguments), `run_lstms.py` (trains and caches the networks in
`results/lstm_cache/`). This notebook re-trains any network whose cache file is missing.
""")

md("## 0. Environment")
code(r"""
import os, sys, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import torch, sklearn, scipy, arch, statsmodels
from scipy.stats import t as tdist, wilcoxon, binomtest
from arch import arch_model
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
import garch_family as gf
import s6lib as S

torch.set_num_threads(1)
print("python", sys.version.split()[0], "| torch", torch.__version__, "| arch", arch.__version__,
      "| numpy", np.__version__, "| pandas", pd.__version__, "| sklearn", sklearn.__version__,
      "| statsmodels", statsmodels.__version__)

PALETTE = {"garch": "#2a78d6", "gjr": "#eb6834", "egarch": "#1baf7a", "base": "#52514e"}
FAM_LABEL = {"garch": "GARCH", "gjr": "GJR", "egarch": "EGARCH"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#dddddd"
plt.rcParams.update({
    "figure.figsize": (9, 3.6), "figure.dpi": 110, "savefig.dpi": 140, "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK,
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.alpha": 0.7,
    "xtick.color": INK_MUTED, "ytick.color": INK_MUTED, "legend.frameon": False, "lines.linewidth": 1.5})
FIG_DIR, RES_DIR, CACHE = "figures", "results", "results/lstm_cache"
for p in (FIG_DIR, RES_DIR, CACHE): os.makedirs(p, exist_ok=True)
HEAD_SPEC = "exp_t"            # Stage 5's validation choice, held fixed for every family
H_LIST = S.HORIZONS            # (1, 5, 10, 22)
""")

# =====================================================================================
md(r"""
## 1. Data and the three GARCH families

All GARCH variables are in annualised VIX points and are known at the close of day $t$ (the
S&P 500 closes at 16:00 ET, the VIX at 16:15 ET). For each family, specification and horizon
$h\in\{1,5,10,22\}$:
$$\mathrm{GARCHVOL}_{t,h}=\sqrt{\tfrac{252}{h}\textstyle\sum_{k=1}^{h}E_t\,\sigma^2_{t+k}} .$$

* **GARCH(1,1)** — $\sigma^2_t=\omega+\alpha\varepsilon^2_{t-1}+\beta\sigma^2_{t-1}$. Stage 4's stored
  one-day and 22-day measures are used unchanged; the 5- and 10-day measures follow in closed
  form from Stage 4's stored daily parameter paths.
* **GJR-GARCH(1,1,1)** — adds $\gamma\,\varepsilon^2_{t-1}\mathbf 1(\varepsilon_{t-1}<0)$: falls raise
  variance by more than rises of the same size ($\gamma>0$).
* **EGARCH(1,1,1)** — $\ln\sigma^2_t=\omega+\alpha(|z_{t-1}|-\sqrt{2/\pi})+\gamma z_{t-1}+\beta\ln\sigma^2_{t-1}$;
  $\gamma<0$ is the leverage effect. A large *rise* can even lower volatility.

GJR and EGARCH are estimated exactly as Stage 4 estimated GARCH: refit every trading day,
cold start, on returns up to and including day $t$ (rolling 2,500 days, or expanding from
1990), with one warm-start retry from the day-$(t-1)$ estimate if a fit fails to converge.

**One technical point (EGARCH).** Under Student-$t$ innovations $E_t\sigma^2_{t+k}$ is *infinite*
for $k\ge2$, because $\sigma^2_{t+k}$ contains $\exp(\beta^{j}\alpha|z|)$ and the $t$ distribution
has no moment generating function. The EGARCH multi-step forecasts therefore use the product
formula $E_t\sigma^2_{t+k}=e^{\omega\sum_{i<k-1}\beta^i}(\sigma^2_{t+1})^{\beta^{k-1}}\prod_{j=0}^{k-2}M(\beta^j)$
with $M(s)=E[e^{s\,g(z)}]$ evaluated over the fit's own standardised residuals (all dated
$\le t$): an exact, simulation-free form of filtered historical simulation. It is checked
against arch's bootstrap simulator in Section 2.
""")
code(r"""
R = gf.load_returns("../stage2/data/raw/sp500_raw.csv")
df, PARAMS = S.load_frame()
FEATS = [c for c in df if c.split("_")[0] in S.FAMS]
assert len(df) == 3680 and df["Date"].is_monotonic_increasing
assert len(FEATS) == 3 * 4 * 4 and np.isfinite(df[FEATS].to_numpy()).all()
print(f"{len(df)} trading days, {df.Date.iloc[0].date()} -> {df.Date.iloc[-1].date()};  {len(FEATS)} GARCH-family features")
print(df[["Date", "VIX"] + [S.gcol(f, HEAD_SPEC, 1) for f in S.FAMS]].iloc[[0, -1]].to_string(index=False))
""")

# =====================================================================================
md(r"""
## 2. Leakage and correctness checks on the new fits

Four checks, mirroring Stage 4:
1. **Bookkeeping.** Every fit's estimation window ends on its own date $t$; rolling windows are
   exactly 2,500 returns; expanding windows start on the first 1990 return. Convergence counts.
2. **Alternative-future test.** For 8 dates, every return *after* $t$ is replaced, once by a
   bootstrap resample and once by wild fat-tailed noise with a −20% crash on day $t+1$, and the
   feature at $t$ is recomputed. It must not move at all.
3. **Hand recursions.** The one-step variance must equal the model recursion evaluated at $t$;
   GJR multi-step must equal arch's analytic forecast.
4. **EGARCH multi-step** must agree with arch's own bootstrap simulation (20,000 paths) within
   Monte Carlo error.
""")
code(r"""
rows = []
for (fam, spec), a in PARAMS.items():
    assert (a["win_end"].to_numpy() == a["Date"].to_numpy()).all(), (fam, spec)
    if spec.startswith("roll"): assert (a["n_obs"] == gf.W_ROLL).all()
    else: assert (a["win_start"] == R.index[0]).all()
    rows.append({"model": f"{fam}_{spec}", "fits": len(a), "converged first time": int((a.converged.eq(1) & a.retried.eq(0)).sum()),
                 "needed retry": int(a.retried.sum()), "not converged after retry": int((a.converged == 0).sum())})
audit = pd.DataFrame(rows)
print(audit.to_string(index=False))
print(f"\ntotal daily re-estimations: {audit['fits'].sum():,}")
""")
code(r"""
POS = R.index.get_indexer(df["Date"])
def perturb_after(t_star, seed, kind):
    g = np.random.default_rng(seed); rp = R.copy(); after = rp.index > t_star
    if kind == "plausible":
        rp[after] = g.choice(R.loc[df.Date.iloc[0]:].to_numpy(), after.sum(), replace=True)
    else:
        rp[after] = g.standard_t(3, after.sum()) * 5.0; rp.iloc[np.argmax(after)] = -20.0
    return rp

rng = np.random.default_rng(11)
test_k = np.sort(rng.choice(len(df) - 1, 8, replace=False))
worst, n_cmp = 0.0, 0
for k in test_k:
    t_star = df.Date.iloc[k]
    for kind in ("plausible", "wild"):
        rp = perturb_after(t_star, k, kind)
        assert (rp.loc[:t_star] == R.loc[:t_star]).all()
        for (fam, spec), a in PARAMS.items():
            if a["retried"].iloc[k]: continue
            scheme, dist = gf.SPECS[spec]
            out = gf.fit_forecast(gf.estimation_window(rp, POS[k], scheme), fam, dist)[2]
            worst = max(worst, max(abs(out[f"gv{h}"] - a[f"gv{h}"].iloc[k]) for h in gf.HORIZONS)); n_cmp += 1
print(f"{n_cmp} comparisons (8 dates x 2 alternative futures x 8 GJR/EGARCH specs): "
      f"max change in any GARCHVOL_h when the future is rewritten = {worst:.1e}")
assert worst < 1e-8
""")
code(r"""
max1, maxgjr = 0.0, 0.0
for k in rng.choice(len(df), 6, replace=False):
    win = gf.estimation_window(R, POS[k], "expanding")
    for fam in S.FAMS:
        res, path, _ = gf.fit_forecast(win, fam, "t")
        p = res.params; e = win.iloc[-1] - p["mu"]; s2 = res.conditional_volatility.iloc[-1] ** 2
        if fam == "garch":  hand = p["omega"] + p["alpha[1]"] * e**2 + p["beta[1]"] * s2
        elif fam == "gjr":  hand = p["omega"] + (p["alpha[1]"] + p["gamma[1]"] * (e < 0)) * e**2 + p["beta[1]"] * s2
        else:
            z = e / np.sqrt(s2)
            hand = np.exp(p["omega"] + p["alpha[1]"] * (abs(z) - gf.EG_C) + p["gamma[1]"] * z + p["beta[1]"] * np.log(s2))
        max1 = max(max1, abs(hand - path[0]) / path[0])
        if fam != "egarch":
            a22 = res.forecast(horizon=22, reindex=False).variance.iloc[0].to_numpy()
            maxgjr = max(maxgjr, np.abs(a22 - path).max())
print(f"one-step: max relative |hand recursion - arch| = {max1:.1e};  GARCH/GJR 22-step path vs arch analytic: {maxgjr:.1e}")
assert max1 < 1e-10 and maxgjr < 1e-10

for d_str in ["2020-03-16", "2025-04-09"]:
    k = df.index[df.Date == d_str][0]
    win = gf.estimation_window(R, POS[k], "expanding")
    res, path, _ = gf.fit_forecast(win, "egarch", "t")
    b = res.forecast(horizon=22, method="bootstrap", simulations=20000, reindex=False,
                     random_state=np.random.RandomState(0)).simulations.variances[0]
    assert np.allclose(b[:, 0], path[0])                      # step 1 is known at t: no simulation noise
    z = (b.mean(0)[1:] - path[1:]) / (b.std(0)[1:] / np.sqrt(len(b)))
    print(f"EGARCH {d_str}: closed form vs bootstrap MC, steps 2-22, max |z| = {np.abs(z).max():.2f}; "
          f"GARCHVOL_22 closed form {np.sqrt(252/22*path.sum()):.2f} vs MC {np.sqrt(252/22*b.mean(0).sum()):.2f}")
""")
note("checks")

# =====================================================================================
md(r"""
## 3. Is the asymmetry real in these data?

Before forecasting, two checks that GJR and EGARCH are not just different labels for the
same thing: (i) the real-time asymmetry parameters, and (ii) the likelihood on returns up to
the end of the training block only (so validation and test data play no part).
""")
code(r"""
psum = []
for fam in ("gjr", "egarch"):
    for spec in S.SPEC_NAMES:
        a = PARAMS[(fam, spec)]
        psum.append({"model": f"{fam}_{spec}", "gamma min": a.gamma.min(), "gamma median": a.gamma.median(),
                     "gamma max": a.gamma.max(), "alpha median": a.alpha.median(),
                     "share of days with leverage sign": (a.gamma > 0).mean() if fam == "gjr" else (a.gamma < 0).mean(),
                     "persistence median": a.persistence.median(), "nu median": a.nu.median()})
psum = pd.DataFrame(psum)
print(psum.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

d1 = S.Design(df, 21, 1)
last_train_origin = d1.origin[d1.sl["train"]][-1]
r_tr = R.loc[:last_train_origin]
ll = []
for fam in S.FAMS:
    vol, o = gf.FAMILIES[fam]
    res = arch_model(r_tr, mean="Constant", vol=vol, p=1, o=o, q=1, dist="t").fit(disp="off")
    ll.append({"model": FAM_LABEL[fam], "log-lik": res.loglikelihood, "BIC": res.bic, "params": len(res.params),
               "gamma (t-stat)": f"{res.params.get('gamma[1]', np.nan):+.4f} ({res.tvalues.get('gamma[1]', np.nan):+.1f})"})
ll = pd.DataFrame(ll)
print(f"\nStudent-t fits on returns 1990-01-03 .. {pd.Timestamp(last_train_origin).date()} (end of training block):")
print(ll.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
ll.to_csv(f"{RES_DIR}/stage6_family_likelihood.csv", index=False)
psum.to_csv(f"{RES_DIR}/stage6_asym_params.csv", index=False)
""")
md(r"""
### 3.1 Do the asymmetric features track the VIX more closely?

The mechanism Stage 5 identified is that implied volatility falls after rallies while a
symmetric GARCH rises. On the **training block only**, compare each family's one-day feature
with the VIX: in levels, in daily changes, and on large up and down days.
""")
code(r"""
tr_mask = (df["split_stage3"] == "train").to_numpy()
ret_t = R.loc[df.Date].to_numpy()
dv = np.r_[np.nan, np.diff(df.VIX.to_numpy())]
desc = []
for fam in S.FAMS:
    g = df[S.gcol(fam, HEAD_SPEC, 1)].to_numpy(); dg = np.r_[np.nan, np.diff(g)]
    m = tr_mask & ~np.isnan(dg)
    up, dn = m & (ret_t > 2), m & (ret_t < -2)
    desc.append({"feature": f"{FAM_LABEL[fam]} 1-day", "mean": g[tr_mask].mean(), "VIX - G (mean)": (df.VIX.to_numpy() - g)[tr_mask].mean(),
                 "corr levels": np.corrcoef(g[tr_mask], df.VIX.to_numpy()[tr_mask])[0, 1],
                 "corr daily changes": np.corrcoef(dg[m], dv[m])[0, 1],
                 f"mean dG on r>+2% ({up.sum()} d)": dg[up].mean(), f"mean dG on r<-2% ({dn.sum()} d)": dg[dn].mean()})
desc.append({"feature": "VIX", "mean": df.VIX[tr_mask].mean(), "VIX - G (mean)": np.nan, "corr levels": 1.0, "corr daily changes": 1.0,
             f"mean dG on r>+2% ({up.sum()} d)": dv[up].mean(), f"mean dG on r<-2% ({dn.sum()} d)": dv[dn].mean()})
desc = pd.DataFrame(desc)
print(desc.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
desc.to_csv(f"{RES_DIR}/stage6_feature_descriptives.csv", index=False)
""")
code(r"""
apr = (df.Date >= "2025-04-01") & (df.Date <= "2025-04-25")
tab = pd.DataFrame({"date": df.Date[apr].dt.date, "S&P ret %": ret_t[apr], "VIX": df.VIX[apr],
                    **{FAM_LABEL[f]: df[S.gcol(f, HEAD_SPEC, 1)][apr] for f in S.FAMS}})
print(tab.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
""")
note("asym")

# =====================================================================================
md(r"""
## 4. The forecasting runs (6.1 and 6.2 together)

For each horizon $h\in\{1,5,10,22\}$ and lookback $L=21$:
* the reference models: random walk ($\hat y=\mathrm{VIX}_t$), HAR;
* Ridge and LSTM on past VIX alone;
* Ridge + $G$, LSTM + $G$ and HAR + $G$ for $G$ = the horizon-matched expanding Student-$t$
  measure of **each** family (GARCH, GJR, EGARCH);
* the same-penalty Ridge control for each (Stage 5 §6.4).

The LSTM forecast is the average over ten seeds; every GARCH-LSTM is trained on the same ten
seeds as the VIX-only LSTM, so per-seed differences are paired. Split sizes shrink slightly
with $h$ because the embargo is $L-1+H$.
""")
code(r"""
SEEDS = list(range(10))
# The 220 trained networks ship as results/lstm_cache.zip; unpack once so nothing is retrained.
import zipfile
if not any(f.endswith(".npz") for f in os.listdir(CACHE)) and os.path.exists(f"{RES_DIR}/lstm_cache.zip"):
    zipfile.ZipFile(f"{RES_DIR}/lstm_cache.zip").extractall(CACHE)
print(f"{sum(f.endswith('.npz') for f in os.listdir(CACHE))} cached networks in {CACHE}")
def cache_key(L, H, col, seed): return os.path.join(CACHE, f"L{L}_H{H}_{col or 'none'}_s{seed}.npz")

def get_lstm(d, col, seeds=SEEDS):
    # Load the cached network forecasts, training any that are missing with the Stage 5 rule.
    runs = []
    for s in seeds:
        f = cache_key(d.L, d.H, col, s)
        if not os.path.exists(f):
            r = S.lstm_run(d, d.garch(col)[0] if col else None, s)
            np.savez(f, val_pred=r["val_pred"], test_pred=r["test_pred"], stopped=r["stopped"])
        z = np.load(f)
        runs.append({"seed": s, "val": z["val_pred"], "test": z["test_pred"], "stopped": int(z["stopped"]),
                     "val_rmse": S.rmse(z["val_pred"], d.yv["val"]), "test_rmse": S.rmse(z["test_pred"], d.yv["test"])})
    return runs

MAIN = {}
t0 = time.time()
for H in H_LIST:
    d = S.Design(df, 21, H)
    cols = {f: S.gcol(f, HEAD_SPEC, H) for f in S.FAMS}
    lin = S.linear_suite(d, list(cols.values()))
    pred, info = {"Random walk": lin["Random walk"]["pred"], "HAR": lin["HAR"]["pred"], "Ridge": lin["Ridge"]["pred"]}, {}
    info["Ridge"] = lin["Ridge"]
    runs = {"LSTM": get_lstm(d, None)}
    for f, c in cols.items():
        L_ = FAM_LABEL[f]
        pred[f"HAR + {L_}"] = lin[f"HAR+G|{c}"]["pred"];   info[f"HAR + {L_}"] = lin[f"HAR+G|{c}"]
        pred[f"Ridge + {L_}"] = lin[f"Ridge+G|{c}"]["pred"]; info[f"Ridge + {L_}"] = lin[f"Ridge+G|{c}"]
        pred[f"Ridge(a) {L_}"] = lin[f"Ridge(a)|{c}"]["pred"]; info[f"Ridge(a) {L_}"] = lin[f"Ridge(a)|{c}"]
        runs[f"LSTM + {L_}"] = get_lstm(d, c)
    for k, rr in runs.items():
        pred[k] = np.mean([r["test"] for r in rr], axis=0)
    MAIN[H] = {"d": d, "pred": pred, "info": info, "runs": runs, "cols": cols}
    print(f"h = {H:2d}: train/val/test = {d.sizes()['train']}/{d.sizes()['val']}/{d.sizes()['test']}, "
          f"test targets {str(d.target_date[d.sl['test']][0])[:10]} -> {str(d.target_date[d.sl['test']][-1])[:10]}  ({time.time()-t0:.0f}s)")

# anchor: h = 1 reproduces Stage 5
s5 = pd.read_csv("../stage5/results/stage5_extended.csv").set_index("Model")["RMSE"]
m1 = MAIN[1]
for a, b in [("HAR", "HAR"), ("Ridge", "Ridge"), ("Ridge + GARCH", "Ridge + GARCH"), ("HAR + GARCH", "HAR + GARCH"),
             ("Ridge(a) GARCH", "Ridge (alpha of R+G)"), ("LSTM", "LSTM"), ("LSTM + GARCH", "LSTM + GARCH")]:
    mine = S.rmse(m1["pred"][a], m1["d"].yv["test"])
    print(f"   {a:16s} {mine:.6f}   Stage 5 {s5[b]:.6f}   diff {mine - s5[b]:+.1e}")
    assert abs(mine - s5[b]) < 5e-4
""")
note("anchor")

code(r"""
def row(H, name, ref=None):
    m = MAIN[H]; d = m["d"]; p = m["pred"][name]; met = S.metrics(p, d)
    out = {"h": H, "Model": name, "RMSE": met["rmse"], "MAE": met["mae"], "OOS R2": met["r2"], "OOS R2 vs RW": met["r2_rw"]}
    if ref is not None:
        s2, p2 = S.dm_test(p - d.yv["test"], m["pred"][ref] - d.yv["test"], h=H)
        s1, p1 = S.dm_test(p - d.yv["test"], m["pred"][ref] - d.yv["test"], h=H, power=1)
        out.update({"DM vs": ref, "DM (MSE)": s2, "p (MSE)": p2, "DM (MAE)": s1, "p (MAE)": p1})
    return out

def seed_stats(H, fam_label):
    a, b = MAIN[H]["runs"]["LSTM"], MAIN[H]["runs"][f"LSTM + {fam_label}"]
    dd = np.array([y["test_rmse"] - x["test_rmse"] for x, y in zip(a, b)])
    dv_ = np.array([y["val_rmse"] - x["val_rmse"] for x, y in zip(a, b)])
    tp = 2 * (1 - tdist.cdf(abs(dd.mean() / (dd.std(ddof=1) / np.sqrt(len(dd)))), len(dd) - 1))
    return {"h": H, "GARCH input": fam_label, "mean paired test diff": dd.mean(), "seeds better (test)": int((dd < 0).sum()),
            "paired t p": tp, "Wilcoxon p": wilcoxon(dd).pvalue, "seeds better (val)": int((dv_ < 0).sum()),
            "mean paired val diff": dv_.mean()}
""")

# ---------------------------------------------------------------- 6.1
md(r"""
## 5. Stage 6.1 — Longer forecast horizons (symmetric GARCH)

The Stage 5 table, repeated at each horizon. The DM column tests each GARCH model against its
own no-GARCH counterpart, and each no-GARCH model against the random walk. Negative DM = the
first model is more accurate. For $h>1$ the forecast errors overlap, so the long-run variance
uses $h-1$ Newey–West lags with the Harvey–Leybourne–Newbold correction (as Stages 3 and 5 set up).
""")
code(r"""
T61 = []
for H in H_LIST:
    for name, ref in [("Random walk", None), ("HAR", "Random walk"), ("HAR + GARCH", "HAR"), ("Ridge", "Random walk"),
                      ("Ridge + GARCH", "Ridge"), ("LSTM", "Random walk"), ("LSTM + GARCH", "LSTM")]:
        T61.append(row(H, name, ref))
T61 = pd.DataFrame(T61)
show = T61[["h", "Model", "RMSE", "MAE", "OOS R2", "OOS R2 vs RW", "DM vs", "DM (MSE)", "p (MSE)", "DM (MAE)", "p (MAE)"]]
print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep=""))
T61.to_csv(f"{RES_DIR}/stage6_1_horizons.csv", index=False)
""")
code(r"""
cw = []
for H in H_LIST:
    m = MAIN[H]; d = m["d"]; y = d.yv["test"]
    for small, big in [("Ridge", "Ridge + GARCH"), ("Ridge(a) GARCH", "Ridge + GARCH"), ("HAR", "HAR + GARCH")]:
        s, p = S.clark_west(y, m["pred"][small], m["pred"][big], h=H)
        cw.append({"h": H, "nested test": f"{small} in {big}", "CW": s, "one-sided p": p})
cw = pd.DataFrame(cw)
print(cw.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\nselected Ridge penalties:", {H: (round(MAIN[H]["info"]["Ridge"]["alpha"], 4), round(MAIN[H]["info"]["Ridge + GARCH"]["alpha"], 2)) for H in H_LIST},
      "  (Ridge, Ridge + GARCH)")
seeds61 = pd.DataFrame([seed_stats(H, "GARCH") for H in H_LIST])
print("\nLSTM vs GARCH-LSTM, ten paired seeds (positive diff = GARCH worse):")
print(seeds61.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
val61 = pd.DataFrame([{"h": H, "Ridge val": MAIN[H]["info"]["Ridge"]["val"], "Ridge + GARCH val": MAIN[H]["info"]["Ridge + GARCH"]["val"]} for H in H_LIST])
print("\nvalidation RMSE (Ridge):"); print(val61.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
cw.to_csv(f"{RES_DIR}/stage6_1_clark_west.csv", index=False); seeds61.to_csv(f"{RES_DIR}/stage6_1_lstm_seeds.csv", index=False)
""")
code(r"""
# How does GARCH enter the Ridge forecast at each horizon? (level vs change), and the HAR+G coefficient
coef_rows = []
for H in H_LIST:
    m = MAIN[H]; c = m["info"]["Ridge + GARCH"]["coef"]; L_ = 21
    coef_rows.append({"h": H, "sum VIX lags (Ridge)": m["info"]["Ridge"]["coef"].sum(), "sum VIX lags (R+G)": c[:L_].sum(),
                      "coef on G_t": c[-1], "sum of G lags": c[L_:].sum(),
                      "HAR+G coef on G_t (VIX pts per pt)": m["info"]["HAR + GARCH"]["coef"][-1]})
coef_rows = pd.DataFrame(coef_rows)
print(coef_rows.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
""")
note("h61")

# ---------------------------------------------------------------- 6.2
md(r"""
## 6. Stage 6.2 — Symmetric vs GJR vs EGARCH

Same samples, same models, same seeds; only the GARCH input changes. Two sets of DM tests:
each GARCH model against the **no-GARCH** model, and each asymmetric model against the
**symmetric** GARCH version of the same model (the direct test of whether asymmetry fixes the
Stage 5 failure).
""")
code(r"""
T62 = []
for H in H_LIST:
    m = MAIN[H]; d = m["d"]; y = d.yv["test"]
    for kind in ("HAR", "Ridge", "LSTM"):
        base = S.rmse(m["pred"][kind], y)
        T62.append({"h": H, "Model": kind, "GARCH input": "none", "RMSE": base, "MAE": np.mean(np.abs(m["pred"][kind] - y)),
                    "OOS R2": S.metrics(m["pred"][kind], d)["r2"]})
        for f in S.FAMS:
            nm = f"{kind} + {FAM_LABEL[f]}"; p = m["pred"][nm]; e = p - y
            s0, p0 = S.dm_test(e, m["pred"][kind] - y, h=H)
            s0a, p0a = S.dm_test(e, m["pred"][kind] - y, h=H, power=1)
            rec = {"h": H, "Model": kind, "GARCH input": FAM_LABEL[f], "RMSE": S.rmse(p, y), "MAE": np.mean(np.abs(e)),
                   "OOS R2": S.metrics(p, d)["r2"], "% RMSE vs none": 100 * (S.rmse(p, y) / base - 1),
                   "DM vs none": s0, "p vs none": p0, "p vs none (MAE)": p0a}
            if f != "garch":
                s1, p1 = S.dm_test(e, m["pred"][f"{kind} + GARCH"] - y, h=H)
                rec.update({"DM vs GARCH": s1, "p vs GARCH": p1})
            T62.append(rec)
T62 = pd.DataFrame(T62)
print(T62.to_string(index=False, float_format=lambda v: f"{v:.4f}", na_rep=""))
T62.to_csv(f"{RES_DIR}/stage6_2_asymmetric.csv", index=False)
""")
code(r"""
seeds62 = pd.DataFrame([seed_stats(H, FAM_LABEL[f]) for H in H_LIST for f in S.FAMS])
print("paired seeds, GARCH-family LSTM minus VIX-only LSTM (positive = worse):")
print(seeds62.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))
seeds62.to_csv(f"{RES_DIR}/stage6_2_lstm_seeds.csv", index=False)

valsel = []
for H in H_LIST:
    m = MAIN[H]; d = m["d"]
    r_ = {"h": H, "Ridge (none)": m["info"]["Ridge"]["val"]}
    for f in S.FAMS: r_[f"Ridge + {FAM_LABEL[f]}"] = m["info"][f"Ridge + {FAM_LABEL[f]}"]["val"]
    r_["LSTM (none, seed mean)"] = np.mean([x["val_rmse"] for x in m["runs"]["LSTM"]])
    for f in S.FAMS: r_[f"LSTM + {FAM_LABEL[f]}"] = np.mean([x["val_rmse"] for x in m["runs"][f"LSTM + {FAM_LABEL[f]}"]])
    valsel.append(r_)
valsel = pd.DataFrame(valsel)
print("\nvalidation RMSE (what a validation-based choice would have seen):")
print(valsel.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
valsel.to_csv(f"{RES_DIR}/stage6_2_validation.csv", index=False)
""")
code(r"""
# The April 2025 episode again, h = 1: what each GARCH-LSTM forecast after the 9 April rally
m = MAIN[1]; d = m["d"]
dt = pd.to_datetime(d.target_date[d.sl["test"]])
w = (dt >= "2025-04-03") & (dt <= "2025-04-25")
ep = pd.DataFrame({"target": dt[w].date, "VIX": d.yv["test"][w], "LSTM": m["pred"]["LSTM"][w],
                   **{f"LSTM+{FAM_LABEL[f]}": m["pred"][f"LSTM + {FAM_LABEL[f]}"][w] for f in S.FAMS}})
print(ep.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
y = d.yv["test"]; aprm = (dt >= "2025-04-01") & (dt <= "2025-04-30")
for f in S.FAMS:
    dse = (m["pred"][f"LSTM + {FAM_LABEL[f]}"] - y) ** 2 - (m["pred"]["LSTM"] - y) ** 2
    print(f"LSTM+{FAM_LABEL[f]:6s} minus LSTM, total squared error: {dse.sum():+7.1f}  (April 2025 {dse[aprm].sum():+7.1f}; rest {dse[~aprm].sum():+7.1f})")
""")
note("h62")

# ---------------------------------------------------------------- 6.3
md(r"""
## 7. Stage 6.3 — Normal vs high-volatility periods

**Regime definition (ex ante).** A forecast origin is *high-volatility* if VIX$_t\ge25$ — known at
the time of the forecast, and approximately the 90th percentile of the training block (24.97).
VIX$_t\ge20$ (≈ training 80th percentile) is the sensitivity check.

**Test.** For each GARCH model vs its no-GARCH counterpart, the loss differential
$d_t=e^2_{G,t}-e^2_{0,t}$ is regressed on the two regime dummies with Newey–West ($h-1$) errors.
Each coefficient is the mean loss differential in that regime (negative = GARCH helps there);
the Wald test asks whether the two differ. This is the Giacomini–White conditional test with
the regime as the conditioning variable.

### 7.1 On the test block (all models, including the LSTMs)
""")
code(r"""
REG = []
for thr in (25, 20):
    for H in H_LIST:
        m = MAIN[H]; d = m["d"]; y = d.yv["test"]; high = d.X[d.sl["test"], -1] >= thr
        for kind in ("HAR", "Ridge", "LSTM"):
            e0 = m["pred"][kind] - y
            for f in S.FAMS:
                e = m["pred"][f"{kind} + {FAM_LABEL[f]}"] - y
                REG.append({"threshold": thr, "h": H, "Model": kind, "GARCH input": FAM_LABEL[f], "n high": int(high.sum()),
                            "RMSE normal: none": np.sqrt(np.mean(e0[~high] ** 2)), "RMSE normal: G": np.sqrt(np.mean(e[~high] ** 2)),
                            "RMSE high: none": np.sqrt(np.mean(e0[high] ** 2)), "RMSE high: G": np.sqrt(np.mean(e[high] ** 2)),
                            **S.regime_test(e, e0, high, h=H)})
REG = pd.DataFrame(REG)
cols_show = ["h", "Model", "GARCH input", "n high", "RMSE normal: none", "RMSE normal: G", "RMSE high: none", "RMSE high: G",
             "p_normal", "p_high", "p_equal"]
print("threshold VIX_t >= 25"); print(REG[REG.threshold == 25][cols_show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
REG.to_csv(f"{RES_DIR}/stage6_3_regimes_test.csv", index=False)
""")
code(r"""
sig = REG[(REG.p_high < 0.05) | (REG.p_normal < 0.05)]
print("all regime cells significant at 5% (either regime), both thresholds:")
print(sig[["threshold", "h", "Model", "GARCH input", "d_normal", "p_normal", "d_high", "p_high", "p_equal"]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
""")
note("h63a")
md(r"""
### 7.2 A longer stress sample: recursive evaluation 2017–2026 (linear models)

The test block contains one stress episode (April 2025), so 7.1 rests on very few
high-volatility days. To bring in **February 2018, March 2020 and 2022**, HAR, Ridge and their
GARCH versions are re-estimated once a year and used to forecast every target in that year,
2017 to 2026. Within each year's history the Stage 3 rule applies (last 15% = validation for
$\alpha$, embargo $L-1+H$ before the validation block and before the forecast year). This is a
pseudo-out-of-sample design: every forecast uses only information dated before it, but the
period overlaps the Stage 3 training and validation blocks, so it complements rather than
replaces the test-block results. The LSTMs are not included (30 seeds-by-year retrainings per
model would be needed).
""")
code(r"""
REC = {}
for H in H_LIST:
    REC[H] = S.recursive_linear(df, H, [S.gcol(f, HEAD_SPEC, H) for f in S.FAMS], first_year=2017)
    REC[H].to_csv(f"{RES_DIR}/stage6_3_recursive_h{H}.csv", index=False)
print({H: len(v) for H, v in REC.items()}, "forecasts;", REC[1].target_date.min().date(), "->", REC[1].target_date.max().date())

RR = []
for H in H_LIST:
    rec = REC[H]; y = rec["y"].to_numpy()
    for thr in (25, 20):
        high = rec["VIX_t"].to_numpy() >= thr
        for kind in ("HAR", "Ridge"):
            e0 = rec[kind].to_numpy() - y
            for f in S.FAMS:
                e = rec[f"{'Ridge+G' if kind == 'Ridge' else 'HAR+G'}|{S.gcol(f, HEAD_SPEC, H)}"].to_numpy() - y
                s, p = S.dm_test(e, e0, h=H)
                RR.append({"threshold": thr, "h": H, "Model": kind, "GARCH input": FAM_LABEL[f], "n": len(y), "n high": int(high.sum()),
                           "RMSE all: none": np.sqrt(np.mean(e0 ** 2)), "RMSE all: G": np.sqrt(np.mean(e ** 2)), "DM all": s, "p all": p,
                           "RMSE normal: none": np.sqrt(np.mean(e0[~high] ** 2)), "RMSE normal: G": np.sqrt(np.mean(e[~high] ** 2)),
                           "RMSE high: none": np.sqrt(np.mean(e0[high] ** 2)), "RMSE high: G": np.sqrt(np.mean(e[high] ** 2)),
                           **S.regime_test(e, e0, high, h=H)})
RR = pd.DataFrame(RR)
print(RR[RR.threshold == 25][["h", "Model", "GARCH input", "n high", "RMSE all: none", "RMSE all: G", "p all", "RMSE normal: none", "RMSE normal: G",
                              "RMSE high: none", "RMSE high: G", "p_normal", "p_high", "p_equal"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
RR.to_csv(f"{RES_DIR}/stage6_3_regimes_recursive.csv", index=False)
""")
code(r"""
# Year by year (h = 1 and h = 22): RMSE change from adding each GARCH variable to Ridge
yr = []
for H in (1, 22):
    rec = REC[H]
    for Y, g in rec.groupby("year"):
        y = g["y"].to_numpy(); base = np.sqrt(np.mean((g["Ridge"].to_numpy() - y) ** 2))
        r_ = {"h": H, "year": Y, "n": len(g), "max VIX_t": g["VIX_t"].max(), "Ridge RMSE": base}
        for f in S.FAMS:
            r_[f"{FAM_LABEL[f]} % chg"] = 100 * (np.sqrt(np.mean((g[f"Ridge+G|{S.gcol(f, HEAD_SPEC, H)}"].to_numpy() - y) ** 2)) / base - 1)
        yr.append(r_)
yr = pd.DataFrame(yr)
print(yr.to_string(index=False, float_format=lambda v: f"{v:+.2f}"))
yr.to_csv(f"{RES_DIR}/stage6_3_recursive_by_year.csv", index=False)
""")
note("h63b")

# ---------------------------------------------------------------- 6.4
md(r"""
## 8. Stage 6.4 — Limited robustness

### 8.1 Lookback windows of 5, 10 and 20 days

Ridge vs Ridge + $G$ for every family and horizon, with $L$ VIX lags and $L$ GARCH lags.
($L=21$ is the main specification: VIX$_t$ back to VIX$_{t-20}$.) Splits are rebuilt for each
$L$, so rows are comparable within a lookback, not across. The LSTM pair is repeated for the
symmetric variable at $h=1$ and $h=22$ with five seeds.
""")
code(r"""
LB = []
for L in (5, 10, 20, 21):
    for H in H_LIST:
        d = S.Design(df, L, H)
        lin = S.linear_suite(d, [S.gcol(f, HEAD_SPEC, H) for f in S.FAMS])
        y = d.yv["test"]; base = lin["Ridge"]["pred"]
        r_ = {"L": L, "h": H, "n test": len(y), "Ridge RMSE": S.rmse(base, y)}
        for f in S.FAMS:
            p = lin[f"Ridge+G|{S.gcol(f, HEAD_SPEC, H)}"]["pred"]
            r_[f"{FAM_LABEL[f]} RMSE"] = S.rmse(p, y); r_[f"{FAM_LABEL[f]} p"] = S.dm_test(p - y, base - y, h=H)[1]
        LB.append(r_)
LB = pd.DataFrame(LB)
print(LB.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
LB.to_csv(f"{RES_DIR}/stage6_4_lookback_ridge.csv", index=False)

LBL = []
for L in (5, 10, 20):
    for H in (1, 22):
        d = S.Design(df, L, H); col = S.gcol("garch", HEAD_SPEC, H)
        a, b = get_lstm(d, None, range(5)), get_lstm(d, col, range(5))
        pa, pb = np.mean([r["test"] for r in a], 0), np.mean([r["test"] for r in b], 0); y = d.yv["test"]
        dd = np.array([y_["test_rmse"] - x["test_rmse"] for x, y_ in zip(a, b)])
        LBL.append({"L": L, "h": H, "LSTM RMSE": S.rmse(pa, y), "LSTM + GARCH RMSE": S.rmse(pb, y),
                    "DM p": S.dm_test(pb - y, pa - y, h=H)[1], "seeds GARCH better (of 5)": int((dd < 0).sum()), "mean paired diff": dd.mean()})
LBL = pd.DataFrame(LBL)
print("\nLSTM, five paired seeds:"); print(LBL.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
LBL.to_csv(f"{RES_DIR}/stage6_4_lookback_lstm.csv", index=False)
""")
md(r"""
### 8.2 GARCH specification: rolling vs expanding, Gaussian vs Student-$t$, and which measure

Ridge + $G$ and HAR + $G$ for all 3 families × 4 specifications × 4 horizons (horizon-matched
measure), then, for the headline specification, the one-day, horizon-matched and 22-day
measures side by side.
""")
code(r"""
SP = []
for H in H_LIST:
    d = MAIN[H]["d"]; y = d.yv["test"]
    cols = [S.gcol(f, s, H) for f in S.FAMS for s in S.SPEC_NAMES]
    lin = S.linear_suite(d, cols)
    base, hbase = lin["Ridge"]["pred"], lin["HAR"]["pred"]
    for f in S.FAMS:
        for s in S.SPEC_NAMES:
            c = S.gcol(f, s, H); p = lin[f"Ridge+G|{c}"]["pred"]; hp = lin[f"HAR+G|{c}"]["pred"]
            SP.append({"h": H, "family": FAM_LABEL[f], "spec": s, "Ridge+G val": lin[f"Ridge+G|{c}"]["val"],
                       "Ridge+G RMSE": S.rmse(p, y), "% vs Ridge": 100 * (S.rmse(p, y) / S.rmse(base, y) - 1),
                       "DM p": S.dm_test(p - y, base - y, h=H)[1], "CW p": S.clark_west(y, base, p, h=H)[1],
                       "HAR+G RMSE": S.rmse(hp, y), "% vs HAR": 100 * (S.rmse(hp, y) / S.rmse(hbase, y) - 1),
                       "HAR DM p": S.dm_test(hp - y, hbase - y, h=H)[1]})
SP = pd.DataFrame(SP)
print(SP.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
SP.to_csv(f"{RES_DIR}/stage6_4_specifications.csv", index=False)
print(f"\n{len(SP)} Ridge+G variants: better than Ridge in {(SP['% vs Ridge'] < 0).sum()}, DM p < 0.05 in {(SP['DM p'] < 0.05).sum()}, "
      f"CW p < 0.05 in {(SP['CW p'] < 0.05).sum()};  HAR+G better than HAR in {(SP['% vs HAR'] < 0).sum()}, DM p < 0.05 in {(SP['HAR DM p'] < 0.05).sum()}")
""")
code(r"""
MS = []
for H in H_LIST:
    d = MAIN[H]["d"]; y = d.yv["test"]
    for f in S.FAMS:
        meas = sorted({1, H, 22})
        lin = S.linear_suite(d, [S.gcol(f, HEAD_SPEC, h) for h in meas])
        base = lin["Ridge"]["pred"]
        for h in meas:
            p = lin[f"Ridge+G|{S.gcol(f, HEAD_SPEC, h)}"]["pred"]
            MS.append({"h": H, "family": FAM_LABEL[f], "measure": f"GARCHVOL_{h}", "val RMSE": lin[f"Ridge+G|{S.gcol(f, HEAD_SPEC, h)}"]["val"],
                       "test RMSE": S.rmse(p, y), "Ridge test RMSE": S.rmse(base, y), "DM p": S.dm_test(p - y, base - y, h=H)[1]})
MS = pd.DataFrame(MS)
print(MS.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
MS.to_csv(f"{RES_DIR}/stage6_4_measures.csv", index=False)
""")
note("h64")

# ---------------------------------------------------------------- summary
md(r"""
## 9. Summary table and figures
""")
code(r"""
summ = []
for H in H_LIST:
    m = MAIN[H]; d = m["d"]; y = d.yv["test"]
    for kind in ("HAR", "Ridge", "LSTM"):
        r_ = {"h": H, "Model": kind, "none": S.rmse(m["pred"][kind], y)}
        for f in S.FAMS:
            nm = f"{kind} + {FAM_LABEL[f]}"; p = S.dm_test(m["pred"][nm] - y, m["pred"][kind] - y, h=H)[1]
            r_[FAM_LABEL[f]] = f"{S.rmse(m['pred'][nm], y):.4f}" + ("*" if p < 0.05 else "") + (" (+)" if S.rmse(m['pred'][nm], y) > r_["none"] else " (-)")
        summ.append(r_)
summ = pd.DataFrame(summ)
print("test RMSE; * = DM p < 0.05 against the no-GARCH model; (+) worse / (-) better than none")
print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
summ.to_csv(f"{RES_DIR}/stage6_summary.csv", index=False)
""")
code(r"""
# Figure 1: the three GARCH families against the VIX around April 2025
z0, z1 = pd.Timestamp("2025-03-03"), pd.Timestamp("2025-05-30")
wm = (df.Date >= z0) & (df.Date <= z1)
fig, ax = plt.subplots(2, 1, figsize=(9.5, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1]})
ax[0].plot(df.Date[wm], df.VIX[wm], color=INK, lw=2.0, label="VIX")
for f in S.FAMS:
    ax[0].plot(df.Date[wm], df[S.gcol(f, HEAD_SPEC, 1)][wm], color=PALETTE[f], lw=1.5, label=f"{FAM_LABEL[f]} one-day ($\\sqrt{{252}}\\,\\hat\\sigma_{{t+1|t}}$)")
ax[0].set_ylabel("annualised %"); ax[0].legend(loc="upper right", fontsize=8)
ax[0].set_title("Figure 1  After the 9 April 2025 rally the VIX fell; symmetric GARCH jumped, GJR less, EGARCH least", color=INK)
ax[1].bar(df.Date[wm], ret_t[wm], color=np.where(ret_t[wm] > 0, PALETTE["egarch"], PALETTE["gjr"]), width=0.8)
ax[1].set_ylabel("S&P 500 return %"); ax[1].axhline(0, color=INK_MUTED, lw=0.6)
ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig1_april2025_families.png", bbox_inches="tight", facecolor="white"); plt.show()
""")
code(r"""
# Figure 2: % change in test RMSE from adding each GARCH variable, by horizon
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=False)
xs = np.arange(len(H_LIST)); wdt = 0.26
for ax, kind in zip(axs, ("HAR", "Ridge", "LSTM")):
    for j, f in enumerate(S.FAMS):
        sub = T62[(T62.Model == kind) & (T62["GARCH input"] == FAM_LABEL[f])].set_index("h").loc[list(H_LIST)]
        bars = ax.bar(xs + (j - 1) * wdt, sub["% RMSE vs none"], wdt, color=PALETTE[f], label=FAM_LABEL[f])
        for xi, (v, p) in enumerate(zip(sub["% RMSE vs none"], sub["p vs none"])):
            if p < 0.05: ax.annotate("*", (xi + (j - 1) * wdt, v), ha="center", va="bottom" if v > 0 else "top", fontsize=11)
    ax.axhline(0, color=INK_MUTED, lw=0.8); ax.set_xticks(xs); ax.set_xticklabels([f"h={h}" for h in H_LIST])
    ax.set_title(kind, color=INK)
axs[0].set_ylabel("% change in test RMSE (below 0 = GARCH helps)"); axs[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Figure 2  Effect of adding each GARCH variable on test RMSE (* = DM p < 0.05)", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig2_rmse_change_by_horizon.png", bbox_inches="tight", facecolor="white"); plt.show()
""")
code(r"""
# Figure 3: recursive 2017-2026, cumulative squared-error gain of Ridge + G over Ridge, h = 1 and h = 22
fig, axs = plt.subplots(2, 1, figsize=(9.5, 5.6), sharex=True)
for ax, H in zip(axs, (1, 22)):
    rec = REC[H]; y = rec["y"].to_numpy(); e0 = (rec["Ridge"].to_numpy() - y) ** 2
    ax2 = ax.twinx(); ax2.fill_between(rec.target_date, rec["VIX_t"], color=GRID, alpha=0.7, lw=0); ax2.set_ylabel("VIX$_t$", color=INK_MUTED)
    ax2.grid(False); ax2.set_ylim(0, 160); ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    for f in S.FAMS:
        e = (rec[f"Ridge+G|{S.gcol(f, HEAD_SPEC, H)}"].to_numpy() - y) ** 2
        ax.plot(rec.target_date, np.cumsum(e0 - e), color=PALETTE[f], label=FAM_LABEL[f])
    ax.axhline(0, color=INK_MUTED, lw=0.8, ls="--"); ax.set_ylabel("cumulative SE gain")
    ax.set_title(f"h = {H}", color=INK)
axs[0].legend(loc="lower left", fontsize=8, ncol=3)
fig.suptitle("Figure 3  Recursive 2017-2026: cumulative squared-error gain of Ridge + G over Ridge (above 0 = GARCH helps; grey = VIX)",
             x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig3_recursive_cumulative.png", bbox_inches="tight", facecolor="white"); plt.show()
""")
code(r"""
# Figure 4: paired seeds, LSTM vs each GARCH-LSTM, per horizon
fig, axs = plt.subplots(1, 4, figsize=(11, 3.4))
for ax, H in zip(axs, H_LIST):
    base = np.array([r["test_rmse"] for r in MAIN[H]["runs"]["LSTM"]])
    for j, f in enumerate(S.FAMS):
        g = np.array([r["test_rmse"] for r in MAIN[H]["runs"][f"LSTM + {FAM_LABEL[f]}"]])
        ax.scatter(np.full(10, j) + np.linspace(-0.15, 0.15, 10), g - base, color=PALETTE[f], s=14)
        ax.plot([j - 0.25, j + 0.25], [np.mean(g - base)] * 2, color=INK, lw=2)
    ax.axhline(0, color=INK_MUTED, lw=0.8, ls="--"); ax.set_xticks(range(3)); ax.set_xticklabels([FAM_LABEL[f] for f in S.FAMS])
    ax.set_title(f"h = {H}", color=INK)
axs[0].set_ylabel("test RMSE: GARCH-LSTM minus LSTM\n(same seed; below 0 = GARCH helps)")
fig.suptitle("Figure 4  Ten paired seeds per horizon and GARCH family (bar = mean)", x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{FIG_DIR}/fig4_seed_pairs.png", bbox_inches="tight", facecolor="white"); plt.show()
""")
md("## 10. Conclusion")
note("conclusion")

nb = nbf.v4.new_notebook(); nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "Stage6_Robustness_Extensions.ipynb")
print("cells:", len(cells), "code:", sum(c.cell_type == "code" for c in cells))
