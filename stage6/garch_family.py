"""Real-time (leakage-free) GARCH-family volatility features for Stage 6.

Same procedure as Stage 4, extended from symmetric GARCH(1,1) to GJR-GARCH(1,1,1) and
EGARCH(1,1,1):

* every model is re-estimated EVERY trading day, cold start, on S&P 500 returns up to and
  including day t only (rolling 2,500 days, or expanding from 1990);
* if a cold-start fit fails to converge, it is retried once from the previous day's estimate
  (information dated t-1 or earlier), exactly as in Stage 4;
* the features at row t are horizon-matched expected volatilities
      GARCHVOL_{t,h} = sqrt[(252/h) * sum_{k=1..h} E_t sigma^2_{t+k}],   h = 1, 5, 10, 22,
  so GARCHVOL_{t,1} = sqrt(252) * sigma_{t+1|t} and GARCHVOL_{t,22} is Stage 4's 22-day measure.

Multi-step expected variances
-----------------------------
GARCH / GJR : E_t s2_{t+k} = omega + phi * E_t s2_{t+k-1},  phi = alpha + kappa*gamma + beta,
              kappa = E[z^2 1(z<0)] = 1/2 for a symmetric innovation distribution (as in arch).
EGARCH      : ln s2_{t+k} = omega + beta ln s2_{t+k-1} + g(z_{t+k-1}),
              g(z) = alpha (|z| - sqrt(2/pi)) + gamma z          (arch's parameterisation)
              => E_t s2_{t+k} = exp(omega * sum_{i<k-1} beta^i) * (s2_{t+1})^(beta^(k-1))
                                * prod_{j=0}^{k-2} M(beta^j),     M(s) = E[exp(s g(z))].
              Under Student-t innovations M(s) is INFINITE (the t distribution has no moment
              generating function), so E_t s2_{t+k} does not exist for k >= 2. M is therefore
              evaluated under the empirical distribution of the fit's own standardised residuals
              (all dated <= t): an exact, simulation-free version of filtered historical
              simulation. This is applied to every EGARCH spec, Gaussian included, so the four
              EGARCH specs are treated identically.
"""
import numpy as np
import pandas as pd
from arch import arch_model

ANN = 252
HORIZONS = (1, 5, 10, 22)
H_MAX = max(HORIZONS)
W_ROLL = 2500
EG_C = np.sqrt(2 / np.pi)

FAMILIES = {"garch": ("GARCH", 0), "gjr": ("GARCH", 1), "egarch": ("EGARCH", 1)}
SPECS = {"roll_t": ("rolling", "t"), "roll_n": ("rolling", "normal"),
         "exp_t": ("expanding", "t"), "exp_n": ("expanding", "normal")}


def load_returns(path):
    """100 x log-difference of the S&P 500 close, full 1990- history (identical to Stage 4)."""
    sp = pd.read_csv(path, skiprows=[1, 2]).rename(columns={"Price": "Date"})
    sp["Date"] = pd.to_datetime(sp["Date"])
    close = sp.set_index("Date")["Close"].astype(float)
    r = 100 * np.log(close).diff().dropna()
    r.name = "ret"
    return r


def estimation_window(r, i, scheme):
    """r_s for s <= t only, t = r.index[i]. The ONLY place data is sliced."""
    win = r.iloc[i - W_ROLL + 1: i + 1] if scheme == "rolling" else r.iloc[: i + 1]
    assert win.index[-1] == r.index[i]
    return win


def variance_path(family, p, s2_next, std_resid=None, h_max=H_MAX):
    """E_t sigma^2_{t+k}, k = 1..h_max, given the parameters and sigma^2_{t+1|t}."""
    out = np.empty(h_max)
    out[0] = s2_next
    if family in ("garch", "gjr"):
        phi = p["alpha[1]"] + p["beta[1]"] + (0.5 * p["gamma[1]"] if family == "gjr" else 0.0)
        for k in range(1, h_max):
            out[k] = p["omega"] + phi * out[k - 1]
        return out
    # EGARCH
    om, al, ga, be = p["omega"], p["alpha[1]"], p["gamma[1]"], p["beta[1]"]
    z = np.asarray(std_resid)
    gz = al * (np.abs(z) - EG_C) + ga * z
    logM = np.array([np.log(np.mean(np.exp(be ** j * gz))) for j in range(h_max - 1)])
    ln_s2 = np.log(s2_next)
    for k in range(2, h_max + 1):
        i = np.arange(k - 1)
        out[k - 1] = np.exp(om * np.sum(be ** i) + be ** (k - 1) * ln_s2 + np.sum(logM[: k - 1]))
    return out


def fit_forecast(win, family, dist, start=None):
    vol, o = FAMILIES[family]
    am = arch_model(win, mean="Constant", vol=vol, p=1, o=o, q=1, dist=dist)
    res = am.fit(disp="off", starting_values=start, options={"maxiter": 1000})
    p = res.params
    s2_next = float(res.forecast(horizon=1, reindex=False).variance.iloc[0, 0])
    std_resid = (res.resid / res.conditional_volatility).to_numpy() if family == "egarch" else None
    path = variance_path(family, p, s2_next, std_resid)
    gam = p.get("gamma[1]", 0.0)
    if family == "garch":
        pers = p["alpha[1]"] + p["beta[1]"]
    elif family == "gjr":
        pers = p["alpha[1]"] + 0.5 * gam + p["beta[1]"]
    else:
        pers = p["beta[1]"]
    out = {"sig1d": np.sqrt(s2_next),
           **{f"gv{h}": np.sqrt(ANN / h * path[:h].sum()) for h in HORIZONS},
           "mu": p["mu"], "omega": p["omega"], "alpha": p["alpha[1]"], "gamma": gam,
           "beta": p["beta[1]"], "nu": p.get("nu", np.nan), "persistence": pers,
           "converged": int(res.convergence_flag == 0),
           "win_start": win.index[0], "win_end": win.index[-1], "n_obs": len(win)}
    return res, path, out


def build(r, positions, family, spec, log=None):
    scheme, dist = SPECS[spec]
    rows, prev = [], None
    for k, i in enumerate(positions):
        win = estimation_window(r, i, scheme)
        res, _, out = fit_forecast(win, family, dist)                  # cold start: f(r_{<=t})
        out["retried"] = 0
        if not out["converged"] and prev is not None:                 # retry from t-1 estimate
            res, _, out = fit_forecast(win, family, dist, start=prev)
            out["retried"] = 1
        prev = res.params.to_numpy()
        rows.append({"Date": r.index[i], **out})
        if log and (k + 1) % 500 == 0:
            log(f"{family}_{spec} {k + 1}/{len(positions)}")
    return pd.DataFrame(rows).set_index("Date")


def symmetric_from_stage4(pp):
    """Horizon-matched measures for symmetric GARCH from Stage 4's stored parameter paths.
    Uses E_t s2_{t+k} = omega + (alpha+beta) E_t s2_{t+k-1}, starting from sigma^2_{t+1|t}."""
    s2 = pp["sig_1d"].to_numpy() ** 2
    om, phi = pp["omega"].to_numpy(), pp["persistence"].to_numpy()
    path = np.empty((len(pp), H_MAX)); path[:, 0] = s2
    for k in range(1, H_MAX):
        path[:, k] = om + phi * path[:, k - 1]
    return {h: np.sqrt(ANN / h * path[:, :h].sum(axis=1)) for h in HORIZONS}
