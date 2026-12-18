"""Writes the LaTeX table bodies used by stage6_report.tex, straight from ../results/*.csv."""
import os
import pandas as pd

R = "../results"
os.makedirs("tables", exist_ok=True)
FAMS = ["GARCH", "GJR", "EGARCH"]


def f4(v): return f"{v:.4f}"
def f3(v): return f"{v:.3f}"
def sgn(v, d=2): return f"${v:+.{d}f}$"
def pfmt(p): return f"{p:.3f}" if p >= 0.001 else "$<$0.001"
def star(p): return "$^{*}$" if p < 0.05 else ("$^{\\dagger}$" if p < 0.10 else "")


# Table 1: 6.1 horizons, symmetric GARCH
t = pd.read_csv(f"{R}/stage6_1_horizons.csv")
lines = []
for i, h in enumerate([1, 5, 10, 22]):
    if i: lines.append("\\midrule")
    for _, r in t[t.h == h].iterrows():
        if r.Model == "Random walk":
            dm = "---"
        else:
            ref = {"Random walk": "RW"}.get(r["DM vs"], r["DM vs"])
            dm = f"vs {ref}: {sgn(r['DM (MSE)'])} ({pfmt(r['p (MSE)'])}){star(r['p (MSE)'])}"
        lines.append(f"{h if r.Model == 'Random walk' else ''} & {r.Model} & {f4(r.RMSE)} & {f4(r.MAE)} & "
                     f"{sgn(r['OOS R2'], 3)} & {sgn(r['OOS R2 vs RW'], 3)} & {dm} \\\\")
open("tables/tab_h61.tex", "w").write("\n".join(lines) + "\n")

# Table 2: 6.2 every family, % change in RMSE vs no GARCH (DM p)
t = pd.read_csv(f"{R}/stage6_2_asymmetric.csv")
lines = []
for i, h in enumerate([1, 5, 10, 22]):
    if i: lines.append("\\midrule")
    for j, m in enumerate(["HAR", "Ridge", "LSTM"]):
        s = t[(t.h == h) & (t.Model == m)].set_index("GARCH input")
        cells = [f"{sgn(s.loc[f, '% RMSE vs none'])}\\% ({pfmt(s.loc[f, 'p vs none'])}){star(s.loc[f, 'p vs none'])}" for f in FAMS]
        asym = " / ".join(f"{pfmt(s.loc[f, 'p vs GARCH'])}{star(s.loc[f, 'p vs GARCH'])}" for f in ["GJR", "EGARCH"])
        lines.append(f"{h if j == 0 else ''} & {m} & {f4(s.loc['none', 'RMSE'])} & " + " & ".join(cells) + f" & {asym} \\\\")
open("tables/tab_h62.tex", "w").write("\n".join(lines) + "\n")

# Table 3: paired seeds
t = pd.read_csv(f"{R}/stage6_2_lstm_seeds.csv")
lines = []
for i, h in enumerate([1, 5, 10, 22]):
    if i: lines.append("\\midrule")
    for j, f in enumerate(FAMS):
        r = t[(t.h == h) & (t["GARCH input"] == f)].iloc[0]
        lines.append(f"{h if j == 0 else ''} & {f} & {sgn(r['mean paired test diff'], 3)} & {int(r['seeds better (test)'])}/10 & "
                     f"{pfmt(r['paired t p'])}{star(r['paired t p'])} & {int(r['seeds better (val)'])}/10 \\\\")
open("tables/tab_seeds.tex", "w").write("\n".join(lines) + "\n")

# Table 4: asymmetry evidence
ll = pd.read_csv(f"{R}/stage6_family_likelihood.csv").set_index("model")
de = pd.read_csv(f"{R}/stage6_feature_descriptives.csv").set_index("feature")
up = [c for c in de if c.startswith("mean dG on r>+2%")][0]
dn = [c for c in de if c.startswith("mean dG on r<-2%")][0]
lines = []
for f in FAMS:
    r, d = ll.loc[f], de.loc[f"{f} 1-day"]
    g = r["gamma (t-stat)"] if isinstance(r["gamma (t-stat)"], str) and "nan" not in r["gamma (t-stat)"] else "---"
    if g != "---":
        gv, gt = g.split(" (")
        g = f"${float(gv):+.3f}$ (${float(gt.rstrip(')')):+.1f}$)"
    lines.append(f"{f} & $-${-r['log-lik']:,.1f} & {r['BIC']:,.1f} & {g} & {d['corr levels']:.3f} & {d['corr daily changes']:.3f} & "
                 f"{sgn(d[up])} & {sgn(d[dn])} \\\\")
v = de.loc["VIX"]
lines.append("\\midrule")
lines.append(f"VIX (for reference) & & & & 1 & 1 & {sgn(v[up])} & {sgn(v[dn])} \\\\")
open("tables/tab_asym.tex", "w").write("\n".join(lines) + "\n")

# Table 5: recursive regimes (threshold 25)
t = pd.read_csv(f"{R}/stage6_3_regimes_recursive.csv"); t = t[t.threshold == 25]
def pct(a, b): return 100 * (b / a - 1)
lines = []
for i, h in enumerate([1, 5, 10, 22]):
    if i: lines.append("\\midrule")
    for j, f in enumerate(FAMS):
        cells = []
        for m in ["HAR", "Ridge"]:
            r = t[(t.h == h) & (t.Model == m) & (t["GARCH input"] == f)].iloc[0]
            cells += [f"{sgn(pct(r['RMSE all: none'], r['RMSE all: G']), 1)} ({pfmt(r['p all'])}){star(r['p all'])}",
                      f"{sgn(pct(r['RMSE normal: none'], r['RMSE normal: G']), 1)} ({pfmt(r['p_normal'])}){star(r['p_normal'])}",
                      f"{sgn(pct(r['RMSE high: none'], r['RMSE high: G']), 1)} ({pfmt(r['p_high'])}){star(r['p_high'])}"]
        lines.append(f"{h if j == 0 else ''} & {f} & " + " & ".join(cells) + " \\\\")
open("tables/tab_regime_rec.tex", "w").write("\n".join(lines) + "\n")

# Table 6: test-block regimes (threshold 25): % change normal / high with p
t = pd.read_csv(f"{R}/stage6_3_regimes_test.csv"); t = t[t.threshold == 25]
lines = []
for i, h in enumerate([1, 5, 10, 22]):
    if i: lines.append("\\midrule")
    for j, f in enumerate(FAMS):
        cells = []
        for m in ["HAR", "Ridge", "LSTM"]:
            r = t[(t.h == h) & (t.Model == m) & (t["GARCH input"] == f)].iloc[0]
            cells += [f"{sgn(pct(r['RMSE normal: none'], r['RMSE normal: G']), 1)}{star(r['p_normal'])}",
                      f"{sgn(pct(r['RMSE high: none'], r['RMSE high: G']), 1)}{star(r['p_high'])}"]
        lines.append(f"{h if j == 0 else ''} & {f} & " + " & ".join(cells) + " \\\\")
open("tables/tab_regime_test.tex", "w").write("\n".join(lines) + "\n")
print("tables written:", sorted(os.listdir("tables")))
