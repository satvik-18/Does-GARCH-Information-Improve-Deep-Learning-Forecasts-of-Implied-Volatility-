# Stage 6 — Robustness and Extensions

Does GARCH become useful under other horizons or better volatility specifications?
Short answer: no. Asymmetric GARCH (GJR, EGARCH) explains and removes the Stage 5 LSTM
failure, but no GARCH variable significantly improves on past VIX at h = 1, 5, 10 or 22, and
the stress-period gains seen on the test block do not replicate over 2017–2026.

## Files

| Path | What it is |
|---|---|
| `Stage6_Robustness_Extensions.ipynb` | The executed notebook: checks, 6.1–6.4, tables, figures, conclusion |
| `report/stage6_report.pdf` (`.tex`) | 5-page write-up plus figures appendix |
| `report/email_draft.md` | Cover email for Shobhana |
| `garch_family.py` | Real-time GARCH / GJR / EGARCH estimation and multi-step variance forecasts |
| `fit_asymmetric.py` | Runs the 29,440 daily GJR/EGARCH fits -> `data/stage6_asym_fits/` (~25 min on 2 cores) |
| `s6lib.py` | The Stage 5 forecasting procedure with horizon, lookback and GARCH column as arguments; regime and recursive evaluation |
| `run_lstms.py` | Trains all 220 networks and caches forecasts in `results/lstm_cache/` (~35 min on 2 cores) |
| `build_nb.py`, `notes.json` | Regenerate the notebook (code + prose) |
| `report/make_tables.py` | Writes `report/tables/*.tex` from `results/*.csv` |
| `data/stage6_asym_fits/` | 8 feature files (GJR/EGARCH × rolling/expanding × t/normal), one row per trading day |
| `results/` | All result tables (CSV) and the recursive 2017–2026 forecasts |
| `figures/` | fig1–fig4 |

## Reproducing

From `stage6/`: `python fit_asymmetric.py` (skipped if the CSVs exist), `python run_lstms.py main lookback`
(skipped per network if cached), then run the notebook. Inputs are read from
`../stage2/data/raw/` and `../stage4/data/`. Environment used: Python 3.13, arch 8.0.0,
torch 2.15 (CPU), scikit-learn 1.9, statsmodels 0.15. At h = 1 the notebook reproduces every
Stage 5 number (it asserts this).
