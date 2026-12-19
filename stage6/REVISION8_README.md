# Revision 8: log-VIX robustness

## Scope and how to run

The completed full run is committed on the `ijf-revision-text-edits` branch
since `6b0d51d5708d11f5dd921c392932f390ffd6615e`. The original Stage 6
model library, script and level-VIX results are unchanged. The manuscript
uses the archived full-run results; no retraining is needed to rebuild it.

From the repository root in the existing virtual environment:

```powershell
cd stage6
python run_log_vix.py --workers 2
```

This runs the primary symmetric-GARCH robustness at all four horizons with HAR,
Ridge, and the LSTM, including current and 21-lag variants where applicable. It
uses ten paired seeds, so 120 LSTM fits are required (or loaded from its own
log-VIX cache). The linear estimates complete first.

For the broader symmetric and asymmetric GARCH-family robustness, instead use:

```powershell
python run_log_vix.py --workers 2 --families garch gjr egarch
```

This runs 280 LSTM fits. Choose workers according to your machine; `--workers 1`
is serial. Fits are cached separately from the original level-VIX experiments;
rerun the same command after interruption to reuse completed fits. For a shorter
one-day-only full experiment, add `--horizons 1` (30 symmetric-only LSTM fits).
The default is all four horizons; a one-day-only run is not a full
multi-horizon robustness check.

The script requires the previously used Stage 6 dependencies (NumPy, pandas,
scikit-learn, SciPy, and for the full run, PyTorch) and the existing
`stage6/s6lib.py`, Stage 2 VIX data, Stage 4 GARCH features and parameter paths,
and Stage 6 asymmetric fits if requested. GARCH volatility fits are reused, not
re-estimated.

## Experiment and evaluation

- The target and VIX history are natural logarithms of the original levels;
  the GARCH inputs remain annualised volatility in their original units.
- The original Stage 6 chronological 70/15/15, lookback 21 and embargo
  `L-1+h` are unchanged; test sizes are 528/524/518/504 for h=1/5/10/22.
- HAR uses log-VIX current, 5-day and 21-day mean with a current
  horizon-matched GARCH measure in its augmented counterpart.
- Ridge uses the original pooled training scaling and 40-value penalty grid,
  selected on validation RMSE in VIX levels following the existing Stage 3
  log-VIX sensitivity; current-only and 21-value GARCH variants are compared.
- LSTM uses the original trainer, 32 hidden units, Adam, patience, loss on the
  log target, and seeds 0–9; paired inputs are matched. The parsimonious GARCH
  input is repeated across the time steps, like the original Stage 6 design.
- Each model forecast is retransformed by exp and separately by exp times a
  validation-only residual smearing factor. This global factor estimates a
  multiplicative adjustment; it does not guarantee conditional unbiasedness.
  For LSTM, the ten seed forecasts are averaged in VIX levels after
  retransformation, not on the log scale.
- RMSE, MAE and matched DM tests are in VIX levels. Negative percentage
  differences and negative DM statistics favour the augmented model.

## Completed results

The full results, generated in the author's local environment, are saved under
`results/log_vix/h1-5-10-22_garch-gjr-egarch_full/`:

- `stage6_8_log_vix_comparisons.csv`: 120 matched comparisons, 60 per
  retransformation rule (36 HAR/Ridge and 24 LSTM).
- `stage6_8_log_vix_forecasts.csv`: 62,220 date-level paired forecast rows.
- `stage6_8_log_vix_lstm_seeds.csv`: 480 paired-seed comparisons.
- `stage6_8_log_vix_metadata.json`: completed status, 280 LSTM jobs, experimental
  design and exact software versions.

The 280 per-network `.npz` forecast caches are in `results/log_vix/cache/` and
the original linear-only runs remain in their respective directories. The
metadata records Python 3.12.1, NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1,
scikit-learn 1.9.1 and CPU PyTorch 2.14.0; reproducing under different versions
may change numerical results.

### Main findings

- For HAR/Ridge, the largest RMSE reductions are 1.19% (direct exponentiation)
  and 1.20% (smearing). No squared-loss gain is significant at 5%. One-day
  Ridge with 21 GJR-GARCH lags has a nominal smearing-adjusted MAE gain of
  1.12% (p = 0.046); squared-loss p = 0.251.
- At h = 22, LSTM with 21 symmetric GARCH lags and LSTM with current GJR-GARCH
  reduce RMSE by 4.50% and 4.87% (squared-loss p = 0.042 and 0.049) under
  direct exponentiation. These improve on their paired benchmarks in eight
  and nine of ten seeds, respectively. With smearing, their RMSE gains remain
  but the p-values are 0.062 and 0.085; neither is significant at 5%, and
  both augmented networks remain less accurate than the log-HAR baseline
  under either retransformation. At h = 5 the current symmetric GARCH input
  raises LSTM RMSE by 19.63% (direct exponentiation) and 20.11% (smearing).
- Only eight of 24 LSTM comparisons improve RMSE under each retransformation.
  No LSTM comparison is significant at 5% under smearing for either loss.
  The nominal 22-day gains are therefore reported with appropriate caution,
  rather than interpreted as a robust incremental forecasting improvement.

All 120 comparisons were verified against the saved forecasts, and dates,
forecast horizons and actual VIX values were checked against the original
SOP-Econ data. All 480 seed comparisons and the 48 ensemble LSTM comparisons
were additionally checked against the 280 archived network caches. The level-VIX
and no-embargo results are unaffected.

## Rebuild the manuscript without retraining

From the repository root:

```powershell
cd paper
python tables.py
python build.py
```

Table A5 now includes all three forecasting models in both panels. Read the
updated Section 5.2.5 for discussion; Table A6 remains the linear-only
no-embargo sensitivity. The original model scripts and all committed results
are unmodified.
