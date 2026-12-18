# Revision 8: log-VIX robustness

## Scope and how to run

Extract this package at the root of the existing forecasting repository. It adds
`stage6/run_log_vix.py` and isolated results; it does not change original
level-VIX files, the Stage 6 model library, or the paper.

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

## Verified linear results (not a finished LSTM experiment)

The two `*_linear` result directories contain the actual runs on the archived
data, with both retransformation methods. Twenty original level-data RMSE
benchmarks were also reproduced within 1e-8 for all four horizons, using the
original Stage 6 linear model library.

Symmetric GARCH alone (12 HAR/Ridge comparisons for each retransformation):
- Exponentiation: largest RMSE reduction 1.143%; range -1.143% to +1.454%.
- Smearing: largest RMSE reduction 1.146%; range -1.146% to +1.602%.
- No squared-loss or absolute-loss DM rejection at 5% in either case.

All three GARCH families (36 HAR/Ridge comparisons for each retransformation):
- No squared-loss DM rejection at 5% for either retransformation.
- No absolute-loss DM rejection at 5% for exponentiation.
- With smearing, Ridge + 21 GJR-GARCH lags at h=1 gives a nominal
  absolute-loss p=0.045604 (MAE change -1.119%; RMSE change -1.198%,
  squared-loss p=0.251215). This isolated gain is not robust across losses
  or retransforms and must not be omitted from any manuscript summary.

The LSTM was NOT run in the preparation environment, which lacks PyTorch.
The script is syntax-checked and its linear path is tested, but the full
neural-network path must be executed in the repository's PyTorch environment.

## Results to return after the full run

Find the full-run output directory printed by the script, under
`stage6/results/log_vix/`. Return:
- `stage6_8_log_vix_comparisons.csv`
- `stage6_8_log_vix_lstm_seeds.csv`
- `stage6_8_log_vix_metadata.json` (status must be "complete")
- optionally `stage6_8_log_vix_forecasts.csv` for audit

Do not claim that the main deep-learning conclusion is unchanged until the
paired-seed LSTM results have been examined. The manuscript appendix table and
revision narrative can then be prepared from actual results.
