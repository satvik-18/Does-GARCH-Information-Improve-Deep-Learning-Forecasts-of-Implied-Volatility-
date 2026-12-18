# Revision 9 — No-embargo robustness

The main embargo-based design and all previously generated results are retained.
The supplementary sensitivity covers the existing linear models (HAR and Ridge),
not LSTM, at horizons 1, 5, 10 and 22 for expanding-window Student-t GARCH,
GJR-GARCH and EGARCH. No new model or GARCH estimation is required.

## Reproduction

From the repository root, with the Stage 6 data and dependencies installed and
the Revision 8 log-VIX script already present:

```powershell
python stage6/run_no_embargo.py
```

This uses the original saved Stage 6 inputs via run_log_vix.py and s6lib.py.
The chronological 70/15/15 boundaries, training sample, training-only scaling,
21-observation lookback and Ridge penalty grid remain unchanged. Retaining the
first 20+h observations of each validation and test block is the sensitivity
change; Ridge penalties are reselected. The original embargo estimates are
reconstructed for comparison, and the no-embargo estimates are also evaluated
on the original test dates without refitting.

At horizons exceeding one day, removing the embargo permits some earlier-block
target dates to occur after the first origins in the subsequent block. This is
intentional for the sensitivity check and is not presented as the main
leakage-free design.

## Saved outputs

All are supplied under results/no_embargo/:
- stage6_9_no_embargo_comparisons.csv: 36 model-family-horizon comparisons for
  each of three evaluations (108 rows). Negative RMSE changes favor the
  augmented model. Ridge same-alpha controls use the augmented penalty with
  VIX-only inputs.
- stage6_9_no_embargo_forecasts.csv: corresponding date-level forecasts and
  actual VIX values.
- stage6_9_no_embargo_splits.csv: sample sizes and boundary diagnostics.
- stage6_9_no_embargo_metadata.json: design details and package versions.

The results are already generated. To assemble the paper, merge the three
updated sources in paper/ without deleting any other files. From paper/,
run python tables.py and python build.py with the existing figure and reference
files. Table A6 is generated directly from the supplied comparisons CSV.
