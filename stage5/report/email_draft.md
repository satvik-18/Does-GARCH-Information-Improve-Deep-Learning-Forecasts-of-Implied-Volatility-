Subject: Stage 5 (final): past VIX vs past VIX + GARCH_t

Hi Shobhana,

I have added the parsimonious specification you asked for and finalised Stage 5. The updated report (stage5_report.pdf), notebook and result tables are attached.

**Conclusion: at h = 1, symmetric GARCH(1,1) does not significantly improve forecasts beyond past VIX.**

What was added:

1. **Past VIX + GARCH_t.** Each model now also uses only the current GARCH value G_t, alongside the existing 21-lag version. Everything else is unchanged: same architecture (the two GARCH-LSTMs are the same network), the same train/validation/test periods, tuning procedure, MSE loss and ten random seeds.
2. **LSTM across paired seeds.** The LSTM results are reported as a distribution across the ten paired seeds, and the Diebold–Mariano test is used as the main forecast-accuracy test.

Main table (528 test days, Jul 2024 – Aug 2026; LSTM rows average the ten seeds' forecasts):

| Model | Inputs | RMSE | MAE | OOS R² | DM test (vs same model on past VIX) |
|---|---|---|---|---|---|
| HAR | Past VIX | 2.1374 | 1.2379 | 0.7937 | vs RW: −0.83 (p = 0.405) |
| HAR | Past VIX + G_t | 2.1368 | 1.2372 | 0.7938 | −0.40 (p = 0.690) |
| Ridge | Past VIX | 2.1696 | 1.2671 | 0.7874 | vs RW: −0.13 (p = 0.893) |
| Ridge | Past VIX + G_t | 2.1689 | 1.2667 | 0.7875 | −0.36 (p = 0.716) |
| Ridge | Past VIX + 21 GARCH lags | 2.1522 | 1.2729 | 0.7908 | −0.65 (p = 0.513) |
| LSTM | Past VIX | 2.1844 | 1.2430 | 0.7845 | vs RW: +0.16 (p = 0.874) |
| LSTM | Past VIX + G_t | 2.4640 | 1.3509 | 0.7258 | +2.00 (p = 0.046)* |
| LSTM | Past VIX + 21 GARCH lags | 2.3090 | 1.2997 | 0.7592 | +1.56 (p = 0.118) |

Negative DM favours the row's model; * significant at 5%.

- **G_t vs 21 lags:** with G_t alone, HAR and Ridge change by less than 0.001 RMSE, and the LSTM gets worse. So the result is not driven by the size of the GARCH input set.
- **Across seeds:** adding G_t raises the LSTM's test RMSE in all 10 seeds (4 per-seed DM tests significantly worse, none better). With 21 lags it rises in 8 of 10 seeds (1 significantly worse, none better).
- **April 2025:** on 9 April the S&P rose 9.5% and the VIX fell from 52.3 to 33.6. A symmetric GARCH treats a large rise like a large fall, so G_t jumped to 58.8. For about two weeks the GARCH-LSTMs followed it and over-forecast the VIX. That month accounts for more than the whole of their deficit.

The conclusion is limited to the one-day horizon, the symmetric GARCH(1,1) and this test window.

Regards,
Satvik
