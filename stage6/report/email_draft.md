Subject: Stage 6 — robustness and extensions (horizons, GJR/EGARCH, regimes)

Hi Shobhana,

Stage 6 is complete; the notebook, result tables and a 5-page report (stage6_report.pdf) are in the `stage6/` folder.

**Short answer: GARCH does not become useful at longer horizons, with an asymmetric specification, or in stress periods. But the asymmetric models do explain the Stage 5 failure: it was caused by the symmetry of GARCH(1,1).**

What was done, following your brief:

- **6.1 Horizons.** h = 5, 10 and 22 (with h = 1 as the Stage 5 anchor), same VIX-only vs VIX + GARCH pairs for HAR, Ridge and the LSTM, same splits, tuning and ten paired seeds. The GARCH variable is the horizon-matched expected volatility; at h = 22 that is exactly the Stage 4 22-day measure.
- **6.2 Asymmetric GARCH.** GJR-GARCH and EGARCH re-estimated every day on returns up to t, exactly as in Stage 4 (29,440 new fits, all converged, leakage test passed). Compared with symmetric GARCH on identical samples at every horizon.
- **6.3 Regimes.** Normal vs high-volatility days (VIX_t ≥ 25 at the forecast origin; 20 as a check), with a conditional (Giacomini–White) test. Because the test block has only 38 such days, mostly April 2025, the linear models were also evaluated recursively over 2017–2026 (365 high-volatility days, including COVID and 2022).
- **6.4 Robustness.** Lookbacks of 5, 10 and 20 days; rolling vs expanding and Gaussian vs Student-t for all three GARCH families.

Test RMSE, and % change from adding each GARCH variable (DM p vs the no-GARCH model):

| h | Model | no GARCH | + GARCH | + GJR | + EGARCH |
|---|---|---|---|---|---|
| 1 | Ridge | 2.1696 | −0.8% (0.51) | −1.2% (0.26) | −0.9% (0.49) |
| 1 | LSTM | 2.1844 | +5.7% (0.12) | −1.7% (0.17) | −2.1% (0.085) |
| 5 | Ridge | 3.9491 | +0.1% (0.93) | −0.8% (0.36) | −0.5% (0.62) |
| 5 | LSTM | 4.1059 | +7.0% (0.20) | +1.5% (0.22) | +0.4% (0.77) |
| 10 | Ridge | 4.6236 | −0.0% (0.98) | −0.3% (0.64) | +0.3% (0.69) |
| 10 | LSTM | 4.7403 | +0.4% (0.78) | −0.7% (0.73) | +2.8% (0.19) |
| 22 | Ridge | 4.6685 | +1.6% (0.37) | +2.4% (0.19) | +3.4% (0.15) |
| 22 | LSTM | 4.8147 | −2.1% (0.31) | +0.5% (0.77) | +0.7% (0.72) |

Main points:

1. **Horizons:** no GARCH model is significantly better than its no-GARCH counterpart at any horizon. The only positive sign is the LSTM at h = 22 (better in 9 of 10 paired seeds), but its DM test is not significant, Ridge moves the other way, and it still trails HAR. Longer horizons do give large gains over the random walk, but these come from the VIX's own mean reversion.
2. **Asymmetry:** GJR and EGARCH fit much better (BIC lower by 208 and 244) and track daily VIX changes far more closely (correlation 0.78–0.81 vs 0.49). They remove the Stage 5 LSTM failure: at h = 1 the GARCH-LSTM goes from 5.7% worse to about 2% better, significantly better than the symmetric version (p ≈ 0.045). But the gain over the VIX-only LSTM is not significant, and on validation every GARCH-LSTM is worse than its VIX-only partner. So asymmetry removes the harm but does not add information.
3. **Regimes:** on the test block GARCH helps on high-volatility days and hurts on normal days. Over 2017–2026 the stress-day gain does not replicate (no significant gain on 365 stress days), while the cost on normal days does.
4. **Overall:** of 36 GARCH vs no-GARCH comparisons, none is significant at 5% under squared loss, and the three significant under absolute loss all favour the model without GARCH. No lookback or GARCH specification changes this.

Taken together with Stage 5, the answer to the project question for this sample is negative: past VIX already contains what GARCH knows, and HAR on past VIX alone remains as good as any model with GARCH. I'd be glad to discuss how you would like the final write-up framed.

Regards,
Satvik
