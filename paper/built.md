---
title: "Does GARCH-Based Volatility Improve Forecasts of the VIX Beyond Its Own Past?"
author: "Satvik Sharma"
---

::: {custom-style="Affiliation"}
Department of Economics and Finance, Birla Institute of Technology and Science, Pilani, Hyderabad Campus, India
:::

::: {custom-style="Abstract Title"}
Abstract
:::

::: {custom-style="Abstract"}
This paper tests whether conditional volatility estimated from S&P 500 returns contains predictive information for the VIX beyond the information in the VIX's own history. Using daily data from 2012 to 2026, we add real-time GARCH(1,1), GJR-GARCH and EGARCH volatility measures, re-estimated every day on past returns only, to HAR, Ridge and LSTM models, and evaluate forecasts 1, 5, 10 and 22 days ahead strictly out of sample. GARCH-based volatility provides little robust incremental forecasting information across horizons; nominal 22-day LSTM gains in the log-VIX sensitivity are not robust to retransformation. Symmetric GARCH makes LSTM forecasts worse after large positive returns, because it reads a rally as an increase in risk. GJR-GARCH and EGARCH remove this error but do not produce robust gains over models that use past VIX alone. Apparent gains in high-volatility periods do not survive a recursive evaluation over 2017–2026.
:::

::: {custom-style="Keywords"}
**Keywords:** VIX; implied volatility; GARCH; asymmetric volatility; volatility forecasting; HAR; LSTM; out-of-sample evaluation

**JEL classification:** C22; C53; C58; G13; G17
:::

# 1. Introduction

The CBOE Volatility Index (VIX) measures the volatility of the S&P 500 index that the market expects over the next 30 calendar days. It is computed from the prices of a wide strip of S&P 500 index options, so it is a market price of expected volatility and not a statistical estimate (Whaley, 2009). Because it rises sharply when equity prices fall, it is widely described as the market's fear gauge (Whaley, 2000). Forecasts of the VIX are useful for several reasons. Futures and options written on the index are traded directly. Forecasts of future VIX levels are relevant for pricing, hedging and risk management of VIX-linked derivatives. Implied volatility is also an input to option valuation, margin setting, value-at-risk calculations and volatility-targeting strategies. Finally, the gap between implied and expected realised variance, the variance risk premium (Carr & Wu, 2009), has been shown to predict equity returns (Bollerslev et al., 2009), which links VIX forecasts to portfolio decisions. Derivatives traders, risk managers and asset allocators therefore all have an interest in knowing how the index is likely to move.

A good deal is already known about how the VIX behaves. The index is highly persistent: in our sample its first-order autocorrelation is 0.96, and the correlation with its own value 22 trading days earlier is still 0.56. Fernandes et al. (2014) show that a heterogeneous autoregressive (HAR) model, which summarises this long-range dependence with a small number of lagged averages, is very difficult to beat at short horizons, and that macro-finance variables and nonlinear specifications add value mainly as the horizon lengthens. Wen et al. (2024) reach a similar conclusion for implied volatilities of individual options. They find that implied volatility is "(almost) past-dependent": lagged implied volatility carries most of the predictive content, and a linear Ridge regression performs as well as or better than nonlinear machine-learning models. Konstantinidi et al. (2008) also report that predictable patterns in implied volatility indices are statistically detectable but too small to be exploited economically. The common message is that the past of implied volatility is a strong forecasting benchmark and that simple models built on it are hard to improve.

A natural candidate for additional information is the volatility of the underlying market. GARCH models (Engle, 1982; Bollerslev, 1986) extract a conditional volatility from the history of S&P 500 returns. This measure is backward-looking and return-based, whereas the VIX is forward-looking and option-based, so the two are different readings of the same latent quantity. Earlier work has connected them in several ways. Liu et al. (2015) and Hao and Zhang (2013) derive the VIX implied by GARCH models and compare it with the market index. A large literature asks whether implied volatility subsumes GARCH forecasts when the target is future realised volatility (Christensen & Prabhala, 1998; Blair et al., 2001). Hybrid models feed GARCH outputs into neural networks to forecast realised volatility (Kim & Won, 2018). Existing studies establish the strong predictive content of past VIX and past implied volatility. Existing work provides limited evidence on whether real-time GARCH-based conditional volatility contains incremental predictive information for the VIX once its own history is already included.

This paper addresses that gap. The research question is: does GARCH-derived volatility improve forecasts of the VIX beyond the information contained in past VIX? To answer it we estimate three forecasting models, a HAR model, a Ridge regression and a long short-term memory (LSTM) network, first on past VIX alone and then on past VIX together with a GARCH-based volatility measure, holding everything else fixed. The GARCH measures come from a symmetric GARCH(1,1) and from two asymmetric specifications, GJR-GARCH and EGARCH. All are re-estimated every trading day using only returns available on that day, so that no forecast uses information from the future. We consider horizons of 1, 5, 10 and 22 trading days and evaluate all models on a held-out test period with Diebold–Mariano and Clark–West tests.

We find little evidence that GARCH-based volatility significantly improves VIX forecasts beyond past VIX. One day ahead, adding the current GARCH reading changes the root mean squared error (RMSE) of the HAR and Ridge models by less than 0.001 VIX points, and at none of the four horizons does a GARCH-augmented model show a gain that is both statistically significant and robust. For the LSTM, symmetric GARCH makes forecasts significantly worse, and the loss comes from a single episode: after the rally of 9 April 2025, symmetric GARCH volatility rose sharply while the VIX fell. Accounting for asymmetry eliminates this deterioration, and the LSTM with GJR-GARCH or EGARCH inputs is significantly more accurate than the LSTM with symmetric GARCH. In the main level specification, it is not, however, significantly more accurate than the LSTM that uses past VIX alone. The log-VIX sensitivity yields nominal 22-day LSTM gains that are not significant under validation-residual smearing. GARCH inputs appear to help on high-volatility days in the test period, but this pattern does not survive a recursive evaluation over 2017–2026 that includes the 2018, 2020 and 2022 episodes. The result is therefore a negative one for incremental information, and we report it as such.

The paper makes three contributions. First, it tests the incremental predictive content of return-based GARCH volatility for the VIX directly, by comparing each model with and without the GARCH measure, instead of comparing GARCH-type and implied-volatility forecasts of a third variable. Second, it compares conventional and deep-learning forecasting models under a strict leakage-free design, a concern that Arratia et al. (2026) raise for implied-volatility forecasting. The GARCH inputs are generated in real time from more than 44,000 daily re-estimations, the sample is split chronologically with an embargo between blocks, and every LSTM comparison is made across ten paired random seeds. Third, it shows how the choice between symmetric and asymmetric GARCH specifications affects the usefulness of return-based volatility information: a symmetric model can actively mislead a flexible forecasting model after large positive returns, and an asymmetric model corrects this without adding robust forecasting gains.

The rest of the paper is organised as follows. Section 2 reviews the related literature. Section 3 describes the data and preliminary evidence. Section 4 sets out the forecasting methodology. Section 5 presents the results, robustness checks and discussion, and Section 6 concludes.

# 2. Related Literature

## 2.1 VIX and implied-volatility forecasting

Early work on the index established its basic time-series properties. Fleming et al. (1995) document that the CBOE index is strongly persistent and moves inversely and asymmetrically with stock returns. Jiang and Tian (2005) show that model-free implied volatility, the concept on which the current VIX methodology is based, subsumes the information in Black–Scholes implied volatility and in past realised volatility, and Bekaert and Hoerova (2014) decompose the squared VIX into the conditional variance of returns and a variance premium. These studies clarify what a VIX forecast is a forecast of: expected volatility under the physical measure plus compensation for variance risk.

A second group of studies forecasts the index directly. Konstantinidi et al. (2008) compare time-series and economic-variable models for several European and US implied volatility indices and find statistically significant but economically small predictability. Fernandes et al. (2014) model the logarithm of the VIX with HAR specifications augmented by macro-finance variables and a neural-network extension, and find that the pure HAR model is hard to beat up to ten days ahead. Psaradellis and Sermpinis (2016) combine HAR models with heuristic machine-learning methods for the VIX, VXN and VXD indices, and Degiannakis et al. (2018) evaluate parametric and non-parametric forecasts for a set of international implied volatility indices. Degiannakis and Kafousaki (2025) show that decomposing the VIX into intrinsic modes before forecasting it, with models that include HAR and LSTM, can produce forecast gains that translate into higher profits from VIX-futures strategies at horizons of 1 to 22 days. Wen et al. (2024) extend the question to the implied volatility surface of S&P 500 and SSE 50 ETF options and compare linear and nonlinear machine-learning models. Together these papers show that forecasting gains over simple benchmarks exist but are modest, and that they are sensitive to horizon and evaluation design.

## 2.2 Persistence and own-history predictability

The strongest regularity in this literature is that implied volatility is predictable mainly from its own past. Fernandes et al. (2014) attribute this to long-range dependence in the VIX and capture it with the HAR structure of Corsi (2009), in which daily, weekly and monthly averages approximate long memory with a few parameters. Wen et al. (2024) find that forecast accuracy improves as more lags of implied volatility are included and that, once these lags are present, nonlinear learners do not improve on Ridge regression. Evidence from the wider machine-learning literature is consistent with this. Gu et al. (2020) show that the gains from machine learning in asset pricing come from handling many predictors and their interactions. For realised volatility, Bucci (2020) and Christensen et al. (2023) report that neural networks and other learners improve on HAR models, particularly when additional predictors are available and at longer horizons. When the information set is a single, highly persistent series, there is less for a flexible model to exploit. Any new predictor of the VIX therefore has to be judged against an own-history benchmark that is already close to the best that available models achieve.

## 2.3 GARCH and volatility forecasting

The ARCH model of Engle (1982) and its generalisation by Bollerslev (1986) describe volatility clustering in returns and remain the standard tools for estimating conditional volatility. Stock-market volatility also responds asymmetrically to returns. Christie (1982) relates this to financial leverage and Bekaert and Wu (2000) to volatility feedback. The GJR-GARCH model of Glosten et al. (1993) and the EGARCH model of Nelson (1991) allow negative shocks to raise volatility by more than positive shocks of the same size, and Engle and Ng (1993) show through news impact curves that this asymmetry is an important feature of equity returns. The same asymmetry is visible in implied volatility: the VIX rises more after market declines than it falls after gains of the same size (Whaley, 2000; Giot, 2005).

Whether GARCH models forecast well depends on the benchmark. Andersen and Bollerslev (1998) show that GARCH forecasts are accurate when judged against realised volatility, and Hansen and Lunde (2005) find that GARCH(1,1) is difficult to beat for exchange rates but is dominated by asymmetric models for equity returns. The review by Poon and Granger (2003) concludes that option-implied volatility generally forecasts future volatility better than time-series models. Canina and Figlewski (1993) is an early exception, but Christensen and Prabhala (1998) and Blair et al. (2001) find that implied volatility subsumes most of the information in historical and ARCH-type forecasts. Kambouroudis and McMillan (2016) study the opposite direction from ours and ask whether adding the VIX improves GARCH forecasts of return volatility. A further strand links the two measures through option pricing: Hao and Zhang (2013) and Liu et al. (2015) show that the VIX implied by GARCH models estimated on returns lies systematically below the market VIX, and interpret the difference as a variance risk premium. Finally, hybrid approaches use GARCH outputs as inputs to neural networks. Kristjanpoller et al. (2014) and Kim and Won (2018) report that such hybrids improve forecasts of realised volatility. 

## 2.4 Position of this paper

This paper differs from the existing literature in three respects. The forecasting target is the VIX itself, not realised volatility, so the question is whether return-based information predicts the option market's own measure. The test is incremental: each model is estimated with and without the GARCH measure under an identical design, so that a difference in accuracy can be attributed to the GARCH information and not to a change of model. And the GARCH inputs are constructed in real time. Hybrid studies do not always make clear whether their GARCH features were generated without data from the forecast period, and leakage is a documented problem in this literature: Arratia et al. (2026) show that a seemingly powerful neural-network model of implied volatility owed its performance to randomised splits of time-series data, and that common performance measures can mislead depending on the nature of the target and feature variables. We re-estimate the models every day on past data only, and we compare symmetric and asymmetric specifications under the same procedure.

# 3. Data and Preliminary Evidence

## 3.1 Data sources and sample

We use daily closing values of the VIX from the historical data file published by Cboe Global Markets, and daily closing levels of the S&P 500 index from Yahoo Finance. The sample runs from 3 January 2012 to 21 August 2026. The two series are matched on trading dates with an inner join, which gives 3,680 common trading days. Thirty-two dates on which a VIX value is reported but the cash equity market was closed are dropped, because no matching return exists. Daily returns are continuously compounded and expressed in percent, $r_t = 100\,\ln(P_t/P_{t-1})$, where $P_t$ is the closing index level. The forecasting sample starts in 2012 for two reasons. It lies entirely after the 2003 change in the VIX methodology, so a single definition of the index applies throughout, and it starts in the same year as the S&P 500 sample of Wen et al. (2024), the closest study of implied-volatility forecasting with linear and deep-learning models, which keeps the two designs comparable. The sample does not include the 2008–2009 financial crisis, but it does include the stress episodes of 2018, 2020, 2022 and April 2025. As a check on data quality we compared the Cboe series with the VIX series distributed by Yahoo Finance; the two agree to two decimal places on 99.76% of common dates. For the estimation of GARCH models we use the S&P 500 return history from January 1990 onwards, so that the estimate for the first day of the forecasting sample already rests on 22 years of returns.

## 3.2 Descriptive statistics

Panel A of Table 1 reports descriptive statistics. The VIX has a mean of 17.75 and a median of 16.18, and is strongly right-skewed (skewness 2.86): it lies between 12 and 20 on about two-thirds of days and occasionally jumps to much higher levels. Its sample maximum of 82.69 was reached on 16 March 2020, and its minimum is 9.14. Daily S&P 500 returns have a mean of 0.049% and a standard deviation of 1.05%. They are negatively skewed (−0.64) and heavy-tailed (kurtosis 19.3). The largest daily loss, −12.77%, occurred on 16 March 2020 and the largest gain, +9.09%, on 9 April 2025. Both dates play a role in the results below.

::: {custom-style="Table Caption"}
**Table 1.** Descriptive statistics and preliminary evidence
:::

::: {custom-style="Panel"}
*Panel A. Descriptive statistics*
:::

| Series | Mean | Median | Std. dev. | Min. | Max. | Skewness | Kurtosis |
|:---|---:|---:|---:|---:|---:|---:|---:|
| VIX (index points) | 17.75 | 16.18 | 6.47 | 9.14 | 82.69 | 2.86 | 18.9 |
| S&P 500 log return (% per day) | 0.049 | 0.068 | 1.05 | −12.77 | 9.09 | −0.64 | 19.3 |

::: {custom-style="Panel"}
*Panel B. Persistence and volatility clustering*
:::

| Statistic | VIX | Returns | Squared returns |
|:---|---:|---:|---:|
| Autocorrelation, lag 1 | 0.961 | −0.116 | 0.449 |
| Autocorrelation, lag 5 | 0.854 | 0.034 | 0.290 |
| Autocorrelation, lag 22 | 0.563 | −0.078 | 0.065 |
| ADF statistic | −5.56* | −13.42* | — |
| Ljung–Box Q(10) | — | 236.3* | 3,955.3* |
| ARCH-LM(5) | — | 1,108.7* | — |

::: {custom-style="Panel"}
*Panel C. GARCH-based volatility measures and the VIX, training period*
:::

| Measure | Mean | Mean VIX − measure | Corr. with VIX, levels | Corr. with VIX, daily changes | Mean daily change, r > +2% | Mean daily change, r < −2% |
|:---|---:|---:|---:|---:|---:|---:|
| GARCH(1,1) | 14.43 | 2.83 | 0.876 | 0.490 | +1.86 | +3.83 |
| GJR-GARCH | 14.48 | 2.78 | 0.890 | 0.776 | −1.73 | +6.77 |
| EGARCH | 14.01 | 3.25 | 0.902 | 0.813 | −2.12 | +6.01 |
| VIX | 17.26 | — | 1 | 1 | −3.89 | +5.22 |

::: {custom-style="Table Note"}
*Notes:* Panels A and B use the full sample, 3 January 2012 to 21 August 2026 (3,680 trading days). Kurtosis is not in excess form (normal distribution = 3). ADF is the augmented Dickey–Fuller statistic. \* denotes rejection of the null hypothesis at the 1% level. Panel C uses the training period, to 5 April 2022. The measures are annualised one-day-ahead conditional volatilities from models re-estimated daily on an expanding window with Student-*t* innovations; *r* is the daily S&P 500 log return, and the last two columns average over the 47 days with *r* > +2% and the 74 days with *r* < −2%.
:::


## 3.3 Persistence of the VIX

Panel B of Table 1 shows that the VIX is highly persistent. Its autocorrelation is 0.961 at one day, 0.854 at five days and 0.563 at 22 days. The augmented Dickey–Fuller test (Dickey & Fuller, 1979) nevertheless rejects a unit root (statistic −5.56), so the index is stationary and mean-reverting, but it reverts slowly. Two implications follow for forecasting. At a horizon of one day the pull towards the long-run mean is small relative to the daily innovation, so the current value of the index is a strong predictor and a random walk is a demanding benchmark. As the horizon lengthens, mean reversion becomes more important, and models that estimate it should gain on the random walk. This is the motivation for including an autoregression and a HAR model among the baselines, and for examining horizons up to 22 days.

## 3.4 Volatility clustering in S&P 500 returns

Returns themselves are only weakly autocorrelated, but squared returns are strongly so: the first-order autocorrelation of squared returns is 0.449, the Ljung–Box statistic (Ljung & Box, 1978) at ten lags is 3,955, and the ARCH-LM test of Engle (1982) with five lags gives a statistic of 1,109. All three reject the absence of conditional heteroskedasticity at any conventional level. This is the volatility clustering that GARCH models are designed to capture, and it justifies using a GARCH filter to summarise the information in returns. A GARCH(1,1) model with Student-*t* innovations fits the returns better than its Gaussian counterpart (the Bayesian information criterion falls from 9,247 to 9,019 in a full-sample fit used only for this description), which is consistent with the heavy tails in Panel A. We therefore use Student-*t* innovations in the main specification.

## 3.5 GARCH-based volatility and the VIX

Figure 1 plots the VIX against the real-time GARCH-based volatility measures constructed in Section 4, and Panel C of Table 1 summarises their relationship over the training period. Three features are relevant. First, the measures track the level of the VIX closely: the correlations are between 0.88 and 0.90. Second, the VIX lies about three points above each measure on average. We call this difference the VIX–GARCH volatility gap. The variance risk premium is one possible contributor to it (Carr & Wu, 2009; Liu et al., 2015), but the gap also reflects the fact that the VIX is a forward-looking, option-based quantity whereas the GARCH measures are backward-looking and return-based, so we do not read it as an estimate of the premium. Third, the measures differ sharply in how they move from day to day. The correlation between daily changes in the VIX and daily changes in symmetric GARCH volatility is only 0.49, whereas for GJR-GARCH and EGARCH it is 0.78 and 0.81. The reason is visible in the last two columns. On the 47 training days on which the S&P 500 rose by more than 2%, the VIX fell by 3.9 points on average. Symmetric GARCH volatility rose by 1.9 points on those days, while GJR-GARCH and EGARCH volatility fell by 1.7 and 2.1 points.

![Figure 1. The VIX and leakage-free GARCH-based volatility measures, January 2012 to August 2026. Each measure is the annualised one-day-ahead conditional volatility of S&P 500 returns, re-estimated every trading day on an expanding window of past returns with Student-*t* innovations. Shaded areas mark the validation and test periods.](figures/fig1_vix_garch.png){width=6.3in}

These features motivate the design that follows. The high correlation in levels suggests that much of what a GARCH measure knows may already be in the VIX, so the relevant question is whether anything incremental remains. The difference in day-to-day behaviour suggests that the answer may depend on whether the GARCH model allows for asymmetry.

# 4. Forecasting Methodology

## 4.1 Baseline models

The target is the level of the VIX $h$ trading days ahead, $\mathrm{VIX}_{t+h}$, and all forecasts are direct: a separate model is estimated for each horizon. The baseline information set is the most recent 21 daily values, $\mathrm{VIX}_t, \mathrm{VIX}_{t-1}, \dots, \mathrm{VIX}_{t-20}$, roughly one trading month. We consider five baseline models.

The *random walk* sets $\widehat{\mathrm{VIX}}_{t+h|t} = \mathrm{VIX}_t$ and has no estimated parameters. The *autoregression*, used at the one-day horizon, is $\mathrm{VIX}_{t+1} = c + \sum_{j=0}^{p-1}\phi_j \mathrm{VIX}_{t-j} + u_{t+1}$, with the order $p$ chosen on the validation sample, which selects $p = 1$. The *HAR model* follows Corsi (2009) and Fernandes et al. (2014):

$$\mathrm{VIX}_{t+h} = \beta_0 + \beta_d\,\mathrm{VIX}_t + \beta_w\,\overline{\mathrm{VIX}}^{(5)}_t + \beta_m\,\overline{\mathrm{VIX}}^{(21)}_t + u_{t+h},$$

where $\overline{\mathrm{VIX}}^{(k)}_t$ is the average of the last $k$ daily values. It is estimated by ordinary least squares. The *Ridge regression* (Hoerl & Kennard, 1970) uses all 21 lags as separate regressors and shrinks their coefficients towards zero, following Wen et al. (2024):

$$\hat{\beta} = \arg\min_{\beta}\ \sum_t \big(\mathrm{VIX}_{t+h} - x_t'\beta\big)^2 + \alpha \lVert \beta \rVert_2^2 .$$

The penalty $\alpha$ is chosen on the validation sample from a logarithmic grid between $10^{-4}$ and $10^{4}$.

The *LSTM* (Hochreiter & Schmidhuber, 1997) reads the same 21 values as a sequence. We use a single LSTM layer with 32 hidden units followed by a linear output layer (4,513 parameters). It is trained to minimise mean squared error with the Adam optimiser (Kingma & Ba, 2015) at a learning rate of $10^{-3}$, mini-batches of 64 and gradient-norm clipping at 1, for at most 300 epochs. Training stops early when the validation loss has not improved for 25 epochs, and the weights from the best epoch are kept. We deliberately keep the architecture small and fixed. The aim is not to find the best possible network but to hold the model constant while the information set changes.

## 4.2 GARCH-based volatility information

Let $r_t = \mu + \varepsilon_t$ with $\varepsilon_t = \sigma_t z_t$, where $z_t$ follows a standardised Student-*t* distribution. The three variance models are

$$\text{GARCH(1,1):}\quad \sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2,$$

$$\text{GJR-GARCH:}\quad \sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \gamma\,\varepsilon_{t-1}^2\,\mathbb{1}(\varepsilon_{t-1}<0) + \beta\,\sigma_{t-1}^2,$$

$$\text{EGARCH:}\quad \ln\sigma_t^2 = \omega + \alpha\big(|z_{t-1}| - \mathrm{E}|z_{t-1}|\big) + \gamma\,z_{t-1} + \beta\,\ln\sigma_{t-1}^2 .$$

In the symmetric model a shock affects next-day variance only through its square, so a gain of 5% and a loss of 5% have the same effect. In the GJR-GARCH model (Glosten et al., 1993) a positive $\gamma$ makes negative shocks raise variance by more. In the EGARCH model (Nelson, 1991) a negative $\gamma$ has the same effect and, because the model is written in logarithms, a large positive return can lower volatility.

From each model we construct horizon-matched measures, annualised and therefore in the same units as the VIX. The one-day measure is the forecast of next-day volatility made at the close of day $t$,

$$\mathrm{GARCHVOL}_{t,1} = \sqrt{252}\;\hat\sigma_{t+1|t}.$$

The horizon-matched measure averages the expected variance over the next $h$ days,

$$\mathrm{GARCHVOL}_{t,h} = \sqrt{\frac{252}{h}\sum_{k=1}^{h}\mathrm{E}_t\big[\sigma_{t+k}^2\big]},$$

with $h = 22$ corresponding most closely to the 30 calendar days spanned by the VIX. For GARCH(1,1) and GJR-GARCH the multi-step expectations follow from the standard variance recursions. For EGARCH with Student-*t* innovations they have no closed form, and we compute them by averaging over the standardised residuals of the same fit. The input is matched to the forecast horizon in every case; at $h = 1$ the general expression reduces to $\mathrm{GARCHVOL}_{t,1}$, the one-day-ahead measure.

## 4.3 Real-time construction and avoidance of look-ahead bias

A GARCH series estimated once on the full sample cannot be used as a forecasting input, because its value on any date depends on parameters fitted to later data. We avoid this by re-estimating every model on every trading day. At the close of day $t$ the S&P 500 return $r_t$ is known. Each model is estimated by maximum likelihood on returns up to and including day $t$, from a cold start, and the horizon-matched measures $\mathrm{GARCHVOL}_{t,h}$ are computed from that fit. Both the parameters and the filtered variance therefore use only information available at $t$. The main specification uses an expanding window that starts in January 1990. A rolling window of 2,500 days and Gaussian innovations are used as alternatives. Across three model families, four specifications and 3,680 days this amounts to 44,160 separate estimations, all of which converged. The re-estimated parameters vary considerably over the sample. In the rolling Student-*t* GARCH(1,1) specification, for example, $\alpha$ ranges from 0.08 to 0.22 and $\beta$ from 0.76 to 0.92. A single full-sample estimate averages over conditions that a forecaster had not yet observed, which is the sensitivity to the sample period described by Lamoureux and Lastrapes (1990).

Three further rules keep the forecasting exercise free of look-ahead bias. Lagged GARCH inputs are formed by shifting the stored series, so each lag keeps the value computed on its own date and is never recomputed with later parameters. Scaling constants are estimated on the training sample only. Every choice among specifications is made on the validation sample, never on the test sample.

We verified the construction directly. If a value dated $t$ uses no later information, replacing all returns after $t$ must leave it unchanged. We replaced the subsequent returns with artificial data, including a 20% crash on day $t+1$, and recomputed the measures; none changed beyond numerical precision. Applied to a GARCH(1,1) model estimated once on the full sample, the same test moves the value at $t$ by 1.3 VIX points on average and by up to 4.3 points. The real-time and full-sample series are highly correlated but differ by up to 7.8 points on individual crisis days, which is large relative to the forecast errors studied below.

## 4.4 Forecasting design

*Sample split.* Each observation pairs a 21-day input window with a target $h$ days ahead. Observations are ordered by date and divided 70/15/15 into training, validation and test samples. Because consecutive windows overlap, the first $20 + h$ observations of the validation and test samples are discarded, so that no input window or target in one sample overlaps the preceding sample. At $h = 1$ this leaves 2,561 training observations (targets from 2 February 2012 to 5 April 2022), 528 validation observations (6 May 2022 to 12 June 2024) and 528 test observations (16 July 2024 to 21 August 2026). The test samples for $h = 5$, 10 and 22 contain 524, 518 and 504 observations and end on the same date. The test period includes the volatility spike of August 2024 and the sell-off and recovery of April 2025, when the VIX closed at 52.33. The training period includes March 2020, so no model is asked to extrapolate beyond the range it was estimated on.

*Models with GARCH information.* For each baseline we estimate a counterpart that also receives a GARCH measure. At each forecast horizon $h$, the HAR model is augmented with the current value $\mathrm{GARCHVOL}_{t,h}$. For Ridge and the LSTM we consider two input sets: a parsimonious one that adds only $\mathrm{GARCHVOL}_{t,h}$, and a larger one that adds the 21 most recent values, $\mathrm{GARCHVOL}_{t,h}, \dots, \mathrm{GARCHVOL}_{t-20,h}$, matching the VIX window. In the LSTM the GARCH series enters as a second input channel, so the network has the same architecture with one or two inputs per time step. VIX inputs are standardised with the mean and standard deviation of the training sample, pooled over all lags so that the shape of each input window is preserved, and GARCH inputs are standardised separately in the same way. Everything else is identical within each pair: the sample split, the scaling, the Ridge grid and selection rule, the network architecture, the training rule and the loss function. The GARCH specification used in the main results (expanding window, Student-*t* innovations) was selected on the validation sample with the Ridge model before any network was trained.

*Estimation.* All models are estimated once on the training sample. The validation sample is used only for tuning and early stopping, and the test sample only for evaluation. Because a single test period may not be representative, the linear models are also evaluated recursively: they are re-estimated each January from 2017 to 2026 on all earlier data and used to forecast every day of the following year, which gives 2,422 forecasts per horizon. The LSTM is not included in the recursive exercise because of its computational cost and its sensitivity to initialisation.

## 4.5 Forecast evaluation

Forecasts are evaluated by RMSE and mean absolute error (MAE), both in VIX points, and by the out-of-sample $R^2$ of Campbell and Thompson (2008),

$$R^2_{OS} = 1 - \frac{\sum_t (\mathrm{VIX}_{t+h} - \widehat{\mathrm{VIX}}_{t+h|t})^2}{\sum_t (\mathrm{VIX}_{t+h} - \overline{\mathrm{VIX}}_{\text{train}})^2}.$$

The training-sample mean is a weak benchmark for a persistent series, so we also report $R^2_{OS,RW}$, in which the benchmark forecast is the random walk.

Equal predictive accuracy is tested with the Diebold–Mariano (DM) test (Diebold & Mariano, 1995) with the small-sample correction of Harvey et al. (1997). Squared-error loss is the main criterion and absolute-error loss is reported as a check. The long-run variance is estimated with the Newey–West estimator (Newey & West, 1987), using $h-1$ lags when forecast errors overlap. Since all parameters are estimated once and then held fixed, the DM test compares forecasting methods in the sense of Giacomini and White (2006). For the linear models the VIX-only specification is nested in the GARCH-augmented one, and we additionally report the one-sided Clark–West (CW) test (Clark & West, 2007), which adjusts for the estimation noise of the larger model. To study market conditions, we classify a forecast origin as high-volatility when $\mathrm{VIX}_t \ge 25$, a condition known when the forecast is made, and test the mean loss differential within each regime.

Neural-network results depend on the random initialisation of weights and the order of mini-batches. Every LSTM is therefore trained with ten random seeds, and the VIX-only and GARCH-augmented networks use the same ten seeds, so that each pair differs only in its inputs. We report the accuracy of the forecast averaged over the ten seeds, the distribution of results across seeds, and DM tests seed by seed.

# 5. Results and Discussion

## 5.1 Main results

*Baseline forecasts.* Table 2 reports the accuracy of the models that use past VIX only. At the one-day horizon the five models are almost indistinguishable. Test RMSEs range from 2.137 for HAR to 2.184 for the LSTM, a spread of 2.2%, and no model is significantly different from the random walk under squared-error loss. The out-of-sample $R^2$ of about 0.79 against the training mean reflects persistence and not forecasting skill: measured against the random walk it is at most 0.036. The LSTM does not outperform the linear models. Across its ten seeds the test RMSE ranges from 2.117 to 2.328, which is wider than the whole range of the linear models, so a single run could have ranked it either first or last. Forecast errors are also concentrated in a small number of days. For HAR the RMSE is 1.72 over the 490 forecast origins at which the VIX is below 25 and 5.04 over the 38 origins at which it is 25 or higher, and the other models show the same pattern. Squared-error comparisons are therefore dominated by a few volatile episodes, which is one reason for reporting absolute-error loss alongside them. Under absolute-error loss the AR(1) model does outperform the random walk ($p < 0.001$): mean reversion gives a small but consistent advantage on ordinary days, while no model improves on the random walk where the large errors occur. The lower part of the table shows the effect of mean reversion at longer horizons. HAR and Ridge significantly outperform the random walk at five and ten days, and $R^2_{OS,RW}$ for HAR rises to 0.32 at 22 days. HAR is the most accurate baseline at every horizon. This is the benchmark that GARCH information has to improve on.

::: {custom-style="Table Caption"}
**Table 2.** Baseline forecasting results: models using past VIX only
:::

| h | Model | RMSE | MAE | R²~OS~ | R²~OS,RW~ | DM vs. random walk (p) |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | Random walk | 2.1765 | 1.2579 | 0.786 | 0.000 | — |
|  | AR(1) | 2.1441 | 1.2324 | 0.792 | 0.030 | −1.35 (0.178) |
|  | HAR | 2.1374 | 1.2379 | 0.794 | 0.036 | −0.83 (0.405) |
|  | Ridge | 2.1696 | 1.2671 | 0.787 | 0.006 | −0.13 (0.893) |
|  | LSTM | 2.1844 | 1.2430 | 0.784 | −0.007 | 0.16 (0.874) |
| 5 | Random walk | 4.1920 | 2.5897 | 0.210 | 0.000 | — |
|  | HAR | 3.9264 | 2.3879 | 0.307 | 0.123 | −2.33 (0.020)* |
|  | Ridge | 3.9491 | 2.4051 | 0.299 | 0.113 | −2.06 (0.040)* |
|  | LSTM | 4.1059 | 2.5044 | 0.243 | 0.041 | −0.74 (0.458) |
| 10 | Random walk | 5.1333 | 3.2381 | −0.172 | 0.000 | — |
|  | HAR | 4.5890 | 2.8609 | 0.063 | 0.201 | −2.63 (0.009)* |
|  | Ridge | 4.6236 | 2.8814 | 0.049 | 0.189 | −2.53 (0.012)* |
|  | LSTM | 4.7403 | 2.9994 | 0.001 | 0.147 | −2.91 (0.004)* |
| 22 | Random walk | 5.5832 | 3.8052 | −0.448 | 0.000 | — |
|  | HAR | 4.6037 | 3.1260 | 0.016 | 0.320 | −1.49 (0.138) |
|  | Ridge | 4.6685 | 3.1694 | −0.012 | 0.301 | −1.42 (0.155) |
|  | LSTM | 4.8147 | 3.2922 | −0.077 | 0.256 | −1.32 (0.188) |

::: {custom-style="Table Note"}
*Notes:* Test sample ending 21 August 2026 (528, 524, 518 and 504 observations for *h* = 1, 5, 10 and 22). RMSE and MAE are in VIX points. R²~OS~ is measured against the training-sample mean and R²~OS,RW~ against the random walk. DM is the Diebold–Mariano statistic under squared-error loss with the Harvey–Leybourne–Newbold correction; negative values favour the model over the random walk. LSTM rows use the average of the forecasts from ten random seeds. The AR(1) model is estimated at the one-day horizon only. \* *p* < 0.05.
:::


*Incremental information in GARCH volatility.* Table 3 compares each model with and without symmetric GARCH volatility at the one-day horizon. For the linear models the current GARCH reading adds essentially nothing. The RMSE of HAR moves from 2.1374 to 2.1368 and that of Ridge from 2.1696 to 2.1689. Neither change is significant under the DM test ($p = 0.69$ and $p = 0.72$) or the CW test ($p = 0.32$ for both). Ridge selects the same penalty with and without $\mathrm{GARCHVOL}_{t,1}$, and the estimated coefficient implies that a ten-point increase in GARCH volatility raises the VIX forecast by only 0.07 points.

::: {custom-style="Table Caption"}
**Table 3.** Incremental information in GARCH volatility at the one-day horizon: past VIX versus past VIX plus GARCH
:::

| Model | Inputs | RMSE | MAE | R²~OS~ | ΔRMSE (%) | DM, squared loss (p) | DM p, absolute loss | CW p |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|
| HAR | Past VIX | 2.1374 | 1.2379 | 0.794 | — | — | — | — |
|  | Past VIX + GARCHVOL~t,1~ | 2.1368 | 1.2372 | 0.794 | −0.03 | −0.40 (0.690) | 0.439 | 0.316 |
| Ridge | Past VIX | 2.1696 | 1.2671 | 0.787 | — | — | — | — |
|  | Past VIX + GARCHVOL~t,1~ | 2.1689 | 1.2667 | 0.787 | −0.03 | −0.36 (0.716) | 0.712 | 0.321 |
|  | Past VIX + 21 GARCH lags | 2.1522 | 1.2729 | 0.791 | −0.80 | −0.65 (0.513) | 0.668 | 0.071† |
| LSTM | Past VIX | 2.1844 | 1.2430 | 0.784 | — | — | — | — |
|  | Past VIX + GARCHVOL~t,1~ | 2.4640 | 1.3509 | 0.726 | +12.80 | +2.00 (0.046)* | 0.005* | — |
|  | Past VIX + 21 GARCH lags | 2.3090 | 1.2997 | 0.759 | +5.70 | +1.56 (0.118) | 0.011* | — |

::: {custom-style="Table Note"}
*Notes:* 528 test observations, 16 July 2024 to 21 August 2026. GARCHVOL~t,1~ is the one-day-ahead GARCH(1,1) volatility measure (expanding window, Student-*t* innovations) known at the close of day *t*. ΔRMSE is the percentage change relative to the same model with past VIX only. DM statistics compare each GARCH-augmented model with its VIX-only counterpart; positive values mean that the GARCH-augmented model is less accurate. CW is the one-sided Clark–West *p*-value for the nested linear models (alternative: the GARCH-augmented model is more accurate). LSTM rows use the average of the forecasts from ten paired seeds. \* *p* < 0.05, † *p* < 0.10.
:::


Adding 21 lags of GARCH volatility to Ridge lowers the RMSE to 2.1522, a reduction of 0.8%. This is the largest gain in the table, and it should be read carefully. It is not statistically significant under the DM test ($p = 0.51$), and the CW test, which is more favourable to the larger model, gives $p = 0.071$. About one third of the reduction is reproduced by the VIX-only Ridge when it is re-estimated with the penalty selected by the larger model, so part of the gain reflects stronger shrinkage and not GARCH information. On the validation sample the 21-lag model is less accurate than the VIX-only Ridge (RMSE 1.136 against 1.121). The 21 GARCH coefficients sum to almost exactly zero, so the model responds to recent changes in GARCH volatility and not to its level. A move from 2.17 to 2.15 is therefore a numerical improvement, but it is not a statistically significant one and does not indicate better forecasting ability. It is also small in economic terms: the difference of 0.017 VIX points compares with a standard deviation of daily VIX changes of about 1.8 points.

These results do not depend on the particular GARCH(1,1) measure. We repeated the Ridge comparison with all eight symmetric candidates (one-day or 22-day measure, rolling or expanding window, Gaussian or Student-*t* innovations). With the current value only, the test RMSE lies between 2.165 and 2.169 in every case, against 2.170 for the VIX-only Ridge. With 21 lags the reduction is between 0.011 and 0.022 points, and none of the eight is significant under the DM test ($p \ge 0.45$). On the validation sample all eight 21-lag variants are less accurate than the VIX-only Ridge.

For the LSTM the result is different in sign. Adding $\mathrm{GARCHVOL}_{t,1}$ raises the RMSE from 2.184 to 2.464, an increase of 12.8%, and the DM test rejects equal accuracy in favour of the VIX-only network ($p = 0.046$). With 21 GARCH lags the RMSE is 2.309, 5.7% above the VIX-only network; this difference is not significant under squared-error loss ($p = 0.118$) but is under absolute-error loss ($p = 0.011$). The comparison across paired seeds supports the same reading. The network with $\mathrm{GARCHVOL}_{t,1}$ has a higher test RMSE than its VIX-only partner in all ten seeds, and four of the ten seed-level DM tests are significant against the GARCH input. The 21-lag network is worse in eight seeds, with one significant test. No seed-level test favours a GARCH-augmented network. The size of the effect is large relative to the variation across seeds. The mean test RMSE across seeds is 2.203 for the VIX-only network, 2.500 with $\mathrm{GARCHVOL}_{t,1}$ and 2.326 with 21 GARCH lags, and the median paired differences are +0.285 and +0.116. The validation sample points the same way: the network with $\mathrm{GARCHVOL}_{t,1}$ has a higher validation RMSE in nine seeds and the 21-lag network in all ten. The way the GARCH input is presented to the network matters for the size of the loss but not for its sign. When $\mathrm{GARCHVOL}_{t,1}$ is supplied only at the last step of the input sequence, instead of being repeated at every step, the seed-averaged RMSE is 2.214, still above the VIX-only network, and the difference is no longer significant ($p = 0.30$). In no configuration does the symmetric GARCH input improve the LSTM.

*The source of the LSTM loss.* Panel (a) of Figure 2 plots the cumulative difference in squared errors between each VIX-only model and its GARCH-augmented counterpart. For HAR and Ridge the lines stay close to zero. For the LSTM they are flat until April 2025 and then drop sharply. On 9 April 2025 the S&P 500 rose by 9.5% and the VIX fell from 52.33 to 33.62. Symmetric GARCH volatility moved the other way, from 39.1 to 58.8, because the model treats a large gain exactly like a large loss. Between 10 and 22 April the forecasts of the LSTM with $\mathrm{GARCHVOL}_{t,1}$ were 4 to 10 points above those of the VIX-only LSTM. For 14 April, for example, the VIX closed at 30.89; the VIX-only network had forecast 40.62 and the network with $\mathrm{GARCHVOL}_{t,1}$ 48.42, with the GARCH reading still at 56.0. April 2025 alone contributes 723 squared points to the deficit of the LSTM with $\mathrm{GARCHVOL}_{t,1}$, more than its total of 686 over the whole test sample; for the 21-lag network the figures are 310 and 296. If April 2025 is excluded, the network with $\mathrm{GARCHVOL}_{t,1}$ is slightly more accurate than the VIX-only network (RMSE 1.737 against 1.757). That exclusion is made after seeing the results and is not evidence in favour of GARCH. It shows that the loss comes from the symmetric response of the GARCH model to a large positive return and not from a general deterioration. The linear models are barely affected because they place very little weight on the GARCH input.

![Figure 2. Forecast-error gain or loss from adding GARCH information. Panel (a): cumulative squared-error difference between the VIX-only model and the same model with symmetric GARCH volatility, one-day horizon, test sample; values above zero mean that GARCH information helps. Panel (b): percentage change in test RMSE from adding each GARCH measure at each horizon; for HAR the measure enters as its current value, for Ridge and the LSTM as 21 lags. No bar in panel (b) is significantly different from zero at the 5% level.](figures/fig2_gain_loss.png){width=6.3in}

At the one-day horizon, then, symmetric GARCH volatility does not provide statistically significant incremental information beyond past VIX in any of the three models, with either input set. The evidence can be summarised by the criteria used in the rest of the paper. In magnitude, the changes for the linear models lie between −0.8% and zero. In statistical significance, no reduction passes the DM test, and the only CW *p*-value below 0.10 belongs to a specification whose gain is partly a shrinkage effect and which is less accurate on the validation sample. Across models, the linear specifications show negligible gains and the LSTM shows losses. Across input sets, the parsimonious and the 21-lag specifications lead to the same conclusion. HAR on past VIX alone remains the most accurate model in Table 3.

## 5.2 Robustness and extensions

### 5.2.1 Longer forecast horizons

Table 4 repeats the comparison for horizons of 5, 10 and 22 days, using the GARCH measure $\mathrm{GARCHVOL}_{t,h}$ matched to each forecast horizon; the one-day case, $\mathrm{GARCHVOL}_{t,1}$, is shown for reference. The usefulness of GARCH does not increase systematically with the horizon. In terms of magnitude, the changes for the linear models remain small: HAR moves by at most 0.33% and Ridge by between −1.1% and +1.6%. In terms of significance, none of the 15 comparisons at $h > 1$ rejects equal accuracy, and the CW test for the 21-lag Ridge weakens from $p = 0.071$ at one day to 0.18, 0.19 and 0.54 at 5, 10 and 22 days. The results are also not consistent across input sets: at 22 days Ridge improves by 1.1% when only the current value is added and deteriorates by 1.6% when 21 lags are added.

::: {custom-style="Table Caption"}
**Table 4.** GARCH information across forecasting horizons
:::

| h | Model | Past VIX: RMSE | + GARCHVOL~t,h~: RMSE | Δ (%) | DM p | + 21 GARCH lags: RMSE | Δ (%) | DM p |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | HAR | 2.1374 | 2.1368 | −0.03 | 0.690 | — | — | — |
|  | Ridge | 2.1696 | 2.1689 | −0.03 | 0.716 | 2.1522 | −0.80 | 0.513 |
|  | LSTM | 2.1844 | 2.4640 | +12.80 | 0.046* | 2.3090 | +5.70 | 0.118 |
| 5 | HAR | 3.9264 | 3.9253 | −0.03 | 0.725 | — | — | — |
|  | Ridge | 3.9491 | 3.9486 | −0.01 | 0.312 | 3.9518 | +0.07 | 0.928 |
|  | LSTM | 4.1059 | 4.8650 | +18.49 | 0.198 | 4.3916 | +6.96 | 0.195 |
| 10 | HAR | 4.5890 | 4.5822 | −0.15 | 0.632 | — | — | — |
|  | Ridge | 4.6236 | 4.6205 | −0.07 | 0.704 | 4.6223 | −0.03 | 0.980 |
|  | LSTM | 4.7403 | 4.8115 | +1.50 | 0.456 | 4.7581 | +0.38 | 0.782 |
| 22 | HAR | 4.6037 | 4.5885 | −0.33 | 0.854 | — | — | — |
|  | Ridge | 4.6685 | 4.6152 | −1.14 | 0.400 | 4.7442 | +1.62 | 0.365 |
|  | LSTM | 4.8147 | 4.7210 | −1.95 | 0.404 | 4.7126 | −2.12 | 0.308 |

::: {custom-style="Table Note"}
*Notes:* Test RMSE in VIX points. GARCHVOL~t,h~ is the symmetric GARCH(1,1) volatility measure matched to forecast horizon *h* and known at forecast origin *t*. “+ GARCHVOL~t,h~” adds the current value of the horizon-matched measure; “+ 21 lags” adds its 21 most recent values. Δ is the percentage change in RMSE relative to the model with past VIX only, and DM *p* is the *p*-value of the Diebold–Mariano test of that difference under squared-error loss, with *h* − 1 Newey–West lags. \* *p* < 0.05.
:::


The one result that points in favour of GARCH is the LSTM at 22 days, where the 21-lag network has a 2.1% lower RMSE and is better than its VIX-only partner in nine of ten seeds (Table A2). We do not regard this as evidence of incremental information. The seed-averaged DM test is not significant ($p = 0.31$), none of the ten seed-level tests is significant, Ridge moves in the opposite direction at the same horizon, and the improved LSTM (RMSE 4.71) is still less accurate than HAR without GARCH (4.60). What longer horizons do bring is mean reversion, and Table 2 shows that this gain comes from past VIX.

### 5.2.2 Asymmetric volatility models

The asymmetry in returns is statistically strong. Estimated on returns up to the end of the training period, GJR-GARCH and EGARCH lower the Bayesian information criterion by 208 and 244 points relative to GARCH(1,1) (Table A1), and the asymmetry parameter has the expected sign in every one of the daily estimations. Figure 3 shows what this means in April 2025. All three measures rise during the sell-off. After the rally of 9 April the VIX falls to 33.6; symmetric GARCH volatility jumps to 58.8, its highest value of the episode, while GJR-GARCH reads 48.0 and EGARCH 41.2.

![Figure 3. Symmetric and asymmetric GARCH-based volatility around April 2025. Panel (a): the VIX and the one-day GARCH(1,1), GJR-GARCH and EGARCH measures, March to May 2025. Panel (b): daily S&P 500 log returns. The dotted line marks 9 April 2025.](figures/fig3_april2025.png){width=6.3in}

Panel A of Table 5 reports the forecasting consequences. For the LSTM at the one-day horizon, replacing symmetric GARCH with GJR-GARCH or EGARCH turns a 5.7% increase in RMSE into a decrease of 1.7% or 2.1%, and both asymmetric networks are significantly more accurate than the symmetric one ($p = 0.045$ and $p = 0.049$). The difference arises in April 2025: the excess squared error of the GARCH-augmented network over the VIX-only network in that month is +310 with symmetric GARCH, −92 with GJR-GARCH and −112 with EGARCH. Asymmetric specifications therefore correct the forecasting error produced by symmetric GARCH after a large positive return.

::: {custom-style="Table Caption"}
**Table 5.** Symmetric versus asymmetric GARCH specifications, and results by volatility regime
:::

::: {custom-style="Panel"}
*Panel A. Test sample: percentage change in RMSE from adding each GARCH measure*
:::

| h | Model | Past VIX: RMSE | + GARCH: Δ% (p) | + GJR: Δ% (p) | + EGARCH: Δ% (p) | GJR vs. GARCH (p) | EGARCH vs. GARCH (p) |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | HAR | 2.1374 | −0.03 (0.690) | +0.12 (0.199) | +0.12 (0.190) | 0.335 | 0.322 |
|  | Ridge | 2.1696 | −0.80 (0.513) | −1.20 (0.262) | −0.90 (0.485) | 0.502 | 0.907 |
|  | LSTM | 2.1844 | +5.70 (0.118) | −1.69 (0.174) | −2.12 (0.085)† | 0.045* | 0.049* |
| 5 | HAR | 3.9264 | −0.03 (0.725) | +0.20 (0.429) | +0.33 (0.345) | 0.222 | 0.238 |
|  | Ridge | 3.9491 | +0.07 (0.928) | −0.75 (0.362) | −0.48 (0.619) | 0.192 | 0.491 |
|  | LSTM | 4.1059 | +6.96 (0.195) | +1.49 (0.225) | +0.41 (0.769) | 0.278 | 0.260 |
| 10 | HAR | 4.5890 | −0.15 (0.632) | +0.36 (0.537) | +0.54 (0.452) | 0.154 | 0.237 |
|  | Ridge | 4.6236 | −0.03 (0.980) | −0.31 (0.637) | +0.34 (0.686) | 0.790 | 0.787 |
|  | LSTM | 4.7403 | +0.38 (0.782) | −0.69 (0.731) | +2.84 (0.187) | 0.593 | 0.094† |
| 22 | HAR | 4.6037 | −0.33 (0.854) | +0.87 (0.549) | +2.03 (0.193) | 0.098† | 0.196 |
|  | Ridge | 4.6685 | +1.62 (0.365) | +2.40 (0.192) | +3.41 (0.145) | 0.432 | 0.381 |
|  | LSTM | 4.8147 | −2.12 (0.308) | +0.50 (0.774) | +0.67 (0.725) | 0.275 | 0.258 |

::: {custom-style="Panel"}
*Panel B. Recursive evaluation, 2017–2026: percentage change in RMSE from adding each GARCH measure, by regime*
:::

| h | Measure | HAR: all | normal | high | Ridge: all | normal | high |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | GARCH | +0.3 (0.090)† | +0.1 (0.588) | +0.5 (0.107) | +0.7 (0.162) | +1.4 (<0.001)* | +0.0 (0.976) |
|  | GJR | +0.1 (0.311) | −0.1 (0.104) | +0.4 (0.176) | +1.1 (0.020)* | +1.1 (0.001)* | +1.0 (0.216) |
|  | EGARCH | +0.0 (0.421) | +0.0 (0.458) | +0.0 (0.565) | +0.9 (0.022)* | +1.4 (<0.001)* | +0.3 (0.606) |
| 5 | GARCH | +1.3 (0.113) | +0.0 (0.881) | +2.6 (0.105) | +2.6 (0.093)† | −0.1 (0.794) | +5.6 (0.073)† |
|  | GJR | +0.9 (0.240) | −0.3 (0.291) | +2.3 (0.161) | +1.4 (0.181) | −0.0 (0.915) | +3.2 (0.152) |
|  | EGARCH | +0.1 (0.661) | +0.0 (0.838) | +0.2 (0.686) | +0.9 (0.234) | +0.1 (0.736) | +1.7 (0.243) |
| 10 | GARCH | +1.0 (0.046)* | +0.8 (0.014)* | +1.3 (0.193) | +3.1 (0.087)† | +0.7 (0.235) | +5.6 (0.108) |
|  | GJR | +0.9 (0.304) | +0.0 (0.967) | +1.7 (0.287) | +3.3 (0.153) | +0.1 (0.928) | +6.5 (0.138) |
|  | EGARCH | +0.3 (0.090)† | +0.6 (0.018)* | −0.1 (0.546) | +1.7 (0.179) | −0.0 (0.964) | +3.5 (0.147) |
| 22 | GARCH | +0.5 (0.149) | +0.8 (0.003)* | −0.2 (0.837) | +0.3 (0.561) | +0.1 (0.833) | +0.8 (0.437) |
|  | GJR | +0.4 (0.070)† | +0.4 (0.047)* | +0.4 (0.491) | +0.4 (0.580) | −0.3 (0.537) | +2.3 (0.284) |
|  | EGARCH | +0.8 (0.002)* | +0.9 (0.002)* | +0.5 (0.304) | −1.2 (0.084)† | −0.7 (0.308) | −2.9 (0.052)† |

::: {custom-style="Table Note"}
*Notes:* Panel A: entries are the percentage change in test RMSE relative to the model with past VIX only, with the Diebold–Mariano *p*-value in parentheses. HAR receives the current value of the horizon-matched measure; Ridge and the LSTM receive 21 lags. The last two columns give the *p*-value of the DM test between the model with the asymmetric measure and the same model with symmetric GARCH. Panel B: linear models re-estimated each January and evaluated on the following year, 2,422 forecasts per horizon. “High” denotes the 365 forecast origins with VIX~t~ ≥ 25 and “normal” the remainder; *p*-values are from the DM test (all) and from the test of a zero mean loss differential within the regime, with Newey–West standard errors. Positive entries mean that the GARCH-augmented model is less accurate. \* *p* < 0.05, † *p* < 0.10.
:::


They do not, however, deliver a statistically robust improvement over the VIX-only models. The gain of the asymmetric LSTMs over the VIX-only LSTM is not significant ($p = 0.17$ for GJR-GARCH and $p = 0.085$ for EGARCH, the smallest value among all comparisons in Panel A). On the validation sample, every one of the 30 GARCH-augmented networks at the one-day horizon is less accurate than its VIX-only partner, so a choice based on validation performance would not have selected any of them. For the linear models the pattern is the same as before. GJR-GARCH gives Ridge its largest gains, 1.2% at one day and 0.8% at five days, neither significant; HAR is slightly less accurate with either asymmetric measure at every horizon; and at 22 days all three families make Ridge less accurate. Across the 36 comparisons in Panel A, 15 show a lower RMSE with GARCH information, none is significant at the 5% level under squared-error loss, and the three that are significant under absolute-error loss all favour the model without GARCH (panel (b) of Figure 2). The parsimonious input set gives the same answer (Table A4). Ridge with the current value of a GARCH measure has a lower RMSE in all 12 cases, but by at most 1.1%. The two cases that are nominally significant, GJR-GARCH and EGARCH at ten days, are statistically indistinguishable from a VIX-only Ridge estimated with the same penalty, and both reverse in the recursive sample.

### 5.2.3 High- and low-volatility periods

GARCH information might be more valuable in stressed markets even if it adds nothing on average. In the test sample the direction of the results is consistent with this (Table A3). On days when the VIX is at or above 25, the GARCH-augmented model has a lower RMSE in 23 of 36 cases, and on normal days it has a higher RMSE in 30 of 36. The clearest case is the LSTM with EGARCH at the one-day horizon, which is 7.1% more accurate on high-volatility days ($p = 0.007$) and 1.4% less accurate on normal days ($p = 0.015$).

This evidence rests on few observations. Only 38 forecast origins in the test sample have a VIX of 25 or more, and 29 of them fall in April 2025 and March 2026. When the threshold is lowered to 20, which gives about 125 high-volatility days, no case is significantly better in the high-volatility regime. The recursive evaluation of the linear models over 2017–2026 provides a broader check, with 365 high-volatility origins that include February 2018, March 2020 and 2022. Panel B of Table 5 shows that the gain in stressed periods does not replicate: no GARCH measure is significantly better on high-volatility days at any horizon, and the closest case is Ridge with EGARCH at 22 days (−2.9%, $p = 0.052$). The cost on normal days does replicate. Adding a GARCH measure is significantly worse on normal days in 8 of the 24 cases and significantly better in none, and the four overall differences that are significant all go against GARCH. The apparent improvement in the test sample is therefore tied to a small number of crisis observations and does not survive the broader analysis. We do not conclude that GARCH information is more useful in high-volatility regimes.

### 5.2.4 Additional robustness

The conclusions are not sensitive to the remaining design choices. With VIX and GARCH windows of 5, 10, 20 or 21 days, none of the 48 Ridge comparisons across families and horizons is significant (smallest $p = 0.145$), and for the LSTM the symmetric GARCH input makes one-day forecasts less accurate at every window length. Across rolling and expanding estimation windows and Gaussian and Student-*t* innovations, 28 of the 48 Ridge variants with GARCH lags have a lower RMSE than Ridge and 20 a higher one; none is significant at the 5% level under the DM or CW test, and all 12 variants at 22 days are less accurate. Using the one-day, horizon-matched or 22-day measure changes the test RMSE by no more than 0.02 points in any case.

### 5.2.5 Log-VIX specification

Fernandes et al. (2014) model the logarithm of the VIX. To check whether our incremental-information result depends on using levels, we repeat the HAR, Ridge and LSTM comparisons with both the forecast target and lagged VIX inputs expressed in natural logarithms. The GARCH covariates remain in their original annualised volatility units and are matched to each horizon. The sample splits, embargo, training-sample scaling, GARCH specifications and input windows are unchanged. For Ridge, the penalty is selected on validation RMSE in VIX points after exponentiation. The LSTM retains its original architecture, training procedure and ten paired seeds, with early stopping using validation loss on the log scale. We evaluate two retransformation rules in VIX points: direct exponentiation and a residual-smearing adjustment, which multiplies the exponentiated forecast by the mean of the exponentiated log forecast errors in the validation sample, estimated separately for each model and horizon. The test observations are not used for this adjustment. LSTM forecasts are retransformed seed by seed and then averaged in VIX points before computing RMSE, MAE and Diebold–Mariano tests.

Table A5 reports 60 comparisons across the four horizons and three GARCH families for each retransformation rule: 36 for HAR and Ridge and 24 for the LSTM. For the linear models, the largest RMSE reductions are 1.19% with direct exponentiation and 1.20% with smearing; none rejects equal predictive accuracy under squared-error loss at the 5% level. With smearing, Ridge with 21 GJR-GARCH values at the one-day horizon yields a nominal 1.12% reduction in MAE ($p = 0.046$), but its squared-error comparison is not significant ($p = 0.251$) and its absolute-error gain is not significant without smearing.

The LSTM gains are concentrated at the 22-day horizon. With direct exponentiation, the LSTM with 21 symmetric GARCH values reduces RMSE by 4.50% ($p = 0.042$), and the LSTM with the current GJR-GARCH value reduces RMSE by 4.87% ($p = 0.049$; absolute-error $p = 0.039$). The two variants improve on their paired VIX-only network in eight and nine of ten seeds, respectively. These are nominal findings: with validation-residual smearing, their RMSE reductions are 4.98% and 5.58%, but neither squared-error comparison reaches the 5% level ($p = 0.062$ and $p = 0.085$), nor does either absolute-error comparison. Moreover, both augmented LSTMs remain less accurate than the VIX-only log-HAR at 22 days under both retransformation rules. At the five-day horizon, adding the current symmetric GARCH measure increases LSTM RMSE by 19.63% with direct exponentiation and 20.11% with smearing. Across the 24 LSTM comparisons under each retransformation, only eight reduce RMSE, and no squared-error or absolute-error test rejects equal accuracy at 5% under smearing. Given the number of comparisons, these unadjusted tests suggest sensitivity to the retransformation rule rather than a robust predictive improvement. Thus the principal conclusion of little reliable incremental information from GARCH is preserved under the log-VIX specification, although the nominal 22-day LSTM gains warrant further study.

### 5.2.6 No-embargo sensitivity

The main design discards the first $20+h$ validation and test observations to prevent overlapping input windows and targets across the preceding sample boundary. As a sensitivity check we retain these observations, leaving the chronological 70/15/15 cutoffs, training block, training-only scaling, forecast horizons and GARCH specifications unchanged. Ridge penalties are selected on the expanded validation sample. We evaluate HAR and Ridge on the resulting full test blocks (549, 549, 548 and 546 observations for horizons 1, 5, 10 and 22), and separately restrict the forecasts to the dates used in the main test sample without refitting. The no-embargo design can place early validation or test forecast origins before the last target date of the preceding block for $h>1$; it is not our primary leakage-free forecasting design.

Table A6 reports 36 comparisons on the full no-embargo test samples. The largest RMSE reduction is 1.35%, and the only significant gain under squared-error loss at the 5% level occurs for ten-day Ridge with the current EGARCH measure (RMSE reduction 0.97%, $p = 0.020$; absolute-error $p = 0.049$). However, when the VIX-only Ridge is re-estimated with the penalty selected by this augmented model, its RMSE is 4.4861, slightly lower than the augmented model's 4.4873, and the difference is not significant ($p = 0.898$ under squared-error loss). Restricting the no-embargo forecasts to the original test dates yields the same interpretation: the largest RMSE gain is 1.36%, the ten-day EGARCH comparison is again the only nominally significant squared-error gain and the matched-penalty comparison is not significant ($p = 0.869$). No Ridge specification significantly improves squared-error accuracy over its matched-penalty VIX-only counterpart in either evaluation. These results do not indicate reliable incremental information from GARCH in the linear models. This check is restricted to HAR and Ridge; the original embargo-based results remain the main specification for all models.

## 5.3 Discussion

*Why past VIX is difficult to beat.* The VIX is derived from option prices and is forward-looking. It reflects the information that option-market participants use when they price index volatility, which includes the recent behaviour of returns as well as scheduled events and other information that a filter of past returns cannot contain. It is also highly persistent, so its recent history already carries most of what is predictable about its near-term path. The baseline results confirm this for our sample, in line with Fernandes et al. (2014) and Wen et al. (2024): a HAR model with three slope coefficients is the most accurate model at every horizon.

*Why return-based GARCH information may be largely redundant.* A GARCH measure is a function of past S&P 500 returns. Those returns are public when options are priced, so it is plausible that the volatility information a GARCH model extracts from them is already reflected in the VIX. The correlations of 0.88 to 0.90 between the two are consistent with this, and so is the long-standing finding that implied volatility subsumes historical and GARCH-type forecasts of realised volatility (Christensen & Prabhala, 1998; Blair et al., 2001; Jiang & Tian, 2005). Our results extend that finding to forecasts of the VIX itself. We present this as an economic explanation of the evidence and not as a demonstrated causal mechanism: the tests show that GARCH volatility adds little to past VIX, not why. Nor do the results imply that GARCH volatility contains no information about the VIX. On its own it is strongly related to the index. The finding is that it provides little incremental information once past VIX is included.

*Why symmetric GARCH can mislead.* In a symmetric GARCH model the effect of a shock on variance depends only on its squared size (Engle & Ng, 1993). Implied volatility behaves differently: it rises after large losses and falls after large gains (Giot, 2005). After a large positive return the two therefore move in opposite directions, as in April 2025. A linear model that gives the GARCH input a small weight is hardly affected. A flexible model that has learned to use the input follows it and is penalised. The symmetric measure in this situation is not just uninformative; it is a misleading signal.

*Why asymmetric GARCH corrects the problem but adds little.* GJR-GARCH and EGARCH respond to the sign of returns in the same way as the VIX, which removes the error after rallies. But a measure that tracks the VIX more closely is, for the same reason, closer to duplicating it. Asymmetric specifications bring return-based volatility nearer to what the option market already prices, and they do not add information that the market lacks. This is consistent with their significant improvement over symmetric GARCH and their insignificant improvement over past VIX in the main level specification.

A final point concerns the number of tests. The 36 main level-VIX comparisons under two loss functions amount to 72 tests, so three or four rejections at the 5% level would be expected by chance. Three occur, and all favour the model without GARCH. Isolated *p*-values close to 0.05 in either direction should not be over-interpreted.

# 6. Conclusion

This paper asked whether GARCH-based volatility estimated from S&P 500 returns contains predictive information for the VIX beyond the information in past VIX. Using daily data from 2012 to 2026, GARCH measures constructed in real time, and HAR, Ridge and LSTM models evaluated out of sample at horizons of 1 to 22 days, we find that it provides little or no statistically significant incremental forecasting information. The reductions in RMSE that appear in some specifications are rarely significant, are not consistent across models, input sets and horizons, and in several cases reflect shrinkage and not information. The log-VIX sensitivity yields two nominal 22-day LSTM gains under direct exponentiation; neither remains significant under validation-residual smearing, and both augmented networks remain less accurate than log-HAR without GARCH.

The specification of the GARCH model matters in one specific way. Symmetric GARCH volatility rises after large positive returns while the VIX falls, and an LSTM that uses it becomes significantly less accurate. GJR-GARCH and EGARCH capture the asymmetric relationship between returns and volatility and eliminate this error, but they still do not produce a robust improvement over models that use past VIX alone. Apparent gains in high-volatility periods are confined to a few crisis observations and do not replicate in a longer recursive evaluation.

The practical implication is that a forecaster of the VIX loses little by relying on a simple HAR model of the index's own history. Adding return-based GARCH measures increases complexity without a reliable gain in accuracy, and if such measures are supplied to a flexible machine-learning model they should come from an asymmetric specification. In economic terms, the VIX appears to incorporate the volatility information in past index returns efficiently.

Two limitations should be noted. The neural-network results rest on a single test period, 2024–2026, in which the high-volatility days come mainly from two episodes, and on one small architecture; the longer recursive evaluation covers only the linear models. The no-embargo sensitivity analysis is restricted to the linear models. The GARCH measures also use daily returns only. Future research could examine realised-volatility measures based on intraday data, which carry more precise information about current volatility, and could test whether the result holds for other implied volatility indices and for forecasts of the direction or distribution of the VIX as well as its level.

# References

::: {custom-style="Reference"}
Andersen, T. G., & Bollerslev, T. (1998). Answering the skeptics: Yes, standard volatility models do provide accurate forecasts. *International Economic Review*, *39*(4), 885–905. https://doi.org/10.2307/2527343
:::

::: {custom-style="Reference"}
Arratia, A., El Daou, M., Kagerhuber, J., & Smolyarova, Y. (2026). Examining challenges in implied volatility forecasting: A critical review of data leakage and feature engineering combined with high-complexity models. *Computational Economics*, *68*(4), 3323–3345. https://doi.org/10.1007/s10614-025-11172-z
:::

::: {custom-style="Reference"}
Bekaert, G., & Hoerova, M. (2014). The VIX, the variance premium and stock market volatility. *Journal of Econometrics*, *183*(2), 181–192. https://doi.org/10.1016/j.jeconom.2014.05.008
:::

::: {custom-style="Reference"}
Bekaert, G., & Wu, G. (2000). Asymmetric volatility and risk in equity markets. *Review of Financial Studies*, *13*(1), 1–42. https://doi.org/10.1093/rfs/13.1.1
:::

::: {custom-style="Reference"}
Blair, B. J., Poon, S.-H., & Taylor, S. J. (2001). Forecasting S&P 100 volatility: The incremental information content of implied volatilities and high-frequency index returns. *Journal of Econometrics*, *105*(1), 5–26. https://doi.org/10.1016/S0304-4076(01)00068-9
:::

::: {custom-style="Reference"}
Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, *31*(3), 307–327. https://doi.org/10.1016/0304-4076(86)90063-1
:::

::: {custom-style="Reference"}
Bollerslev, T., Tauchen, G., & Zhou, H. (2009). Expected stock returns and variance risk premia. *Review of Financial Studies*, *22*(11), 4463–4492. https://doi.org/10.1093/rfs/hhp008
:::

::: {custom-style="Reference"}
Bucci, A. (2020). Realized volatility forecasting with neural networks. *Journal of Financial Econometrics*, *18*(3), 502–531. https://doi.org/10.1093/jjfinec/nbaa008
:::

::: {custom-style="Reference"}
Campbell, J. Y., & Thompson, S. B. (2008). Predicting excess stock returns out of sample: Can anything beat the historical average? *Review of Financial Studies*, *21*(4), 1509–1531. https://doi.org/10.1093/rfs/hhm055
:::

::: {custom-style="Reference"}
Canina, L., & Figlewski, S. (1993). The informational content of implied volatility. *Review of Financial Studies*, *6*(3), 659–681. https://doi.org/10.1093/rfs/6.3.659
:::

::: {custom-style="Reference"}
Carr, P., & Wu, L. (2009). Variance risk premiums. *Review of Financial Studies*, *22*(3), 1311–1341. https://doi.org/10.1093/rfs/hhn038
:::

::: {custom-style="Reference"}
Christensen, B. J., & Prabhala, N. R. (1998). The relation between implied and realized volatility. *Journal of Financial Economics*, *50*(2), 125–150. https://doi.org/10.1016/S0304-405X(98)00034-8
:::

::: {custom-style="Reference"}
Christensen, K., Siggaard, M., & Veliyev, B. (2023). A machine learning approach to volatility forecasting. *Journal of Financial Econometrics*, *21*(5), 1680–1727. https://doi.org/10.1093/jjfinec/nbac020
:::

::: {custom-style="Reference"}
Christie, A. A. (1982). The stochastic behavior of common stock variances: Value, leverage and interest rate effects. *Journal of Financial Economics*, *10*(4), 407–432. https://doi.org/10.1016/0304-405X(82)90018-6
:::

::: {custom-style="Reference"}
Clark, T. E., & West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, *138*(1), 291–311. https://doi.org/10.1016/j.jeconom.2006.05.023
:::

::: {custom-style="Reference"}
Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, *7*(2), 174–196. https://doi.org/10.1093/jjfinec/nbp001
:::

::: {custom-style="Reference"}
Degiannakis, S., Filis, G., & Hassani, H. (2018). Forecasting global stock market implied volatility indices. *Journal of Empirical Finance*, *46*, 111–129. https://doi.org/10.1016/j.jempfin.2017.12.008
:::

::: {custom-style="Reference"}
Degiannakis, S., & Kafousaki, E. (2025). Disaggregating VIX. *International Journal of Forecasting*, *41*(4), 1559–1588. https://doi.org/10.1016/j.ijforecast.2025.01.007
:::

::: {custom-style="Reference"}
Dickey, D. A., & Fuller, W. A. (1979). Distribution of the estimators for autoregressive time series with a unit root. *Journal of the American Statistical Association*, *74*(366), 427–431. https://doi.org/10.1080/01621459.1979.10482531
:::

::: {custom-style="Reference"}
Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, *13*(3), 253–263. https://doi.org/10.1080/07350015.1995.10524599
:::

::: {custom-style="Reference"}
Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, *50*(4), 987–1007. https://doi.org/10.2307/1912773
:::

::: {custom-style="Reference"}
Engle, R. F., & Ng, V. K. (1993). Measuring and testing the impact of news on volatility. *Journal of Finance*, *48*(5), 1749–1778. https://doi.org/10.1111/j.1540-6261.1993.tb05127.x
:::

::: {custom-style="Reference"}
Fernandes, M., Medeiros, M. C., & Scharth, M. (2014). Modeling and predicting the CBOE market volatility index. *Journal of Banking & Finance*, *40*, 1–10. https://doi.org/10.1016/j.jbankfin.2013.11.004
:::

::: {custom-style="Reference"}
Fleming, J., Ostdiek, B., & Whaley, R. E. (1995). Predicting stock market volatility: A new measure. *Journal of Futures Markets*, *15*(3), 265–302. https://doi.org/10.1002/fut.3990150303
:::

::: {custom-style="Reference"}
Giacomini, R., & White, H. (2006). Tests of conditional predictive ability. *Econometrica*, *74*(6), 1545–1578. https://doi.org/10.1111/j.1468-0262.2006.00718.x
:::

::: {custom-style="Reference"}
Giot, P. (2005). Relationships between implied volatility indexes and stock index returns. *Journal of Portfolio Management*, *31*(3), 92–100. https://doi.org/10.3905/jpm.2005.500363
:::

::: {custom-style="Reference"}
Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, *48*(5), 1779–1801. https://doi.org/10.1111/j.1540-6261.1993.tb05128.x
:::

::: {custom-style="Reference"}
Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, *33*(5), 2223–2273. https://doi.org/10.1093/rfs/hhaa009
:::

::: {custom-style="Reference"}
Hansen, P. R., & Lunde, A. (2005). A forecast comparison of volatility models: Does anything beat a GARCH(1,1)? *Journal of Applied Econometrics*, *20*(7), 873–889. https://doi.org/10.1002/jae.800
:::

::: {custom-style="Reference"}
Hao, J., & Zhang, J. E. (2013). GARCH option pricing models, the CBOE VIX, and variance risk premium. *Journal of Financial Econometrics*, *11*(3), 556–580. https://doi.org/10.1093/jjfinec/nbs026
:::

::: {custom-style="Reference"}
Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, *13*(2), 281–291. https://doi.org/10.1016/S0169-2070(96)00719-4
:::

::: {custom-style="Reference"}
Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, *9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
:::

::: {custom-style="Reference"}
Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, *12*(1), 55–67. https://doi.org/10.1080/00401706.1970.10488634
:::

::: {custom-style="Reference"}
Jiang, G. J., & Tian, Y. S. (2005). The model-free implied volatility and its information content. *Review of Financial Studies*, *18*(4), 1305–1342. https://doi.org/10.1093/rfs/hhi027
:::

::: {custom-style="Reference"}
Kambouroudis, D. S., & McMillan, D. G. (2016). Does VIX or volume improve GARCH volatility forecasts? *Applied Economics*, *48*(13), 1210–1228. https://doi.org/10.1080/00036846.2015.1096004
:::

::: {custom-style="Reference"}
Kim, H. Y., & Won, C. H. (2018). Forecasting the volatility of stock price index: A hybrid model integrating LSTM with multiple GARCH-type models. *Expert Systems with Applications*, *103*, 25–37. https://doi.org/10.1016/j.eswa.2018.03.002
:::

::: {custom-style="Reference"}
Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *Proceedings of the 3rd International Conference on Learning Representations (ICLR 2015)*. https://arxiv.org/abs/1412.6980
:::

::: {custom-style="Reference"}
Konstantinidi, E., Skiadopoulos, G., & Tzagkaraki, E. (2008). Can the evolution of implied volatility be forecasted? Evidence from European and US implied volatility indices. *Journal of Banking & Finance*, *32*(11), 2401–2411. https://doi.org/10.1016/j.jbankfin.2008.02.003
:::

::: {custom-style="Reference"}
Kristjanpoller, W., Fadic, A., & Minutolo, M. C. (2014). Volatility forecast using hybrid neural network models. *Expert Systems with Applications*, *41*(5), 2437–2442. https://doi.org/10.1016/j.eswa.2013.09.043
:::

::: {custom-style="Reference"}
Lamoureux, C. G., & Lastrapes, W. D. (1990). Persistence in variance, structural change, and the GARCH model. *Journal of Business & Economic Statistics*, *8*(2), 225–234. https://doi.org/10.1080/07350015.1990.10509794
:::

::: {custom-style="Reference"}
Liu, Q., Guo, S., & Qiao, G. (2015). VIX forecasting and variance risk premium: A new GARCH approach. *North American Journal of Economics and Finance*, *34*, 314–322. https://doi.org/10.1016/j.najef.2015.10.001
:::

::: {custom-style="Reference"}
Ljung, G. M., & Box, G. E. P. (1978). On a measure of lack of fit in time series models. *Biometrika*, *65*(2), 297–303. https://doi.org/10.1093/biomet/65.2.297
:::

::: {custom-style="Reference"}
Nelson, D. B. (1991). Conditional heteroskedasticity in asset returns: A new approach. *Econometrica*, *59*(2), 347–370. https://doi.org/10.2307/2938260
:::

::: {custom-style="Reference"}
Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*, *55*(3), 703–708. https://doi.org/10.2307/1913610
:::

::: {custom-style="Reference"}
Poon, S.-H., & Granger, C. W. J. (2003). Forecasting volatility in financial markets: A review. *Journal of Economic Literature*, *41*(2), 478–539. https://doi.org/10.1257/jel.41.2.478
:::

::: {custom-style="Reference"}
Psaradellis, I., & Sermpinis, G. (2016). Modelling and trading the U.S. implied volatility indices. Evidence from the VIX, VXN and VXD indices. *International Journal of Forecasting*, *32*(4), 1268–1283. https://doi.org/10.1016/j.ijforecast.2016.05.004
:::

::: {custom-style="Reference"}
Wen, C., Zhai, J., Wang, Y., & Cao, Y. (2024). Implied volatility is (almost) past-dependent: Linear vs non-linear models. *International Review of Financial Analysis*, *95*, 103406. https://doi.org/10.1016/j.irfa.2024.103406
:::

::: {custom-style="Reference"}
Whaley, R. E. (2000). The investor fear gauge. *Journal of Portfolio Management*, *26*(3), 12–17. https://doi.org/10.3905/jpm.2000.319728
:::

::: {custom-style="Reference"}
Whaley, R. E. (2009). Understanding the VIX. *Journal of Portfolio Management*, *35*(3), 98–105. https://doi.org/10.3905/jpm.2009.35.3.098
:::

# Appendix A. Additional Results

This appendix reports results that support the robustness analysis in Section 5.2.

::: {custom-style="Table Caption"}
**Table A1.** Symmetric and asymmetric GARCH models: fit to S&P 500 returns
:::

| Model | Log-likelihood | BIC | Parameters | Asymmetry parameter γ (t-statistic) |
|:---|---:|---:|---:|---:|
| GARCH | −10,547.0 | 21,138.9 | 5 | — |
| GJR-GARCH | −10,438.5 | 20,930.9 | 6 | +0.1762 (9.6) |
| EGARCH | −10,420.5 | 20,895.1 | 6 | −0.1371 (−13.7) |

::: {custom-style="Table Note"}
*Notes:* Student-*t* models estimated on daily returns from January 1990 to the end of the training period (4 April 2022).
:::

::: {custom-style="Table Caption"}
**Table A2.** LSTM with 21 GARCH lags: results across ten paired seeds
:::

| h | GARCH measure | Mean paired RMSE difference | Seeds better (test) | Per-seed DM: better / worse | Seeds better (validation) |
|---:|:---|---:|---:|---:|---:|
| 1 | GARCH | +0.124 | 2/10 | 0 / 1 | 0/10 |
|  | GJR | −0.036 | 6/10 | 3 / 0 | 0/10 |
|  | EGARCH | −0.051 | 7/10 | 2 / 0 | 0/10 |
| 5 | GARCH | +0.292 | 2/10 | 0 / 0 | 0/10 |
|  | GJR | +0.034 | 3/10 | 0 / 0 | 0/10 |
|  | EGARCH | −0.017 | 5/10 | 0 / 0 | 0/10 |
| 10 | GARCH | +0.046 | 3/10 | 0 / 0 | 0/10 |
|  | GJR | +0.006 | 6/10 | 0 / 0 | 0/10 |
|  | EGARCH | +0.141 | 2/10 | 0 / 0 | 1/10 |
| 22 | GARCH | −0.130 | 9/10 | 0 / 0 | 8/10 |
|  | GJR | +0.028 | 5/10 | 0 / 0 | 7/10 |
|  | EGARCH | +0.018 | 5/10 | 0 / 1 | 6/10 |

::: {custom-style="Table Note"}
*Notes:* The paired difference is the test RMSE of the GARCH-augmented LSTM minus that of the VIX-only LSTM trained with the same seed. “Per-seed DM” counts the seeds in which the Diebold–Mariano test (squared-error loss, 5% level) finds the GARCH-augmented network significantly better / significantly worse.
:::

::: {custom-style="Table Caption"}
**Table A3.** Test sample: percentage change in RMSE from adding each GARCH measure, by volatility regime
:::

| h | Measure | HAR: normal | high | Ridge: normal | high | LSTM: normal | high |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | GARCH | +0.1 | −0.1 | +2.0* | −5.2† | +0.1 | +12.9 |
|  | GJR | −0.1 | +0.4* | +1.1† | −4.7† | +1.2* | −5.8* |
|  | EGARCH | −0.0 | +0.4* | +1.3* | −4.3 | +1.4* | −7.1* |
| 5 | GARCH | +0.0 | −0.3 | +0.6 | −2.1 | −0.1 | +26.9 |
|  | GJR | +0.2 | +0.0 | +0.7 | −7.3* | +1.9 | +0.1 |
|  | EGARCH | +0.4 | +0.0 | +0.9 | −6.9* | +1.7 | −3.8 |
| 10 | GARCH | +0.0 | −1.2 | −0.0 | −0.1 | +0.3 | +0.8 |
|  | GJR | +0.5 | −0.4 | +0.3 | −3.5 | +1.8 | −10.6 |
|  | EGARCH | +0.8 | −0.9 | +1.0 | −3.3 | +3.0 | +2.4 |
| 22 | GARCH | +0.4 | −3.9 | +1.1 | +4.4 | −1.3 | −5.7 |
|  | GJR | +1.0 | +0.2 | +3.0* | −0.5 | −0.4 | +4.3† |
|  | EGARCH | +2.5 | −0.4 | +5.2* | −6.4 | +0.2 | +2.5 |

::: {custom-style="Table Note"}
*Notes:* “High” denotes the 38 forecast origins in the test sample with VIX~t~ ≥ 25. \* and † denote *p* < 0.05 and *p* < 0.10 for the test of a zero mean loss differential within the regime.
:::

::: {custom-style="Table Caption"}
**Table A4.** Parsimonious specification: past VIX plus the current value of each GARCH measure
:::

| h | Measure | Ridge + GARCHVOL~t,h~: Δ% (p), test | p vs. same-penalty Ridge | Ridge + GARCHVOL~t,h~: Δ% (p), 2017–2026 | LSTM + GARCHVOL~t,h~: Δ% (p), test | Seeds worse | Per-seed DM: better / worse |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 1 | GARCH | −0.03 (0.716) | 0.716 | +0.00 (0.985) | +12.8 (0.046)* | 10/10 | 0 / 4 |
|  | GJR | −0.07 (0.720) | 0.361 | −0.00 (0.979) | +3.1 (0.328) | 6/10 | 1 / 0 |
|  | EGARCH | −0.14 (0.608) | 0.343 | +0.22 (0.542) | −0.3 (0.920) | 5/10 | 0 / 0 |
| 5 | GARCH | −0.01 (0.312) | 0.312 | +2.33 (0.018)* | +18.5 (0.198) | 9/10 | 0 / 0 |
|  | GJR | −0.29 (0.346) | 0.864 | +0.96 (0.377) | +5.6 (0.302) | 9/10 | 0 / 0 |
|  | EGARCH | −0.26 (0.415) | 0.834 | −0.27 (0.576) | −0.4 (0.853) | 6/10 | 0 / 0 |
| 10 | GARCH | −0.07 (0.704) | 0.313 | +1.14 (0.131) | +1.5 (0.456) | 7/10 | 0 / 0 |
|  | GJR | −0.75 (0.029)* | 0.786 | +1.06 (0.448) | −1.9 (0.454) | 5/10 | 0 / 0 |
|  | EGARCH | −0.65 (0.042)* | 0.869 | +1.43 (0.011)* | −2.0 (0.310) | 5/10 | 0 / 0 |
| 22 | GARCH | −1.14 (0.400) | 0.602 | +0.59 (0.210) | −1.9 (0.404) | 3/10 | 0 / 0 |
|  | GJR | −0.85 (0.349) | 0.981 | +1.14 (0.006)* | −3.4 (0.212) | 0/10 | 0 / 0 |
|  | EGARCH | −0.57 (0.472) | 0.357 | +0.88 (0.004)* | −1.1 (0.573) | 4/10 | 0 / 2 |

::: {custom-style="Table Note"}
*Notes:* Entries are percentage changes in RMSE relative to the model with past VIX only, with Diebold–Mariano *p*-values in parentheses. “Same-penalty Ridge” is the VIX-only Ridge re-estimated with the penalty selected by the GARCH-augmented model. \* *p* < 0.05.
:::


::: {custom-style="Table Caption"}
**Table A5.** Log-VIX robustness: incremental GARCH information in HAR, Ridge and LSTM
:::

::: {custom-style="Panel"}
*Panel A. Direct exponentiation*
:::

| h | Model | GARCH input | Past log-VIX: RMSE | GARCH: Δ% (p) | GJR-GARCH: Δ% (p) | EGARCH: Δ% (p) |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | HAR | Current | 2.1176 | −0.01 (0.839) | +0.01 (0.655) | +0.03 (0.630) |
|  | Ridge | Current | 2.1219 | −0.02 (0.662) | −0.02 (0.888) | −0.03 (0.914) |
|  | Ridge | 21 lags | 2.1219 | −1.14 (0.269) | −1.19 (0.250) | −0.82 (0.382) |
|  | LSTM | Current | 2.1289 | +5.68 (0.200) | +1.41 (0.532) | −0.51 (0.740) |
|  | LSTM | 21 lags | 2.1289 | +4.61 (0.228) | −1.42 (0.405) | −1.13 (0.451) |
| 5 | HAR | Current | 3.8118 | +0.03 (0.176) | −0.02 (0.554) | 0.00 (0.975) |
|  | Ridge | Current | 3.8117 | −0.04 (0.128) | −0.07 (0.408) | −0.06 (0.749) |
|  | Ridge | 21 lags | 3.8117 | +0.01 (0.976) | −0.38 (0.270) | −0.42 (0.374) |
|  | LSTM | Current | 3.9218 | +19.63 (0.202) | +7.21 (0.205) | +1.18 (0.586) |
|  | LSTM | 21 lags | 3.9218 | +7.30 (0.194) | +2.44 (0.144) | +2.40 (0.176) |
| 10 | HAR | Current | 4.4585 | −0.07 (0.213) | −0.09 (0.563) | −0.03 (0.936) |
|  | Ridge | Current | 4.4581 | −0.14 (0.137) | −0.19 (0.316) | −0.18 (0.616) |
|  | Ridge | 21 lags | 4.4581 | +0.29 (0.589) | −0.17 (0.669) | −0.38 (0.484) |
|  | LSTM | Current | 4.5922 | +3.57 (0.277) | +5.87 (0.190) | +2.12 (0.197) |
|  | LSTM | 21 lags | 4.5922 | +1.94 (0.352) | +2.61 (0.174) | +3.21 (0.134) |
| 22 | HAR | Current | 4.6335 | −0.54 (0.383) | −0.31 (0.583) | +0.35 (0.703) |
|  | Ridge | Current | 4.6678 | −0.50 (0.317) | −0.39 (0.437) | −0.07 (0.920) |
|  | Ridge | 21 lags | 4.6678 | +1.45 (0.272) | +0.70 (0.340) | +1.02 (0.469) |
|  | LSTM | Current | 4.9287 | −4.14 (0.093)† | −4.87 (0.049)* | −3.52 (0.102) |
|  | LSTM | 21 lags | 4.9287 | −4.50 (0.042)* | +0.80 (0.730) | −0.80 (0.686) |

::: {custom-style="Panel"}
*Panel B. Validation-residual smearing adjustment*
:::

| h | Model | GARCH input | Past log-VIX: RMSE | GARCH: Δ% (p) | GJR-GARCH: Δ% (p) | EGARCH: Δ% (p) |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | HAR | Current | 2.1173 | −0.01 (0.825) | +0.01 (0.647) | +0.04 (0.588) |
|  | Ridge | Current | 2.1216 | −0.02 (0.644) | −0.02 (0.883) | −0.03 (0.907) |
|  | Ridge | 21 lags | 2.1216 | −1.15 (0.271) | −1.20 (0.251) | −0.83 (0.381) |
|  | LSTM | Current | 2.1288 | +5.82 (0.193) | +1.44 (0.523) | −0.45 (0.771) |
|  | LSTM | 21 lags | 2.1288 | +4.70 (0.222) | −1.41 (0.409) | −1.12 (0.460) |
| 5 | HAR | Current | 3.8082 | +0.03 (0.217) | −0.01 (0.662) | +0.01 (0.963) |
|  | Ridge | Current | 3.8079 | −0.04 (0.160) | −0.06 (0.495) | −0.05 (0.803) |
|  | Ridge | 21 lags | 3.8079 | +0.03 (0.944) | −0.37 (0.327) | −0.40 (0.390) |
|  | LSTM | Current | 3.9194 | +20.11 (0.200) | +7.46 (0.207) | +1.28 (0.582) |
|  | LSTM | 21 lags | 3.9194 | +7.48 (0.193) | +2.50 (0.139) | +2.49 (0.167) |
| 10 | HAR | Current | 4.4486 | −0.06 (0.266) | −0.06 (0.693) | 0.00 (1.000) |
|  | Ridge | Current | 4.4482 | −0.14 (0.175) | −0.16 (0.406) | −0.15 (0.677) |
|  | Ridge | 21 lags | 4.4482 | +0.33 (0.570) | −0.11 (0.806) | −0.33 (0.558) |
|  | LSTM | Current | 4.5901 | +3.67 (0.304) | +5.97 (0.217) | +2.14 (0.193) |
|  | LSTM | 21 lags | 4.5901 | +1.91 (0.380) | +2.59 (0.179) | +3.23 (0.128) |
| 22 | HAR | Current | 4.6109 | −0.51 (0.441) | −0.21 (0.713) | +0.37 (0.704) |
|  | Ridge | Current | 4.6478 | −0.49 (0.358) | −0.33 (0.521) | −0.11 (0.888) |
|  | Ridge | 21 lags | 4.6478 | +1.60 (0.247) | +0.94 (0.222) | +1.12 (0.466) |
|  | LSTM | Current | 4.9310 | −4.57 (0.124) | −5.58 (0.085)† | −4.03 (0.165) |
|  | LSTM | 21 lags | 4.9310 | −4.98 (0.062)† | +0.69 (0.783) | −1.00 (0.688) |

::: {custom-style="Table Note"}
*Notes:* Baseline RMSE is in VIX points; Δ% is the change from adding horizon-matched GARCH (two-sided squared-error DM *p*-values in parentheses). Current and 21 lags use one value and the 21 most recent values, respectively. Both VIX inputs and targets use natural logs; GARCH remains in annualised volatility units. Splits and embargo match the main design. Panel B uses validation-only mean exponentiated log residuals as smearing factors. LSTM forecasts average ten paired seeds after retransformation; the current-value network repeats that known measure across its sequence. The replication CSVs contain full metrics and seed-level results. \* *p* < 0.05, † *p* < 0.10.
:::


::: {custom-style="Table Caption"}
**Table A6.** No-embargo sensitivity: incremental GARCH information in the linear forecasting models
:::

| h | Model | GARCH input | Past VIX: RMSE | GARCH: Δ% (p) | GJR-GARCH: Δ% (p) | EGARCH: Δ% (p) |
|---:|:---|:---|---:|---:|---:|---:|
| 1 | HAR | Current | 2.0975 | −0.03 (0.687) | +0.12 (0.196) | +0.12 (0.185) |
|  | Ridge | Current | 2.1282 | −0.06 (0.551) | −0.17 (0.610) | −0.17 (0.599) |
|  | Ridge | 21 lags | 2.1282 | −0.84 (0.512) | −1.35 (0.291) | −0.84 (0.494) |
| 5 | HAR | Current | 3.8440 | −0.03 (0.733) | +0.20 (0.418) | +0.33 (0.339) |
|  | Ridge | Current | 3.8699 | −0.03 (0.325) | −0.24 (0.362) | −0.54 (0.337) |
|  | Ridge | 21 lags | 3.8699 | −0.06 (0.935) | −0.98 (0.357) | −0.75 (0.539) |
| 10 | HAR | Current | 4.4827 | −0.15 (0.631) | +0.36 (0.539) | +0.52 (0.467) |
|  | Ridge | Current | 4.5312 | −0.21 (0.322) | −0.19 (0.656) | −0.97 (0.020)* |
|  | Ridge | 21 lags | 4.5312 | +0.22 (0.830) | −0.54 (0.428) | −0.18 (0.843) |
| 22 | HAR | Current | 4.6958 | −0.31 (0.847) | +0.70 (0.586) | +1.49 (0.298) |
|  | Ridge | Current | 4.7584 | −0.77 (0.591) | −0.65 (0.421) | −0.95 (0.267) |
|  | Ridge | 21 lags | 4.7584 | +1.80 (0.259) | +2.09 (0.204) | +2.94 (0.162) |

::: {custom-style="Table Note"}
*Notes:* Full no-embargo test blocks contain 549, 549, 548 and 546 observations at horizons 1, 5, 10 and 22, respectively. Entries report the VIX-only RMSE in VIX points and the percentage change in RMSE with each horizon-matched GARCH measure; two-sided squared-error Diebold–Mariano *p*-values are in parentheses. The 70/15/15 chronological cutoffs, training sample and training-only scaling are unchanged; the first 20 + *h* observations of the validation and test blocks are retained rather than discarded. At multi-day horizons this can allow early forecast origins to precede the preceding block’s last target date; the embargo-based design remains the main specification. For the ten-day Ridge with current EGARCH, the nominal RMSE gain (−0.97%, *p* = 0.020) is not significant against a VIX-only Ridge with the augmented penalty (*p* = 0.898). Matched-date results and absolute-loss and same-penalty comparisons are supplied in the replication CSV. LSTM models are not re-estimated. \* *p* < 0.05, † *p* < 0.10.
:::

