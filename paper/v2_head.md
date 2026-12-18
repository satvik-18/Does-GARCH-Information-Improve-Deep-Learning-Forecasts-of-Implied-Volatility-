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
This paper studies whether the conditional volatility of S&P 500 returns has additional information about the VIX compared to the VIX’s own history. With daily data covering 2012 to 2026, we introduce real-time GARCH(1,1), GJR-GARCH and EGARCH volatility indicators, re-estimated daily using only the historical returns, into HAR, Ridge and LSTM models, and assess forecasts 1, 5, 10 and 22 days ahead in strict out-of-sample mode. GARCH-type volatility ⟦-does not add-⟧⟦+adds little or no+⟧ statistically significant information to forecasts ⟦+beyond past VIX +⟧at any horizon. The symmetric GARCH indicator worsens LSTM forecasts after large positive returns since it interprets a rise as a risk increase. GJR-GARCH and EGARCH resolve the problem but do not offer robust advantages relative to the use of past VIX in forecast models. Perceived advantages in the presence of high volatility do not hold under recursive evaluation over 2017-2026.
:::

::: {custom-style="Keywords"}
**Keywords:** VIX; implied volatility; GARCH; asymmetric volatility; volatility forecasting; HAR; LSTM; out-of-sample evaluation

**JEL classification:** C22; C53; C58; G13; G17
:::

# 1. Introduction

The CBOE Volatility Index (VIX) captures the expected volatility of the S&P 500 index for the coming 30 calendar days. The VIX is computed using the prices of many S&P 500 index options and therefore provides a market-based measure of the anticipated volatility in contrast to statistical measures (Whaley, 2009). The tendency of the VIX to increase substantially when equities fall sharply has made it be regarded as the fear index of the market (Whaley, 2000). Predictions of the VIX have various practical applications. First, there is trading in futures and options on the index and hence predicting the VIX is equivalent to forecasting future payoffs on such instruments. Second, the implied volatility is used in the valuation, margining, value at risk computation, and in volatility targeting strategy. Finally, the difference between the implied and realized variance which is called the variance risk premium (Carr & Wu, 2009) has been found to predict stock returns (Bollerslev et al., 2009).

There is ample research on the dynamics of the VIX index. The index is characterized by high persistence: the first order autocorrelation of the index in the sample is 0.96, and even when considering the index's value from 22 days ago, it remains 0.56. Fernandes et al. (2014) ⟦-prove-⟧⟦+show+⟧ that the ⟦-heterogenous autoregression-⟧⟦+heterogeneous autoregressive+⟧ (HAR) model, which has a potential to capture such long-range dependence through a few lagged averages, performs superiorly compared to other models on short horizons, with an increasing benefit of the use of macro-financial predictors and non-linear terms as the horizon grows. Another similar conclusion is made by Wen et al. (2024), who show that the implied volatility is "(almost) past-dependent," that the lagged implied volatility drives the majority of the predictive power of the model, and that the linear Ridge regression can provide the same (or even better) forecast as more complex machine learning methods. Predictability of implied volatility indices has also been documented by Konstantinidi et al. (2008); however, although statistically significant, the predictability effect is too small to be profitable.

One possible supplemental piece of information could be the volatility of the underlying market. The GARCH models (Engle, 1982; Bollerslev, 1986) use the historical returns on the S&P 500 to estimate the conditional volatility. The VIX, on the other hand, is forward-looking and uses option prices, which makes the two measures different approaches to the same latent variable. These two pieces of information have been used together previously. For example, Liu et al. (2015) and Hao and Zhang (2013) calculate the implied VIX using GARCH models and compare them to the market index. Many studies have analyzed whether implied volatility ⟦-includes the GARCH estimates-⟧⟦+subsumes the information in GARCH estimates+⟧ if the goal is to predict future realized volatility (Christensen & Prabhala, 1998; Blair et al., 2001). In hybrid models, researchers use GARCH estimates as an input into neural networks to predict future realized volatility (Kim & Won, 2018). However, what all these studies fail to test directly is the inverse question for the VIX. There exists a large number of studies that show the predictive power of ⟦-VIX and implied volatility in the past-⟧⟦+past VIX and past implied volatility+⟧, but very little is known about the contribution of conditional volatility estimated using GARCH from the underlying market if the past VIX is already included.

This research aims to fill this gap by investigating the extent to which the use of volatility generated by the GARCH framework improves the prediction of the VIX relative to the historical VIX itself. In order to answer this question, three forecast models are estimated – a HAR model, Ridge regression and an LSTM neural network – for each of which two specifications are estimated: the first based solely on the past data on the VIX, and the second based on past data on the VIX combined with a volatility estimate produced by the GARCH model, while keeping all else constant. The GARCH-based volatilities are calculated for a symmetric GARCH(1,1) model as well as for two asymmetric models – GJR-GARCH and EGARCH. All models are re-estimated daily on the basis of returns available on that particular day to ensure no forecaster makes use of any information about the future. The forecasting horizon includes one, five, ten and twenty-two trading days.

There is limited evidence of the usefulness of volatility estimated using GARCH in improving the accuracy of VIX forecasts relative to forecasts solely based on past VIX. One-day-ahead forecast accuracy gains from adding the present GARCH-based estimate to the model are no larger than 0.001 VIX ⟦+points +⟧in the case of both the HAR and Ridge models, and there is no GARCH-enhanced model that achieves a gain that is statistically significant and robust at any of the four forecasting horizons. As far as the LSTM is concerned, utilizing ⟦+symmetric +⟧GARCH-based volatility inputs reduces forecast accuracy⟦+,+⟧ ⟦-because of-⟧⟦+and the loss comes from+⟧ a single event. The spike in symmetric GARCH-based volatility after the rally on 9 April 2025 contrasts with the decrease in the VIX. Adding a term for asymmetry ⟦-reduces the effect, but neither GJR-GARCH nor EGARCH inputs produce an LSTM forecast that is significantly better than that of the LSTM without GARCH inputs. More precisely-⟧⟦+eliminates the effect, and the LSTM with GJR-GARCH or EGARCH inputs is significantly more accurate than the LSTM with symmetric GARCH inputs. However+⟧, it is not significantly better than the forecast made by the LSTM that uses past VIX⟦+ alone+⟧. The use of GARCH-based volatility inputs seems to be useful ⟦-only on volatile days but not under-⟧⟦+on high-volatility days in the test period, but this does not hold under+⟧ a recursive forecasting evaluation for 2017 to 2026, including three ⟦+high-volatility +⟧episodes (2018, 2020, and 2022).

The contribution of this work comprises three aspects. The first is that the study makes a direct assessment of the added value of return-based GARCH volatility for the VIX through testing each model with and without this measure, as opposed to comparing GARCH-type and implied-volatility forecasts of another variable. The second aspect is that a comparison of conventional and deep learning forecasting methods is carried out under a strict leakage-proof framework. GARCH inputs are calculated in real-time ⟦-using over 44,000 re-estimations per day-⟧⟦+by re-estimating each model every day, over 44,000 estimations in total+⟧, samples are split chronologically with an embargo between chunks, and all LSTM comparisons are done on ten ⟦-random pairs of seeds-⟧⟦+paired random seeds+⟧. Finally, the choice between symmetric and asymmetric GARCH models is shown to impact the usefulness of return-based volatility in terms of providing misleading signals to the forecasting model after large positive returns in case of symmetric models and ⟦-reducing-⟧⟦+removing+⟧ the problem in case of asymmetric ones⟦+, which nevertheless do not add robust forecasting gains+⟧.

The rest of the paper is organised as follows. Section 2 reviews the related literature. Section 3 describes the data and preliminary evidence. Section 4 sets out the forecasting methodology. Section 5 presents the results, robustness checks and discussion, and Section 6 concludes⟦+.+⟧

# ⟦+2. Related Literature+⟧

## 2.1 VIX and implied-volatility forecasting

The early literature has identified the basic time series features of the index. According to Fleming et al. (1995), the CBOE index displays high persistence and reacts inversely and ⟦-asymetrically-⟧⟦+asymmetrically+⟧ to stock returns. The model free implied volatility used as the main element of the modern VIX is shown to contain the information provided by Black-Scholes implied volatility and historical variance in the study conducted by Jiang and Tian (2005). The decomposition of squared VIX into variance of returns and variance risk premium was conducted by Bekaert and Hoerova (2014).

⟦-Secondly, the studies focus on enhancing forecasting accuracy of the index itself.-⟧⟦+A second group of studies focuses on forecasting the index itself.+⟧ For instance, Konstantinidi et al. (2008) make a comparison between time-series approaches and economic variable approaches in forecasting several European and American implied volatility indices, and find statistically significant but economically small forecasting power. Fernandes et al. (2014) apply an HAR specification for modelling log-VIX with macro-finance variables and the neural network model, and find that the pure HAR specification is hard to beat up to ten days ahead. Psaradellis ⟦-&-⟧⟦+and+⟧ Sermpinis (2016) combine HAR models with heuristic machine learning approaches for forecasting the VIX, VXN and VXD indices, whereas Degiannakis et al. (2018) evaluate both parametric and non-parametric forecasts of a number of international implied volatility indices. Wen et al. (2024) expand the analysis to the implied volatility surface of S&P 500 and SSE 50 ETF options with linear and nonlinear machine learning models. Generally, the above literature suggests that improvements compared with the benchmark forecasts are possible but small and conditional upon the forecast horizon and the evaluation design.

## 2.2 Persistence and own-history predictability

The primary regularity found in this literature is that the implied volatility is highly predictable based on its history. According to Fernandes et al. (2014), the reason behind that is the existence of long-range dependence in the VIX and this can be modeled using the HAR approach of Corsi (2009). According to Wen et al. (2024), adding extra lags of the implied volatility increases the prediction accuracy and, after these lags are added, non-linear learners do not perform better than the ridge regression. ⟦-The result holds true in general for the machine learning literature.-⟧⟦+This is consistent with evidence from the wider machine learning literature.+⟧ Gu et al. (2020) establish that machine learning helps in asset pricing due to the ability to deal with numerous predictors and interactions among them. In the case of realized volatility, Bucci (2020) and Christensen et al. (2023) find that neural networks and other machine learning methods work better than the HAR models especially when additional predictors are present and at longer horizons. When there is only one persistent predictor in the information set, there is little scope for flexible models to gain an advantage. Therefore, a new predictor of the VIX needs to be benchmarked against the own-history model which is already close to the best possible performance.

## 2.3 GARCH and volatility forecasting

ARCH model introduced by Engle (1982) and its generalization by Bollerslev (1986) capture volatility clustering in returns and continue to represent the standard approach to conditional volatility estimation. Asymmetry in the response of stock-market volatility to returns exists as well. Christie (1982) attributes it to financial leverage, whereas Bekaert and Wu (2000) point at volatility feedback as a reason. GJR-GARCH model of Glosten et al. (1993) and EGARCH model of Nelson (1991) allow for greater impact of negative shocks on volatility compared to positive ones of the same magnitude, and Engle and Ng (1993), using news impact curves, ⟦-prove-⟧⟦+show+⟧ that this asymmetry is a pronounced feature of equity returns. Such an asymmetry exists for implied volatility as well. The VIX ⟦-responds more positively to market falls than it does negatively to equivalent rises-⟧⟦+rises more after market falls than it declines after equivalent rises+⟧ (Whaley, 2000; Giot, 2005).

The performance of GARCH models is benchmark-dependent. Andersen and Bollerslev (1998) ⟦-prove-⟧⟦+show+⟧ the accuracy of GARCH forecasts relative to realized volatility, whereas Hansen and Lunde (2005) show that GARCH(1,1) model is not easy to beat in case of exchange rates, but is beaten by asymmetric models in case of equity returns. Poon and Granger (2003) argue that option-implied volatility is usually a better predictor of future volatility than time-series models. Canina and Figlewski (1993) present one of the first exceptions, although Christensen and Prabhala (1998) and Blair et al. (2001) claim that implied volatility captures most of information contained in historical and ARCH-type forecasts. Kambouroudis and McMillan (2016) investigate the reverse issue, trying to find out if adding the VIX into GARCH-based forecasts of return volatility will improve results. Another strand of literature ties together the two indicators using the option pricing theory: Hao and Zhang (2013) and Liu et al. (2015) ⟦-prove-⟧⟦+show+⟧ that GARCH-based forecasts of the VIX are ⟦+systematically +⟧lower than the actual market VIX, which can be interpreted as variance risk premium. Finally, there are hybrid approaches which use GARCH forecasts as inputs for neural networks. Kristjanpoller et al. (2014) and Kim and Won (2018) show that such hybrids give better forecasts of realized volatility.

## 2.4 Position of this paper

This paper differs from the existing literature in three respects. The forecasting target is the VIX itself, not realised volatility, so the question is whether return-based information predicts the option market’s own measure. The test is incremental: each model is estimated with and without the GARCH measure under an identical design, so that a difference in accuracy can be attributed to the GARCH information and not to a change of model. And the GARCH inputs are constructed in real time. Hybrid studies do not always make clear whether their GARCH features were generated without data from the forecast period. We re-estimate the models every day on past data only, and we compare symmetric and asymmetric specifications under the same procedure.

# 3. Data and Preliminary Evidence

## 3.1 Data sources and sample

The data used are the closing prices of the VIX on a daily basis, available in the historical data file provided by Cboe Global Markets. Data on closing levels of the S&P 500 index are obtained from Yahoo Finance. The period considered is 3 January 2012 to 21 August 2026. The two time series are matched on their trading dates through an inner join, resulting in 3,680 common trading days. Thirty-two days for which the value of VIX is available while the cash equity market is closed are deleted due to the absence of a match in return. Daily returns are continuously compounded and are expressed in percent, $r_t = 100\,\ln(P_t/P_{t-1})$, where $P_t$ is the closing index level. The period starts after the revision in 2003 of the VIX calculation methodology, and thus the entire sample has one index definition. To ensure good quality of data, a comparison between the two ⟦+VIX +⟧series provided by Cboe and by Yahoo Finance is done, with both series matching to two decimals on 99.76% of common dates. The S&P 500 return history starting from January 1990 is used for estimating the GARCH models so that the first day of the forecast sample uses 22 years of history.

## 3.2 Descriptive statistics

Panel A of Table 1 reports descriptive statistics. The VIX has a mean of 17.75 and a median of 16.18, and is strongly right-skewed (skewness 2.86): it lies between 12 and 20 on about two-thirds of days and occasionally jumps to much higher levels. Its sample maximum of 82.69 was reached on 16 March 2020, and its minimum is 9.14. Daily S&P 500 returns have a mean of 0.049% and a standard deviation of 1.05%. They are negatively skewed (−0.64) and heavy-tailed (kurtosis 19.3). The largest daily loss, −12.77%, occurred on 16 March 2020 and the largest gain, +9.09%, on 9 April 2025. Both dates play a role in the results below.

{{TABLE1}}

## 3.3 Persistence of the VIX

Panel B of Table 1 illustrates the high persistence of the VIX series. The autocorrelation of the index is 0.961 at one day, 0.854 at five days and 0.563 at 22 days. ⟦-However-⟧⟦+Nevertheless+⟧, the augmented Dickey-Fuller test (Dickey & Fuller, 1979) ⟦-cannot reject-⟧⟦+rejects+⟧ a unit root (test statistic −5.56), and hence, the index is stationary and mean reverting but exhibits a slow rate of mean reversion. There are two key consequences of this persistence for the forecasting exercise. First, in the case of one-day horizon, the effect of mean reversion is relatively low compared to the innovations of the series at each day, meaning that the ⟦-series itself-⟧⟦+current value of the series+⟧ is a good forecast and serves as a hard-to-beat benchmark. Second, as the horizon grows, mean reversion gains importance, and the models estimating mean reversion ⟦-will outperform-⟧⟦+should gain on+⟧ the benchmark.⟦+ This motivates including an autoregression and a HAR model among the baselines, and examining horizons up to 22 days.+⟧

## 3.4 Volatility clustering in S&P 500 returns

The return series, on its own, shows little autocorrelation, but the square of the return shows strong autocorrelation. The first order autocorrelation of the squares is 0.449; the Ljung-Box (Ljung & Box, 1978) statistic for ten lags is 3,955; and the Engle (1982) ARCH-LM statistic for five lags is 1,109. All three tests reject the null of no conditional heteroskedasticity at the standard levels. This is the phenomenon of volatility clustering that the GARCH framework is intended to capture, and provides justification for using the GARCH filter to summarise the information in returns. A GARCH(1,1) model with Student-t errors is a better fit for the returns than a corresponding Gaussian version (as measured by the Bayesian Information Criterion, which goes down from 9,247 to 9,019 using a full sample fit solely for descriptive purposes).⟦+ This is consistent with the heavy tails in Panel A, and we therefore use Student-t innovations in the main specification.+⟧

## 3.5 GARCH-based volatility and the VIX

In Figure 1, the VIX is plotted against the real-time volatility measures calculated using the GARCH approach from Section 4, while Panel C in Table 1 presents the ⟦-correlation between the measures-⟧⟦+relationship between these measures and the VIX+⟧ in the training period. There are three important aspects to take into account. First, all the measures are highly correlated with the VIX levels: the correlation coefficient is from 0.88 to 0.90. Second, the VIX exceeds all the measures by approximately three points⟦+ on average+⟧. Such a difference is consistent with the concept of variance risk premium and with the findings of Carr and Wu (2009) and Liu et al. (2015). Third, the dynamic characteristics of the measures are quite different. The correlation between the changes in VIX from day to day and the changes in symmetric GARCH volatility from day to day is 0.49, while the correlation for GJR-GARCH and EGARCH volatility is 0.78 and 0.81 correspondingly. It is explained by the results presented in the last two columns. On 47 days when S&P 500 increased more than 2% on a daily basis, the VIX decreased on average by 3.9 points, symmetric GARCH volatility increased by 1.9 points, while GJR-GARCH and EGARCH volatility decreased by 1.7 and 2.1 points.

![Figure 1. The VIX and leakage-free GARCH-based volatility measures, January 2012 to August 2026. Each measure is the annualised one-day-ahead conditional volatility of S&P 500 returns, re-estimated every trading day on an expanding window of past returns with Student-*t* innovations. Shaded areas mark the validation and test periods.](figures/fig1_vix_garch.png){width=6.3in}

These features motivate the design that follows. The high correlation in levels suggests that much of what a GARCH measure knows may already be in the VIX, so the relevant question is whether anything incremental remains. The difference in day-to-day behaviour suggests that the answer may depend on whether the GARCH model allows for asymmetry.

# 4. Forecasting Methodology

## 4.1 Baseline models

The target is the level of the VIX $h$ trading days ahead, $\mathrm{VIX}_{t+h}$, and all forecasts are direct: a separate model is estimated for each horizon. The baseline information set is the most recent 21 daily values, $\mathrm{VIX}_t, \mathrm{VIX}_{t-1}, \dots, \mathrm{VIX}_{t-20}$, roughly one trading month. We consider five baseline models.

The random walk sets $\widehat{\mathrm{VIX}}_{t+h|t} = \mathrm{VIX}_t$ and has no estimated parameters. The autoregression, used at the one-day horizon, is $\mathrm{VIX}_{t+1} = c + \sum_{j=0}^{p-1}\phi_j \mathrm{VIX}_{t-j} + u_{t+1}$, with the order $p$ chosen on the validation sample, which selects $p = 1$. The HAR model follows Corsi (2009) and Fernandes et al. (2014):

$$\mathrm{VIX}_{t+h} = \beta_0 + \beta_d\,\mathrm{VIX}_t + \beta_w\,\overline{\mathrm{VIX}}^{(5)}_t + \beta_m\,\overline{\mathrm{VIX}}^{(21)}_t + u_{t+h},$$

where $\overline{\mathrm{VIX}}^{(k)}_t$ is the average of the last $k$ daily values. It is estimated by ordinary least squares. The Ridge regression (Hoerl & Kennard, 1970) uses all 21 lags as separate regressors and shrinks their coefficients towards zero, following Wen et al. (2024):

$$\hat{\beta} = \arg\min_{\beta}\ \sum_t \big(\mathrm{VIX}_{t+h} - x_t'\beta\big)^2 + \alpha \lVert \beta \rVert_2^2 .$$

Penalty selection is performed on the validation set from a log-grid from $10^{-4}$ to $10^{4}$.

The LSTM network (Hochreiter & Schmidhuber, 1997) ingests the same 21 data points as a sequence. The architecture consists of one layer of LSTM with 32 units and one linear output layer (4,513 parameters). The network is trained on minimising mean square error using the Adam optimisation algorithm (Kingma & Ba, 2015) with a learning rate of $10^{-3}$, mini-batch size of 64, and gradient norm clipping of 1, up to a maximum of 300 epochs. Training is stopped early if the validation loss has not improved after 25 epochs, and the ⟦-optimal weights-⟧⟦+weights from the best epoch+⟧ are retained. This network architecture is intentionally small and fixed to ensure that the model remains unchanged as the information set varies.

## 4.2 GARCH-based volatility information

Let $r_t = \mu + \varepsilon_t$ with $\varepsilon_t = \sigma_t z_t$, where $z_t$ follows a standardised Student-t distribution. The three variance models are

$$\text{GARCH(1,1):}\quad \sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \beta\,\sigma_{t-1}^2,$$

$$\text{GJR-GARCH:}\quad \sigma_t^2 = \omega + \alpha\,\varepsilon_{t-1}^2 + \gamma\,\varepsilon_{t-1}^2\,\mathbb{1}(\varepsilon_{t-1}<0) + \beta\,\sigma_{t-1}^2,$$

$$\text{EGARCH:}\quad \ln\sigma_t^2 = \omega + \alpha\big(|z_{t-1}| - \mathrm{E}|z_{t-1}|\big) + \gamma\,z_{t-1} + \beta\,\ln\sigma_{t-1}^2 .$$

In the symmetric model a shock affects next-day variance only through its square, so a gain of 5% and a loss of 5% have the same effect. In the GJR-GARCH model (Glosten et al., 1993) a positive $\gamma$ makes negative shocks raise variance by more. In the EGARCH model (Nelson, 1991) a negative $\gamma$ has the same effect and, because the model is written in logarithms, a large positive return can lower volatility.

From each model we construct two kinds of measure, both annualised and therefore in the same units as the VIX. The one-day measure is the forecast of next-day volatility made at the close of day $t$,

$$G_t = \sqrt{252}\;\hat\sigma_{t+1|t}.$$

The horizon-matched measure averages the expected variance over the next $h$ days,

$$\mathrm{GARCHVOL}_{t,h} = \sqrt{\frac{252}{h}\sum_{k=1}^{h}\mathrm{E}_t\big[\sigma_{t+k}^2\big]},$$

with $h = 22$ corresponding most closely to the 30 calendar days spanned by the VIX. For GARCH(1,1) and GJR-GARCH the multi-step expectations follow from the standard variance recursions. For EGARCH with Student-t innovations they have no closed form, and we compute them by averaging over the standardised residuals of the same fit. For $h = 1$ the GARCH input is $G_t$; for longer horizons it is the measure matched to the forecast horizon.

