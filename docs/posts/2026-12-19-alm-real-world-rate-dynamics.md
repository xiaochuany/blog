---
date:
    created: 2026-12-19
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: real-world-dynamics
---

# Interest rate analytics — Real-world dynamics

<!-- more -->

--8<-- "snippets/interest-rate-analytics-series.md"

**Motivation:** [Note 0 — The big picture](2026-12-19-alm-monetary-policy-analytics.md) distinguishes two modelling branches. Notes 1–4 establish contracts, market quotes and today's curves and develop risk-neutral ($\mathbb Q$) dynamics for pricing. This note takes the other branch: real-world ($\mathbb P$) dynamics for risk management. Today's curve supports today's valuation but does not determine the distribution of future portfolio values and interest income.

**Objective.** Given the information $\mathcal F_t$ available today, estimate the joint distribution of zero rates at horizon $h$ under $\mathbb P$. Write $\psi$ for the model parameters and $\mathbf R_t$ for today's vector of zero rates.

$$
\mathcal L^{\mathbb P}_{\psi}(\mathbf R_{t+h}\mid\mathcal F_t).
$$

The inputs differ from the $\mathbb Q$ branch: a time series of market curves and potentially economic state variables, rather than a cross-section of option prices as calibration targets. The output is a predictive distribution, not an arbitrage-free pricing law.

**Running example:** daily euro-area government zero-coupon yield curves from the [ECB Data Portal](https://data.ecb.europa.eu/methodology/yield-curves), available from September 2004. Select maturities from 3 months to 30 years; predict the joint distribution 21 business days ahead.

## The four decisions

| Decision | Question | Example |
|---|---|---|
| **1. State variables** | What do we model? | Zero-rate levels or changes; PCA factors |
| **2. Dynamics** | How do they evolve jointly? | Historical simulation, VAR, stochastic volatility |
| **3. Estimation** | How do we learn the parameters? | PCA, OLS, MLE |
| **4. Validation** | Is the forecast distribution reliable? | Rolling out-of-sample tests |

## 1. State variables

Following [Note 3](2026-12-18-alm-short-rate-models.md), $R(t,T)$ denotes the continuously compounded zero rate at date $t$ for maturity date $T$. To compare daily curves, hold times to maturity $\tau_1,\ldots,\tau_n$ fixed and let the maturity dates move with $t$.

$$
\mathbf R_t=\big(R(t,t+\tau_1),\ldots,R(t,t+\tau_n)\big)^\top.
$$

Here the rates come from government bonds. The same notation applies to the discount curve in Note 3, although the two curves can differ.

To reduce dimensionality, write the curve as its sample mean plus a factor component and a residual.

$$
\mathbf R_t=\overline{\mathbf R}+L\mathbf X_t+\mathbf e_t.
$$

Estimate the loading matrix $L$ by PCA and retain three factors in $\mathbf X_t$ (often resembling level, slope and curvature). Alternatively, model individual rates or rate changes. Retain or model residuals if omitted variation is material.

## 2. Dynamics

Specify a conditional law for the factors. A baseline joint model is VAR(1):

$$
\mathbf X_{t+1}=\mathbf c+A\mathbf X_t+\boldsymbol{\varepsilon}_{t+1},\qquad \boldsymbol{\varepsilon}_{t+1}\sim\mathcal N(\mathbf 0,\Sigma).
$$

PCA scores are contemporaneously uncorrelated in the estimation sample, not necessarily independent. Off-diagonal entries of $A$ capture cross-lag effects; $\Sigma$ captures innovation dependence. Independent factor models impose additional restrictions.

Simulate the fitted dynamics for 21 business days, then reconstruct each simulated yield curve. Alternatives include mean-reverting processes, time-varying volatility and regime-switching models.

## 3. Estimation

Estimate the PCA loadings using the training sample, then fit $\mathbf c$, $A$ and $\Sigma$ by OLS and residual covariance (or Gaussian MLE). Check whether modelling levels is appropriate; persistent or nonstationary factors may require differences or a different specification.

## 4. Validation

- Walk forward in time, re-estimating only with data available at each forecast date.
- Evaluate marginal quantile coverage, joint dependence and multivariate distributional accuracy (e.g. energy score); account for overlapping forecast horizons.
- Compare against a simple benchmark: apply jointly sampled historical 21-business-day curve changes to today's curve.

## The bridge between $\mathbb P$ and $\mathbb Q$

In a joint diffusion model, the two measures describe the same state variables with different probability laws. For a scalar short rate, suppose the $\mathbb P$ dynamics are

$$
dr_t=\mu^{\mathbb P}(t,r_t)\,dt+\sigma(t,r_t)\,dW_t^{\mathbb P}.
$$

Under a valid equivalent change of measure, define the market price of risk $\lambda$ by

$$
dW_t^{\mathbb Q}=dW_t^{\mathbb P}+\lambda_t\,dt.
$$

Substitution gives the risk-neutral drift, denoted by $\mu$ in Note 3.

$$
\boxed{\mu^{\mathbb Q}(t,r_t)=\mu^{\mathbb P}(t,r_t)-\sigma(t,r_t)\lambda_t.}
$$

The market price of risk $\lambda_t$ is the expected excess return per unit of Brownian risk exposure, since a traded asset without intermediate payouts, with real-world return drift $\mu_S$ and exposure $\sigma_S$ to this factor, satisfies $\mu_S-r_t=\sigma_S\lambda_t$.

The diffusion coefficient is unchanged, while the drift changes. Historical data inform the $\mathbb P$ dynamics; market prices constrain $\mathbb Q$ dynamics. Knowing one law alone generally does not identify the other: a specification of risk premia is also needed. The PCA–VAR example above is a standalone $\mathbb P$ model; it does not have to be embedded in the same model family as the $\mathbb Q$ pricing model.

## From rate scenarios to risk measures

- **Economic value / $\mathbb P$&L:** simulate future curves under $\mathbb P$; at each horizon, revalue the portfolio using the appropriate pricing map ($\mathbb Q$ valuation for derivatives where needed). The resulting distribution supports measures such as VaR and Expected Shortfall.
- **Interest income:** simulate entire rate paths under $\mathbb P$ and combine them with balance-sheet, repricing and behavioural cash-flow assumptions to obtain an earnings distribution.

**Logic:** historical curves + today's state → $\mathbb P$ dynamics → future rate scenarios → portfolio valuation and income → risk distribution. The $\mathbb Q$ and $\mathbb P$ branches meet when a market-consistent pricing model is used within a real-world scenario.

## Quality checks

- Validate walk-forward skill against a simple benchmark.
- Check marginal and joint distributional calibration (quantile coverage, energy score) and account for overlapping horizons.
- Check that the model is used for its purpose: $\mathbb P$ scenarios and risk measures, not $\mathbb Q$ pricing without an explicit risk-premium specification.

**Memory rule:** state variables → dynamics → estimation → validation. Under $\mathbb Q$, model calibration supports market-consistent pricing; under $\mathbb P$, statistical estimation supports forecasting. Both branches start from market curves, but solve different inverse problems.

## References

- [ECB — Yield curves (data and methodology)](https://data.ecb.europa.eu/methodology/yield-curves)
- [MIT OpenCourseWare — Arbitrage-free pricing models (Lecture 1)](https://www.ocw.mit.edu/courses/15-450-analytics-of-finance-fall-2010/219406be97b96bc540e0be6aa778c0b7_MIT15_450F10_lec01.pdf)
