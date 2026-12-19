---
date:
    created: 2026-12-19
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: from-historical-curves-to-real-world-interest-rate-dynamics
---

# Interest rate analytics — From historical curves to real-world interest rate dynamics

<!-- more -->

!!! abstract "Series"

    | | Note | Main idea |
    |---|---|---|
    | 0 | [The big picture](2026-12-19-alm-monetary-policy-analytics.md) | Where rates come from and how they enter valuation and risk |
    | 1 | [From contracts to market quotes](2026-12-18-alm-contracts-to-quotes.md) | Contract cash flows, valuation, rate conventions, quotation |
    | 2 | [From market quotes to interest-rate curves](2026-12-18-alm-quotes-to-curves.md) | Curve construction as an inverse problem |
    | 3 | [From market curves to short-rate models](2026-12-18-alm-short-rate-models.md) | Vasicek, Hull–White, CIR, HJM |
    | 4 | [From short-rate models to model calibration](2026-12-18-alm-model-calibration.md) | Calibrating the model to option prices |
    | 5 | [From historical curves to real-world interest rate dynamics](2026-12-19-alm-real-world-rate-dynamics.md) | State variables, dynamics, estimation and validation under P |
    | — | [Companion datasets and demos](2026-12-19-alm-companion-datasets.md) | Public data sources and demo ideas for each note |

**Motivation:** [Note 0 — The big picture](https://xiaochuany.github.io/blog/2026/12/19/the-big-picture/) distinguishes two modelling branches. Notes 1–4 establish contracts, market quotes and today's curves and develop risk-neutral (Q) dynamics for pricing. This note takes the other branch: real-world (P) dynamics for risk management. Today's curve supports today's valuation but does not determine the distribution of future portfolio values and interest income.

**Objective:** estimate the conditional joint distribution of future interest rate curves under the real-world measure P, given historical observations and today's market state.

$$
\mathcal L^{\mathbb P}_{\theta}(q_{t+h}\mid\mathcal F_t)
$$

The inputs differ from the Q branch: a time series of market curves and potentially economic state variables, rather than a cross-section of option prices as calibration targets. The output is a predictive distribution, not an arbitrage-free pricing law.

**Running example:** daily euro-area government zero-coupon yield curves from the [ECB Data Portal](https://data.ecb.europa.eu/methodology/yield-curves), available from September 2004. Select maturities from 3 months to 30 years; predict the joint distribution 21 business days ahead.

## The four decisions

| Decision | Question | Example |
|---|---|---|
| **1. State variables** | What do we model? | Zero-rate levels or changes; PCA factors |
| **2. Dynamics** | How do they evolve jointly? | Historical simulation, VAR, stochastic volatility |
| **3. Estimation** | How do we learn the parameters? | PCA, OLS, MLE |
| **4. Validation** | Is the forecast distribution reliable? | Rolling out-of-sample tests |

## 1. State variables

Represent each daily curve by a vector $q_t$ of zero rates at selected maturities. A factor representation reduces dimensionality:

$$
q_t=\mu+B x_t+e_t
$$

For the example, estimate $B$ by PCA and keep three factors (often resembling level, slope and curvature). Alternatively, model individual rates or rate changes. Retain or model residuals if omitted variation is material.

## 2. Dynamics

Specify a conditional law for the factors. A baseline joint model is VAR(1):

$$
x_{t+1}=a+A x_t+\varepsilon_{t+1},\qquad \varepsilon_{t+1}\sim\mathcal N(0,\Sigma)
$$

PCA scores are contemporaneously uncorrelated in the estimation sample, not necessarily independent. Off-diagonal entries of $A$ capture cross-lag effects; $\Sigma$ captures innovation dependence. Independent factor models impose additional restrictions.

Simulate the fitted dynamics for 21 business days, then reconstruct each simulated yield curve. Alternatives include mean-reverting processes, time-varying volatility and regime-switching models.

## 3. Estimation

Estimate the PCA loadings using the training sample, then fit $a$, $A$ and $\Sigma$ by OLS and residual covariance (or Gaussian MLE). Check whether modelling levels is appropriate; persistent or nonstationary factors may require differences or a different specification.

## 4. Validation

- Walk forward in time, re-estimating only with data available at each forecast date.
- Evaluate marginal quantile coverage, joint dependence and multivariate distributional accuracy (e.g. energy score); account for overlapping forecast horizons.
- Compare against a simple benchmark: apply jointly sampled historical 21-business-day curve changes to today's curve.

## The bridge between P and Q

In a joint diffusion model, the two measures describe the same state variables with different probability laws. For a scalar short rate, suppose the P dynamics are

$$
dr_t=\mu_P(t,r_t)\,dt+\sigma(t,r_t)\,dW_t^P.
$$

Under a valid equivalent change of measure, define the market price of risk $\lambda$ by

$$
dW_t^Q=dW_t^P+\lambda_t\,dt.
$$

Then

$$
dr_t=(\mu_P(t,r_t)-\sigma(t,r_t)\lambda_t)\,dt+\sigma(t,r_t)\,dW_t^Q.
$$

The diffusion coefficient is unchanged, while the drift changes. Historical data inform the P dynamics; market prices constrain Q dynamics. Knowing one law alone generally does not identify the other: a specification of risk premia is also needed. The PCA–VAR example above is a standalone P model; it does not have to be embedded in the same model family as the Q pricing model.

## From rate scenarios to risk measures

- **Economic value / P&L:** simulate future curves under P; at each horizon, revalue the portfolio using the appropriate pricing map (Q valuation for derivatives where needed). The resulting distribution supports measures such as VaR and Expected Shortfall.
- **Interest income:** simulate entire rate paths under P and combine them with balance-sheet, repricing and behavioural cash-flow assumptions to obtain an earnings distribution.

**Logic:** historical curves + today's state → P dynamics → future rate scenarios → portfolio valuation and income → risk distribution. The Q and P branches meet when a market-consistent pricing model is used within a real-world scenario.

## Quality checks

- Validate walk-forward skill against a simple benchmark.
- Check marginal and joint distributional calibration (quantile coverage, energy score) and account for overlapping horizons.
- Check that the model is used for its purpose: P scenarios and risk measures, not Q pricing without an explicit risk-premium specification.

**Memory rule:** state variables → dynamics → estimation → validation. Under Q, model calibration supports market-consistent pricing; under P, statistical estimation supports forecasting. Both branches start from market curves, but solve different inverse problems.

## References

- [ECB — Yield curves (data and methodology)](https://data.ecb.europa.eu/methodology/yield-curves)
- [MIT OpenCourseWare — Arbitrage-free pricing models (Lecture 1)](https://www.ocw.mit.edu/courses/15-450-analytics-of-finance-fall-2010/219406be97b96bc540e0be6aa778c0b7_MIT15_450F10_lec01.pdf)
