---
date:
    created: 2026-12-18
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: from-market-quotes-to-interest-rate-curves
---

# Interest rate analytics — From market quotes to interest-rate curves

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


**Curve construction is an inverse problem:** identify the market observations and target curves, parametrize the observable quantities, then calibrate. The framework has four decisions.

## The four decisions

| Decision | Question | Examples |
|---|---|---|
| **1. Identification** | What do we observe, and what curve do we want to construct? | Market bond yields or swap rates; Treasury, OIS discounting, index projection curves |
| **2. Parametrization** | How do the unknown parameters generate observable quantities? | Pillars, splines, Nelson–Siegel; instrument pricing equations |
| **3. Objective** | What constitutes a good fit? | Exact repricing, weighted least squares, smoothness |
| **4. Solver** | How do we find the optimal parameters? | Sequential bootstrap, simultaneous root finding, optimization |

## 1. Identification

Market quotes are observed, often as curves indexed by maturity and instrument type. The economic curves to be constructed may be latent: for example, observed swap rates constrain discount and projection curves.

| Curve | Economic role | Illustrative market inputs |
|---|---|---|
| Treasury | Government bond valuation | Treasury bills, notes, bonds |
| OIS | Discounting under matching collateral conventions; overnight-rate projection | Overnight-index swaps, futures (with appropriate adjustment) |
| Term-index projection | Forecast index-specific floating coupons | FRA, futures, IRS, basis swaps |
| Cross-currency discount | Discount cash flows under foreign-currency collateral | FX forwards, cross-currency basis swaps |

Currency, reference index and collateral convention define a curve's economic identity. Curves with different identities need not coincide.

## 2. Parametrization

The model expresses the observable quotes as a function $P(\theta)$ of unknown parameters $\theta$. This can be direct, or indirect through latent curves and instrument pricing: $\theta \to$ curves $\to$ model-implied market quotes.

### Curve parametrization

$$
D(T)=e^{-Tr(T)}=e^{-\int_0^T f(u)\,du},\qquad f(T)=-\frac{d}{dT}\log D(T)
$$

$$
F_D(T_1,T_2)=\frac{D(T_1)/D(T_2)-1}{\delta},\qquad F_Q(T_1,T_2)=\frac{Q(T_1)/Q(T_2)-1}{\delta}
$$

$D$ is a discount curve; $Q$ is a projection pseudo-discount curve. Here $r$ and $f$ use continuous compounding; $F$ uses simple compounding and year fraction $\delta$. Within a given curve, discount factors, spot rates and forwards are equivalent representations. A parametrization specifies the finite parameter vector $\theta$ and how it determines the entire curve, including interpolation and extrapolation where needed.

### Instrument pricing and quotation

Combining the parametrized curves with contract specifications, valuation rules and quotation conventions gives the pricing map $P(\theta)$. This is how the observable quotes are parametrized through latent curves.

$$
\begin{aligned}
P_{\mathrm{bond}}&=\sum_i C_iD_i\\
F_i(Q)&=\frac{Q_{i-1}/Q_i-1}{\delta_i}\\
S(D,Q)&=\frac{\sum_i\delta_iD_iF_i(Q)}{\sum_i\delta_iD_i}
\end{aligned}
$$

For a swap with aligned fixed and floating payment dates and matching year fractions, the contracted fixed rate $K$ is distinct from the market par rate $S$. At inception of a par swap, $K = S$. Under single-curve assumptions ($Q = D$, start at the curve reference date where $D_0 = 1$, and no payment lag), the floating leg telescopes:

$$
S(D,D)=\frac{1-D_n}{\sum_i\delta_iD_i}
$$

FRA and futures quotes constrain future rates; futures may require a convexity adjustment. Bond yield quotes must be converted using the instrument's own pricing convention.

## 3. Objective

$$
\begin{aligned}
\text{Exact:}\quad &\mathcal P(\hat\theta)=q^{\mathrm{mkt}}\\
\text{Fitting:}\quad &\hat\theta=\arg\min_\theta
\bigl\{\|\mathcal P(\theta)-q^{\mathrm{mkt}}\|_W^2+\lambda R(\theta)\bigr\}
\end{aligned}
$$

Exact repricing targets selected liquid instruments. Fitting accommodates redundant or noisy quotes; $W$ defines relative importance, $R$ controls smoothness. Exact repricing attains the global minimum of the unregularized squared-error objective (zero), regardless of the solver.

## 4. Solver

| Calibration target | Sequential | Simultaneous |
|---|---|---|
| Exact | Bootstrap | Multivariate root finding |
| Approximate | Curve-by-curve fitting | Joint least squares |

$$
\begin{cases}
a=f(D),\\
b=g(D,Q)
\end{cases}
\qquad J=\begin{pmatrix}f_D&0\\g_D&g_Q\end{pmatrix}
$$

With independently identifiable blocks and a unique exact solution, sequential and simultaneous methods are equivalent. If curves are mutually dependent or the joint fitting objective couples them, solve together; a sequential fit need not minimize the joint loss.

## Quality checks

- Reprice instruments against market quotes and bid–ask spreads.
- Check smoothness, stability, interpolation/extrapolation and economic consistency.
- Check market-quote sensitivities and hedging behaviour. For an invertible exact pricing Jacobian, $\partial\theta/\partial q = J^{-1}$.

**Memory rule:** identification → parametrization → objective → solver. Parametrization defines the model-implied observations; calibration finds the parameters that best match the market.

## References

- [QuantLib Guide — Curve bootstrapping](https://www.quantlibguide.com/Curve%20bootstrapping.html)
- [OpenGamma Strata — RatesCurveCalibrator](https://strata.opengamma.io/apidocs/com/opengamma/strata/pricer/curve/RatesCurveCalibrator.html)
- [Federal Reserve — Nominal yield curve (Svensson fitting)](https://www.federalreserve.gov/data/nominal-yield-curve.htm)
