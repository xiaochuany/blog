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

--8<-- "snippets/interest-rate-analytics-series.md"


**Curve construction is the inverse of the valuation and quotation mechanism developed in [Note 1](2026-12-18-alm-contracts-to-quotes.md).** Given the relevant curves, we can calculate instrument quotations. The problem is to recover curves that reproduce the quotations observed in the market.

## 1. Observations and unknowns

We know the instruments, their contract specifications and their observed market quotations $q_i$, for $i=1,\ldots,n$.

The unknowns are today's discounting and, where needed, projection curves. At a fixed observation date $t$, write $D(T)$ for the discount factor to a payment $T$ years after $t$. For simplicity we use a common valuation and settlement reference date in the equations below; actual instrument-specific settlement conventions must be accounted for.

| Curve | Economic role | Illustrative market inputs |
|---|---|---|
| Treasury | Government bond valuation | Treasury bills, notes, bonds |
| OIS | Discounting under matching collateral conventions; overnight-rate projection | Overnight-index swaps, futures |
| Term-index projection | Project index-specific floating coupons | FRAs, futures, interest rate swaps, basis swaps |
| Cross-currency discount | Discount cash flows under foreign-currency collateral | FX forwards, cross-currency basis swaps |

These are examples of market inputs, not necessarily one-to-one relationships: several instruments may constrain several curves jointly. Currency, reference index, issuer where relevant, and collateral convention determine a curve's economic identity.

## 2. From curves to calculated quotations

Given a curve, calculate the value of an instrument and express the value under the applicable quotation convention.

### Fixed cash flows

For a fixed-rate bond with contractual cash flows $C_j$ at maturities $T_j$, the dirty price is

$$
V=\sum_j C_jD(T_j).
$$

For a zero-coupon security with a single payment $F$, this reduces to $V=FD(T)$. For example, a payment of 100 in one year quoted at a price of 95 directly determines $D(1)=0.95$.

The calculated quotation, denoted by $\hat q_i(D)$ for instrument $i$, might be a dirty price, a clean price after subtracting accrued interest, or a yield to maturity obtained using the appropriate rate convention.

### Floating cash flows and projection curves

**Forward rates.** A forward rate $F(t;T_1,T_2)$ is the annualized simple interest rate used at time $t$ to project a floating payment accruing from $T_1$ to $T_2$. For a fixed observation date, index and tenor, it is a function of $T_1$: the **projection curve**.

**Direct observation.** A forward rate contract receiving floating and paying fixed interest at rate $K$, both at $T_2$, with notional $N$ and accrual fraction $\delta$, has value

$$
V=N\delta D(T_2)(F-K).
$$

The market-quoted par rate therefore directly determines the forward rate.

Illustrative 3-month EURIBOR rates:

| Accrual period | Rate | Source |
|---|---:|---|
| 0–3 months | 3.00% | Known fixing |
| 3–6 months | 3.20% | Forward contract quote |
| 6–9 months | 3.40% | Forward contract quote |

Each forward contract quote identifies one curve point directly, whereas a coupon bond price combines cash flows at several dates. Interpolation determines the curve between observed points. Actual FRA (forward rate agreement) settlement conventions must be accounted for; futures quotes may require a convexity adjustment.

**Pseudo-discount representation.** Forward rates can equivalently be represented by a pseudo-discount curve:

$$
\frac{\widetilde D(T_{j-1})}{\widetilde D(T_j)}
=1+\delta_jF_j.
$$

Starting with $\widetilde D(0)=1$, the pseudo-discount factors are obtained recursively from consecutive forward rates $F_j$ and accrual fractions $\delta_j$. Their purpose is to encode the index-specific projection curve.

### Interest rate swaps

**The contract.** An interest rate swap exchanges fixed and floating interest payments over successive accrual periods. The par swap rate $S$ is the fixed rate that makes the two legs equal in present value.

For aligned payment dates $T_1,\ldots,T_m$, matching accrual fractions $\delta_j$ and no payment lag, the par rate is a discounted weighted average of the projected forward rates $F_j$:

$$
S=\frac{\sum_{j=1}^{m}\delta_j D(T_j)F_j}
{\sum_{j=1}^{m}\delta_j D(T_j)}.
$$

**From market quotes to forward rates.** A one-year swap exchanging quarterly fixed payments against 3-month EURIBOR involves four successive periods. In the example above, the first three rates are known. Given the discount curve, the observed one-year par swap rate determines the forward rate for months 9–12.

More generally, swap quotes at different maturities supply equations relating multiple forward rates.

**Single- and multi-curve settings.** In a single-curve setting, the discount curve also determines the forward rates, and the numerator telescopes to $D(T_0)-D(T_m)$, where $T_0$ is the swap start date. In a multi-curve setting, the forward rates come from a separate projection curve for the reference index.

### The inverse problem

For each instrument, compare its calculated quote with the observed market quote. Quotes from different instruments may impose conflicting constraints on the same curve, motivating an approximate fit. In the single-curve case, we seek a curve satisfying

$$
\hat q_i(D)\approx q_i,\qquad i=1,\ldots,n.
$$

When multiple curves are needed, the calculated quotes may depend on several curves rather than on $D$ alone. The principle is unchanged.

## 3. Parametrizing the curves

Finitely many quotes cannot in general determine an unrestricted function. We therefore choose a finite-dimensional representation of the unknown curves.

We can specify discount factors or rates at selected maturity pillars with an interpolation rule, use splines, or choose a parametric functional form such as Nelson–Siegel.

The interpolation choice matters: even when two curves agree at the maturity pillars, interpolating $D(T)$, $\log D(T)$ or zero rates generally produces different discount factors and forward rates between them. This can affect the valuation of instruments with off-pillar cash flows.

For example, if discount factors at $p$ pillars are the free parameters, write

$$
\theta=(D(T_1),\ldots,D(T_p)).
$$

Denote the corresponding interpolated curve by $D_\theta$. For a multi-curve problem, $\theta$ includes the parameters of all curves being calibrated.

## 4. Calibration

Once we have a parametrization, the problem becomes finite-dimensional: find the parameters that reconcile calculated and observed quotes.

### Calibration objective

For selected instruments, exact repricing means

$$
\hat q_i(D_{\hat\theta})=q_i,\qquad i=1,\ldots,n.
$$

Alternatively, use an approximate fitting objective:

$$
\hat\theta=\arg\min_\theta
\left\{
\sum_{i=1}^{n} w_i\big[\hat q_i(D_\theta)-q_i\big]^2
+\lambda R(\theta)
\right\}.
$$

The non-negative weights $w_i$ account for differences in quotation units, reliability and liquidity (e.g. bid–ask spreads); $R$ can penalize undesirable curve features such as lack of smoothness, with strength $\lambda\geq0$.

Exact repricing, when attainable, gives the global minimum of the unregularized squared-error objective (zero). Regularization or additional constraints can change the calibration target.

### Identifiability and stability

The number of observations alone does not establish that the parameters are identifiable. The instruments must provide enough independent information about the unknown curves.

Consider the pricing Jacobian

$$
J_{ik}=\frac{\partial\hat q_i(D_\theta)}{\partial\theta_k}.
$$

At a regular solution, full column rank establishes local identifiability. Poor conditioning indicates that small changes in quotes may produce large changes in calibrated parameters.

### Numerical method

The calibration objective and solver are separate choices.

| Calibration target | Sequential method | Simultaneous method |
|---|---|---|
| Exact | Bootstrap | Multivariate root finding |
| Approximate | Curve-by-curve fitting | Joint least squares |

Bootstrapping exploits a triangular dependency: each new quote identifies a new parameter given the previously calibrated ones. The same applies to independently identifiable curve blocks.

If a unique exact solution exists and the system has this triangular structure, sequential and simultaneous methods recover the same solution. If curves are mutually dependent or the joint fitting objective couples them, a sequential fit need not minimize the joint loss; joint calibration may be preferable.

## 5. Example — bootstrapping

Suppose we observe the dirty prices $P_1$ and $P_2$ of two bonds, settling today:

- A zero-coupon bond paying 100 in one year.
- A two-year bond with annual coupon 4 and principal 100 at maturity.

Write $D_1=D(1)$ and $D_2=D(2)$. The pricing equations are

$$
\begin{aligned}
P_1&=100D_1,\\
P_2&=4D_1+104D_2.
\end{aligned}
$$

The unknown discount factors can be recovered sequentially:

$$
D_1=\frac{P_1}{100},\qquad
D_2=\frac{P_2-4D_1}{104}.
$$

For example, with $P_1=95$ and $P_2=98$, the implied pillar discount factors are $D_1=0.95$ and $D_2\approx0.90577$. An interpolation rule is still needed to determine the curve between the pillars.

This is the simplest instance of a bootstrap: the first quote determines the first parameter, and the second quote determines the second. Solving both equations simultaneously would give exactly the same result.

## 6. What today's curves cannot tell us

Today's curves are sufficient valuation inputs for many instruments, including standard swaps with linear stochastic cash flows. A projected forward rate determines the value of a corresponding linear floating payment under the appropriate valuation convention.

Nonlinear payoffs, such as options, depend on additional properties of the future rate distribution. Two stochastic models can be consistent with exactly the same initial curves yet produce different option prices.

Today's curves describe the current market state; they are constraints on a stochastic model, not a law for its evolution. [Note 3](2026-12-18-alm-short-rate-models.md) introduces such dynamics, and [Note 4](2026-12-18-alm-model-calibration.md) uses additional market information to calibrate them.

## Quality checks

- Recalculate instrument quotations under the correct quotation and settlement conventions; compare with market quotes and bid–ask spreads.
- Check identifiability, conditioning, economic consistency, and the effects of interpolation and extrapolation.
- Check market-quote sensitivities and hedging behaviour. For an invertible exact pricing Jacobian, $\partial\hat\theta/\partial q=J^{-1}$.

## References

- [QuantLib Guide — Curve bootstrapping](https://www.quantlibguide.com/Curve%20bootstrapping.html)
- [OpenGamma Strata — RatesCurveCalibrator](https://strata.opengamma.io/apidocs/com/opengamma/strata/pricer/curve/RatesCurveCalibrator.html)
- [Federal Reserve — Nominal yield curve (Svensson fitting)](https://www.federalreserve.gov/data/nominal-yield-curve.htm)
