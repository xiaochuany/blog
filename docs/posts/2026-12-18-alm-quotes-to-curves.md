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

A floating interest payment references a rate index, such as 3-month EURIBOR, whose future fixing is not yet known. For a given index and tenor, a **projection curve** assigns forward rates to future accrual periods. These are rates used for valuation, not necessarily forecasts of future fixings.

The forward rate $F$ for a period $[T_1,T_2]$ is the fair fixed rate for exchanging its floating interest payment against a fixed interest payment. If both payments occur at $T_2$, a contract receiving floating and paying a fixed rate $K$, with notional $N$ and accrual fraction $\delta$, has value

$$
V=N\delta D(T_2)(F-K).
$$

A quoted par rate $K$ makes $V=0$; therefore $F=K$. Just as a zero-coupon bond price directly constrains a discount factor, a forward rate contract directly constrains a forward rate under these payment conventions.

For example, consider illustrative 3-month EURIBOR rates:

| Accrual period | Rate | Source |
|---|---:|---|
| 0–3 months | 3.00% | Known initial fixing |
| 3–6 months | 3.20% | Forward rate contract quote |
| 6–9 months | 3.40% | Forward rate contract quote |

We assume quarter-year accrual fractions, a known initial fixing and end-of-period settlement for the forward contracts. Actual FRA (forward rate agreement) settlement conventions must be accounted for; futures quotes may also require a convexity adjustment.

The forward rates can be represented by a **pseudo-discount curve** $\widetilde D$. For successive accrual periods with forward rates $F_j$ and fractions $\delta_j$, normalize $\widetilde D(0)=1$ and define

$$
\widetilde D(T_j)=\frac{\widetilde D(T_{j-1})}{1+\delta_jF_j}.
$$

In this example, the corresponding pseudo-discount factors at 3, 6 and 9 months are approximately 0.99256, 0.98468 and 0.97638. Conversely,

$$
F_j=\frac{\widetilde D(T_{j-1})/\widetilde D(T_j)-1}{\delta_j}.
$$

These factors merely encode the index-specific forward rates. Unlike actual discount factors $D(T_j)$, they do not in general represent the present value of a unit future payment.

### Interest rate swaps

A standard interest rate swap exchanges fixed and floating interest payments. The **par swap rate** is the fixed rate that makes the present values of its two legs equal.

For a swap with aligned fixed and floating payment dates $T_1,\ldots,T_m$, matching accrual fractions $\delta_j$ and no payment lag, let $F_j$ be the projected floating rate for the period ending at $T_j$. The par rate is

$$
S=\frac{\sum_{j=1}^{m}\delta_j D(T_j)F_j}
{\sum_{j=1}^{m}\delta_j D(T_j)}.
$$

Under single-curve assumptions, the projected rates are the forward rates implied by the discount curve:

$$
F_j=\frac{D(T_{j-1})/D(T_j)-1}{\delta_j}.
$$

With $T_0=0$ and $D(0)=1$, the numerator telescopes, giving

$$
S=\frac{1-D(T_m)}{\sum_{j=1}^{m}\delta_j D(T_j)}.
$$

In a multi-curve setting, the projected rates $F_j$ come from a separate projection curve for the relevant reference index, represented for example by $\widetilde D$. The swap rate then depends on both the discount curve $D$ and the projection curve. Inverting swap quotations thus constrains a collection of forward rates, rather than a single forward rate.

### The inverse problem

For each instrument, compare its calculated quote with the observed market quote. In the single-curve case, we seek a curve satisfying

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
