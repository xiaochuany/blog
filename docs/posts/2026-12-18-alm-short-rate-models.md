---
date:
    created: 2026-12-18
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: from-market-curves-to-short-rate-models
---

# Interest rate analytics — From market curves to short-rate models

<!-- more -->

--8<-- "snippets/interest-rate-analytics-series.md"


**A stochastic interest rate model specifies a probability law for the evolution of interest rates.** [Note 2](2026-12-18-alm-quotes-to-curves.md) constructs today's curves from market quotes. Here we introduce risk-neutral dynamics to value instruments whose payoffs depend on future rates.

## 1. Choice of modelling object

In a single-curve setting, discount factors $D(t,T)$, continuously compounded zero rates $R(t,T)$ and instantaneous forward rates $f(t,T)$ are equivalent representations of the same term structure:

$$
D(t,T)=e^{-(T-t)R(t,T)}
=e^{-\int_t^T f(t,u)\,du}.
$$

The short rate is the instantaneous boundary of the forward curve, $r_t=f(t,t)$. It is a scalar, whereas $f(t,\cdot)$ represents an entire curve.

The discrete-tenor simple forward rate introduced in Note 2 follows from the same discount curve: $1+\delta F(t;T_1,T_2)=D(t,T_1)/D(t,T_2)$, where $\delta$ is the accrual fraction. In a multi-curve setting, index-specific forward rates come from their respective projection curves.

These quantities suggest different choices of modelling object:

| Model family | Quantity modelled directly |
|---|---|
| Short-rate models | Short rate $r_t$ |
| HJM framework | Instantaneous forward curve $f(t,T)$ |
| Market models | Discrete-tenor forward rates $F(t;T_1,T_2)$ |

## 2. Stochastic valuation

Let $r_t$ be the instantaneous short rate under the relevant discounting convention. The model values a cash flow $X_T$ payable at time $T$ by

$$
V_t(X_T)=\mathbb E^{\mathbb Q}\!\left[
    e^{-\int_t^T r_s\,ds}X_T\mid\mathcal F_t
\right],
$$

where $\mathcal F_t$ represents the information available at time $t$ and $\mathbb Q$ is the risk-neutral measure associated with the money-market account. Under this measure, traded asset prices (including reinvested cash flows) expressed in units of that account are martingales, under the usual integrability conditions.

Taking $X_T=1$ gives the discount factor $D(t,T)$. A stochastic model is consistent with today's discount curve when these model-implied discount factors reproduce the market curve at $t=0$.

For a call option on a zero-coupon bond maturing at $S>T$, the payoff at expiry $T$ is $(D(T,S)-K)^+$, where $K$ is the strike. Valuation now depends on the joint distribution of the future bond price and the realized stochastic discount factor up to expiry. Different risk-neutral dynamics consistent with today's curve can therefore produce different option prices.

## 3. Short-rate dynamics

A one-factor diffusion model specifies the drift and volatility of the short rate under $\mathbb Q$:

$$
dr_t=\mu(t,r_t)\,dt+\sigma(t,r_t)\,dW_t^{\mathbb Q}.
$$

Given the initial state $r_0$ and suitable coefficients, a Markovian one-factor model determines the law of future short rates. The valuation formula then determines the entire discount curve at each future date as a function of the prevailing short rate.

| Model | Drift $\mu(t,r)$ | Volatility $\sigma(t,r)$ | Main feature |
|---|---|---|---|
| Vasicek | $a(b-r)$ | $\sigma$ | Gaussian mean reversion |
| Hull–White | $\theta(t)-ar$ | $\sigma$ | Gaussian; flexible initial curve |
| Cox–Ingersoll–Ross (CIR) | $a(b-r)$ | $\sigma\sqrt r$ | Non-negative rates |

In Vasicek and CIR, $a$ controls mean-reversion speed and $b$ the long-run mean. Gaussian models allow negative rates. In CIR, square-root volatility preserves non-negativity for admissible parameters; the Feller condition $2ab\geq\sigma^2$ ensures that a strictly positive initial rate stays strictly positive.

These three models belong to the affine term-structure family: bond prices are exponential-affine in the current short rate,

$$
D(t,T)=\exp\big(A(t,T)-B(t,T)r_t\big),
$$

with deterministic functions $A$ and $B$ determined by the model parameters. This structure makes curve valuation and many derivative pricing problems analytically tractable.

## 4. Consistency with today's curve

With constant parameters, Vasicek and CIR generate particular families of initial curves. Hull–White introduces a time-dependent drift coefficient $\theta(t)$, providing enough flexibility to reproduce a sufficiently regular initial discount curve exactly.

For constant $a>0$ and $\sigma$, the drift coefficient required to reproduce today's instantaneous forward curve $f(0,T)$ is

$$
\theta(t)=
\frac{\partial f(0,t)}{\partial t}
+af(0,t)
+\frac{\sigma^2}{2a}(1-e^{-2at}).
$$

For each choice of $a$ and $\sigma$, the drift coefficient is determined by the initial curve, with $r_0=f(0,0)$. Thus many different dynamics can reproduce the same curve. Option prices provide additional constraints on the remaining parameters.

## 5. Beyond one-factor short-rate models

The choice of state variables and dynamics determines the range of curve movements and rate distributions that a model can represent.

| Extension | What it adds |
|---|---|
| Multi-factor models | More independent sources of uncertainty, allowing richer movements of the yield curve |
| Jump-diffusion models | Discontinuous rate movements, for example around policy announcements |
| Stochastic volatility models | Random volatility, supporting richer option-implied volatility patterns |
| Multi-curve models | Joint dynamics of discounting and index-specific projection curves |

The **Heath–Jarrow–Morton (HJM) framework** takes the entire instantaneous forward curve $f(t,T)$ as the state. In its one-factor diffusion form under $\mathbb Q$,

$$
df(t,T)=s(t,T)\left(\int_t^T s(t,u)\,du\right)dt
+s(t,T)\,dW_t^{\mathbb Q}.
$$

The initial curve is given, and no-arbitrage determines the drift from the chosen volatility structure $s(t,T)$. Short-rate models induce particular forward-curve dynamics within this framework.

## Quality checks

- Reproduce today's discount curve and check arbitrage consistency.
- Check the admissibility and economic behaviour of the rate dynamics.
- Assess whether the model can represent the curve movements and rate distributions relevant to the instruments being valued.

[Note 4](2026-12-18-alm-model-calibration.md) develops the inverse problem of calibrating risk-neutral dynamics to market quotes, including caps, floors and swaptions. [Note 5](2026-12-19-alm-real-world-rate-dynamics.md) studies future curve distributions under the real-world measure $\mathbb P$.

## References

- Brigo & Mercurio, [*Interest Rate Models — Theory and Practice*](https://doi.org/10.1007/978-3-540-34604-3).
