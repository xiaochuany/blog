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

## 1. Stochastic valuation

Consider a single-curve setting. Let $r_t$ be the instantaneous short rate under the relevant discounting convention. The model values a cash flow $X_T$ payable at time $T$ by

$$
V_t(X_T)=\mathbb E^{\mathbb Q}\!\left[
    e^{-\int_t^T r_s\,ds}X_T\mid\mathcal F_t
\right],
$$

where $\mathcal F_t$ represents the information available at time $t$ and $\mathbb Q$ is the risk-neutral measure associated with the money-market account. Under this measure, traded asset prices (including reinvested cash flows) expressed in units of that account are martingales, under the usual integrability conditions.

Taking $X_T=1$ gives the discount factor $D(t,T)$. A stochastic model is consistent with today's discount curve when these model-implied discount factors reproduce the market curve at $t=0$.

For a call option on a zero-coupon bond maturing at $S>T$, the payoff at expiry $T$ is $(D(T,S)-K)^+$, where $K$ is the strike. Valuation now depends on the joint distribution of the future bond price and the realized stochastic discount factor up to expiry. Different risk-neutral dynamics consistent with today's curve can therefore produce different option prices.

## 2. Short-rate dynamics

A one-factor diffusion model specifies the drift and volatility of the short rate under $\mathbb Q$:

$$
dr_t=\mu(t,r_t)\,dt+\sigma(t,r_t)\,dW_t^{\mathbb Q}.
$$

Given the initial state $r_0$ and suitable coefficients, the dynamics determine the law of future short rates and, through the valuation formula above, the discount curve at each future date.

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

## 3. Consistency with today's curve

With constant parameters, Vasicek and CIR generate particular families of initial curves. Hull–White introduces a time-dependent drift coefficient $\theta(t)$, providing enough flexibility to reproduce a sufficiently regular initial discount curve exactly.

For constant $a>0$ and $\sigma$, let $f(0,T)=-\partial_T\log D(0,T)$ be today's instantaneous forward curve. The required drift coefficient is

$$
\theta(t)=
\frac{\partial f(0,t)}{\partial t}
+af(0,t)
+\frac{\sigma^2}{2a}(1-e^{-2at}).
$$

For each choice of $a$ and $\sigma$, the drift coefficient is determined by the initial curve, with $r_0=f(0,0)$. Thus many different dynamics can reproduce the same curve. Option prices provide additional constraints on the remaining parameters.

## 4. Beyond one-factor short-rate models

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

The initial curve is given, and no-arbitrage determines the drift from the chosen volatility structure $s(t,T)$. Short-rate models induce particular forward-curve dynamics within this framework, with $r_t=f(t,t)$.

## Quality checks

- Reproduce today's discount curve and check arbitrage consistency.
- Check the admissibility and economic behaviour of the rate dynamics.
- Assess whether the model can represent the curve movements and rate distributions relevant to the instruments being valued.

[Note 4](2026-12-18-alm-model-calibration.md) develops the inverse problem of calibrating risk-neutral dynamics to market quotes, including caps, floors and swaptions. [Note 5](2026-12-19-alm-real-world-rate-dynamics.md) studies future curve distributions under the real-world measure $\mathbb P$.

## References

- Brigo & Mercurio, [*Interest Rate Models — Theory and Practice*](https://doi.org/10.1007/978-3-540-34604-3).
