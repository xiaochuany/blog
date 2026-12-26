---
date:
    created: 2026-12-18
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: risk-neutral-dynamics
---

# Interest rate analytics — Risk-neutral dynamics

<!-- more -->

--8<-- "snippets/interest-rate-analytics-series.md"


**A stochastic interest rate model specifies a probability law for the evolution of interest rates.** [Note 2](2026-12-18-alm-quotes-to-curves.md) constructs today's curves from market quotes. Here we introduce risk-neutral dynamics to value instruments whose payoffs depend on future rates.

**Prerequisites and assumptions.** We assume familiarity with Brownian motion, Itô calculus, conditional expectations, martingales and elementary ODEs. We take for granted the existence of a risk-neutral measure under which traded asset prices, expressed in units of the money-market account, are martingales (for assets without intermediate payouts). We work in a frictionless, single-curve setting and assume sufficient regularity and integrability throughout, including for the interchange of stochastic and ordinary integration.

## 1. Choice of modelling object

In a single-curve setting with sufficiently regular maturity curves, discount factors $D(t,T)$, continuously compounded zero rates $R(t,T)$ and instantaneous forward rates $f(t,T)$ are equivalent representations of the same term structure:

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
| Market models | Finite-tenor forward rates or forward swap rates |

Market models take their name from directly modelling rates used in market contracts, such as forward IBOR rates in caplets and forward swap rates in swaptions.

## 2. Stochastic valuation

**Money-market account.** In a frictionless market, an investment in a zero-coupon bond from $s$ to $s+h$ earns the gross return $1/D(s,s+h)=1+r_s h+o(h)$, by the definition of the short rate. In the limit of continuous reinvestment, wealth satisfies $dB_s=r_sB_s\,ds$. Starting from $B_0=1$ gives

$$
B_t=\exp\left(\int_0^t r_s\,ds\right).
$$

**No-arbitrage valuation.** Let $\mathbb Q$ be a risk-neutral measure associated with the numeraire $B_t$, and $\mathcal F_t$ the information available at time $t$. For a traded claim with a single payoff $H_T$, its value in units of the numeraire is a martingale under $\mathbb Q$ (assuming integrability). Its terminal value in these units is $H_T/B_T$. Therefore

$$
V_t(H_T)=B_t\,\mathbb E^{\mathbb Q}\!\left[\frac{H_T}{B_T}\mid\mathcal F_t\right]
=\mathbb E^{\mathbb Q}\!\left[e^{-\int_t^T r_s\,ds}H_T\mid\mathcal F_t\right].
$$

**Consistency between short-rate and forward-curve dynamics.** For a zero-coupon bond, $H_T=1$ and $V_t(1)=D(t,T)$. Substituting the forward-curve representation from Section 1 yields

$$
\boxed{
e^{-\int_t^T f(t,s)\,ds}
=\mathbb E^{\mathbb Q}\!\left[e^{-\int_t^T r_s\,ds}\mid\mathcal F_t\right].
}
$$

Here $f(t,s)$ is known at time $t$, whereas $r_s=f(s,s)$ is the short rate realized at time $s$. For given risk-neutral short-rate dynamics, this relation determines the entire discount curve.

For a call option with strike $K$ on a zero-coupon bond maturing at $S>T$, the payoff at expiry $T$ is $(D(T,S)-K)^+$. Its value depends on the joint distribution of the future bond price and the realized discount factor up to expiry. Different risk-neutral dynamics consistent with today's curve can therefore produce different option prices.

## 3. Short-rate dynamics

A one-factor diffusion model specifies the drift and volatility of the short rate under $\mathbb Q$:

$$
dr_t=\mu(t,r_t)\,dt+\sigma(t,r_t)\,dW_t^{\mathbb Q}.
$$

For a Markovian one-factor model, the conditional law of future short rates depends on the current short rate, so the discount curve at each date is a function of $r_t$.

| Model | Drift $\mu(t,r)$ | Instantaneous variance $\sigma(t,r)^2$ | Main feature |
|---|---|---|---|
| Vasicek | $k(\theta-r)$ | $\sigma^2$ | Gaussian mean reversion |
| Hull–White | $k(\theta_t-r)$ | $\sigma^2$ | Gaussian; flexible initial curve |
| Cox–Ingersoll–Ross (CIR) | $k(\theta-r)$ | $\sigma^2r$ | Non-negative rates |

In Vasicek and CIR, $k$ controls mean-reversion speed and $\theta$ the long-run mean. Gaussian models allow negative rates. In CIR, square-root volatility preserves non-negativity for admissible parameters; the Feller condition $2k\theta\geq\sigma^2$ ensures that a strictly positive initial rate stays strictly positive.

### Affine term structure

All three models have affine drift and instantaneous variance: $\mu(t,r)=\mu_0(t)+\mu_1(t)r$ and $v(t,r)=\sigma(t,r)^2=v_0(t)+v_1(t)r$, with deterministic coefficients.

Seek a bond price of the form

$$
D(t,T)=\exp\big(A(t,T)-C(t,T)r_t\big),
$$

with deterministic functions $A$ and $C$. The martingale condition from Section 2 requires the drift of $D(t,T)/B_t$ to vanish. Applying Itô's formula and dividing by its current value gives

$$
0=\underbrace{\partial_t A-\mu_0C+\tfrac12v_0C^2}_{\text{constant}}
+\underbrace{\left(-\partial_t C-\mu_1C+\tfrac12v_1C^2-1\right)}_{\text{linear coefficient}}r_t.
$$

Setting both coefficients to zero gives two deterministic ODEs, with terminal conditions $A(T,T)=C(T,T)=0$. Solving them and verifying that the discounted candidate is a true martingale establishes the exponential-affine formula for the bond price through Section 2's valuation relation.

## 4. Consistency with today's curve

With constant parameters, Vasicek and CIR generate particular families of initial curves. Hull–White introduces a time-dependent reversion level $\theta_t$ through the drift $k(\theta_t-r_t)$, providing enough flexibility to reproduce a sufficiently regular initial discount curve exactly.

For Hull–White with constant $k>0$ and $\sigma$, the affine ODEs from Section 3 reduce to $\partial_s C=kC-1$ and $\partial_s A=k\theta_s C-\frac12\sigma^2 C^2$. The first equation, with $C(T,T)=0$, yields $C(s,T)=(1-e^{-k(T-s)})/k$.

Integrating the second ODE with $A(T,T)=0$ and differentiating $-\log D(0,T)$ with respect to maturity gives

$$
f(0,T)=r_0e^{-kT}
+\int_0^T k\theta_s e^{-k(T-s)}\,ds
-\frac{\sigma^2}{2k^2}(1-e^{-kT})^2.
$$

This is an integral equation for the unknown reversion level $\theta_s$. Applying the differential operator $\partial_T+k$ to both sides yields

$$
k\theta_T=
\frac{\partial f(0,T)}{\partial T}
+kf(0,T)
+\frac{\sigma^2}{2k}(1-e^{-2kT}).
$$

For each choice of $k$ and $\sigma$, the reversion level is determined by the initial curve, with $r_0=f(0,0)$. Thus many different dynamics can reproduce the same curve. Option prices provide additional constraints on the remaining parameters.

## 5. Beyond one-factor short-rate models

The choice of state variables and dynamics determines the range of curve movements and rate distributions that a model can represent.

| Extension | What it adds |
|---|---|
| Multi-factor models | More independent sources of uncertainty, allowing richer movements of the yield curve |
| Jump-diffusion models | Discontinuous rate movements, for example around policy announcements |
| Stochastic volatility models | Random volatility, supporting richer option-implied volatility patterns |
| Multi-curve models | Joint dynamics of discounting and index-specific projection curves |

### Forward-curve dynamics

In the **Heath–Jarrow–Morton (HJM) framework**, today's discount curve supplies the initial condition $f(0,T)=-\partial_T\log D(0,T)$. The unknown is the evolving instantaneous forward curve $f(t,\cdot)$. For each fixed maturity $T$, suppose that under $\mathbb Q$,

$$
df(t,T)=\alpha(t,T)\,dt+\sigma(t,T)\,dW_t^{\mathbb Q},\qquad 0\le t\le T.
$$

In this one-factor model, the same Brownian motion drives all maturities. We specify the volatility $\sigma(t,T)$, either as a deterministic function or as a rule that can depend on the evolving curve. What drift $\alpha$ is consistent with no-arbitrage?

**Drift restriction.** As in Section 3, the discounted bond price must have zero drift. In $\log D(t,T)=-\int_t^T f(t,u)\,du$, the moving lower limit contributes $f(t,t)\,dt=r_t\,dt$, which cancels $d\log B_t$. Under sufficient regularity to integrate the dynamics across maturities, Itô's formula for $D(t,T)/B_t$ therefore gives

$$
0=-\int_t^T\alpha(t,u)\,du
+\frac12\left(\int_t^T \sigma(t,u)\,du\right)^2.
$$

Differentiating with respect to $T$ determines the drift for every maturity.

$$
\boxed{\alpha(t,T)=\sigma(t,T)\int_t^T\sigma(t,u)\,du.}
$$

**Hull–White as a special case.** Starting from the Hull–White SDE for $r_t$, we derive the SDE for $f(t,T)$ at fixed maturity $T$ to identify its diffusion coefficient $\sigma(t,T)$. From Section 3, $f(t,T)=-\partial_T A(t,T)+\partial_T C(t,T)\,r_t$. Only $r_t$ contributes to the diffusion term. Using $C$ from Section 4 gives

$$
\sigma(t,T)=\sigma\,\partial_T C(t,T)=\sigma e^{-k(T-t)}.
$$

With the same initial curve, this volatility and the HJM drift restriction reproduce the Hull–White forward-rate dynamics.

[Note 4](2026-12-18-alm-model-calibration.md) develops the inverse problem of calibrating risk-neutral dynamics to market quotes, including caps, floors and swaptions. [Note 5](2026-12-19-alm-real-world-rate-dynamics.md) studies future curve distributions under the real-world measure $\mathbb P$.

## References

- Brigo & Mercurio, [*Interest Rate Models — Theory and Practice*](https://doi.org/10.1007/978-3-540-34604-3).
