---
date:
    created: 2026-12-18
authors: [xy]
categories: [TIL]
tags: [ALM, interest rates, term structure, stochastic processes]
slug: from-market-curves-to-short-rate-models
---

# Interest rate analytics — From market curves to short-rate models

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


**A short-rate model is a choice of two functions:** a drift $\mu(t, r_t)$ and a volatility $\sigma(t, r_t)$, from which the curve follows by no-arbitrage. The family of models is the set of choices, and the differences between models are the differences between the choices.

The two previous notes treated the curve as a static object: quotes in, discount factors out. This note is the next step in the interest rate analytics series — what happens when the short rate itself is a stochastic process.

The common starting point is the short rate $r_t$, the instantaneous rate for borrowing over an infinitesimal period $[t, t+dt]$:

$$
dr_t = \mu(t, r_t)\,dt + \sigma(t, r_t)\,dW_t
$$

where $W_t$ is a Brownian motion under a chosen measure. Every one-factor model in this note is a choice of $(\mu, \sigma)$; models with more than one Brownian motion are multi-factor. A choice of $(\mu, \sigma)$ fixes the dynamics, and the model's discount curve today is the risk-neutral expectation of the money-market account,

$$
D(0,T) = \mathbb{E}^{\mathbb{Q}}\!\left[\exp\left(-\int_0^T r_s\,ds\right)\right].
$$

For the model to be usable it must be arbitrage-free, and in practice it must also reprice the instruments we observe today. Two points matter throughout:

- **The pricing measure** $\mathbb{Q}$ is the measure under which the discounted price of every traded asset is a martingale. The same SDE with a different drift describes the real-world (physical) dynamics; market prices inform $\mathbb{Q}$, not $\mathbb{P}$.
- **The initial curve is an input, not an output.** A model whose parameters are constants (Vasicek, CIR) produces one particular curve and will generally not match today's curve. The time-dependent drift $\theta(t)$ is how a model is made to agree with the market at $t=0$.

## The family at a glance

Every model below is one choice of $(\mu, \sigma)$ in the template above; the parameter vector is written $\theta$ in the calibration note.

| Model | Drift $\mu(t, r_t)$ | Volatility $\sigma(t, r_t)$ | Fits initial curve | Key property |
|---|---|---|---|---|
| Vasicek | $a(b - r_t)$ | $\sigma$ | No | Gaussian; closed form; can go negative |
| Hull–White | $\theta(t) - a\,r_t$ | $\sigma$ | Yes | Gaussian; closed form; can go negative |
| CIR | $a(b - r_t)$ | $\sigma\sqrt{r_t}$ | No | Non-negative under Feller condition; affine; closed form |
| HJM | determined by no-arbitrage | $\sigma(t,T)$ | Input | Curve-wide; drift fixed by volatility |
| Jump–diffusion OU | $a(b - r_t) + J_t\,dN_t$ | $\sigma$ + jump | No | Adds jumps to Vasicek |

## 1. Vasicek one factor

$$
dr_t = a(b - r_t)\,dt + \sigma\,dW_t
$$

This is an Ornstein–Uhlenbeck process with mean-reversion speed $a$ and long-run mean $b$. Its explicit solution is

$$
r_t = b + (r_0 - b)e^{-at} + \sigma \int_0^t e^{-a(t-s)}\,dW_s,
$$

so $r_t$ is Gaussian with mean $b + (r_0 - b)e^{-at}$ and variance $\sigma^2(1 - e^{-2at})/(2a)$. Two consequences: the short rate can become negative, and because $r_t$ is Gaussian the time integral $\int_0^T r_s\,ds$ is Gaussian as well, which yields the closed-form bond price

$$
P(0,T) = \exp\bigl(A(T) - B(T)\,r_0\bigr),
$$

with $B(T) = (1 - e^{-aT})/a$ and $A(T)$ a deterministic function of the parameters. The affine form in $r_0$ is what "affine term-structure model" means.

## 2. Hull–White

$$
dr_t = \bigl[\theta(t) - a(t)\,r_t\bigr]\,dt + \sigma(t)\,dW_t
$$

The one-factor template allows for time dependence in any of the coefficients. The naming convention:

- only $\theta$ depends on time — **Hull–White model**;
- both $\theta$ and $a$ depend on time — **extended Vasicek model**.

The point of Hull–White is that the $\theta(t)$ drift can be chosen so the model reprices today's curve exactly. The standard result is that $\theta(t)$ is determined by the initial instantaneous forward curve $f(0,t)$ and the other parameters:

$$
\theta(t) = \frac{\partial f(0,t)}{\partial t} + a(t) f(0,t) + \int_0^t \sigma(t,s)^2\, e^{-2\int_s^t a(u)\,du}\,ds .
$$

In the constant-parameter case this collapses to $\theta(t) = \frac{\partial f(0,t)}{\partial t} + a f(0,t) + \frac{\sigma^2}{2a}\left(1 - e^{-2at}\right)$. Because the process is still Gaussian, bond prices again have an affine closed form, and the model is well suited to pricing vanilla options on bonds and similar linear structures.

## 3. Cox–Ingersoll–Ross

$$
dr_t = a(b - r_t)\,dt + \sigma\sqrt{r_t}\,dW_t
$$

The CIR model describes the instantaneous interest rate with a Feller square-root process. The square-root volatility keeps rates non-negative when $2ab \ge \sigma^2$ (the Feller condition). The price of a zero-coupon bond is again affine, $P(0,T) = A(T)e^{-B(T)r_0}$, with

$$
B(T) = \frac{2(e^{\gamma T} - 1)}{(\gamma + a)(e^{\gamma T} - 1) + 2\gamma}, \qquad \gamma = \sqrt{a^2 + 2\sigma^2}.
$$

The cost of the square root is mathematical: the distribution of $r_t$ is non-central chi-squared rather than Gaussian, so the model is less tractable than Vasicek, and calibration is correspondingly harder.

### Affine models in one line

Vasicek, Hull–White and CIR share the affine structure: when the drift and the variance of $r_t$ are affine in $r_t$, bond prices take the form $P(t,T) = \exp(A(t,T) - B(t,T) r_t)$. The difference between the three is which parameters are allowed to vary and whether $\sigma\sqrt{r_t}$ is used to enforce non-negativity. In practice the choice is a trade-off between tractability (Gaussian, closed forms) and realism (non-negativity, richer shapes).

## 4. HJM: forward-curve models

Heath–Jarrow–Morton shifts the state variable from the short rate to the whole forward curve $f(t,T)$. Under the risk-neutral measure the forward curve satisfies

$$
df(t,T) = \sigma(t,T)\left(\int_t^T \sigma(t,s)\,ds\right)dt + \sigma(t,T)\,dW_t
$$

so the drift is dictated by the volatility — no-arbitrage by construction. Short-rate models are special cases obtained by restricting the volatility structure: the drift is whatever makes the forward curve consistent with the short-rate dynamics.

## 5. Jump–diffusion OU

Extend the Vasicek dynamics with a jump term (a compound Poisson component),

$$
dr_t = a(b - r_t)\,dt + \sigma\,dW_t + J_t\,dN_t,
$$

where $N_t$ is a Poisson process and $J_t$ is the jump size. What this buys: the model can produce abrupt moves in rates, which matters when pricing options on rates (the implied volatility smile) and when measuring tail risk in scenarios such as policy announcements. The cost is that an extra layer of calibration is needed — the jump intensity and jump-size distribution — and the closed-form solutions of the pure diffusion models no longer apply.

## 6. Implied volatility modelling

Cap and swaption prices are quoted in terms of implied volatility: the volatility of a reference model (typically Black for caps/floors, or a Gaussian/LMM model for swaptions) that reproduces the observed price. The shape of the implied volatility surface over strikes and maturities is the main input into calibration:

- Gaussian short-rate models (Vasicek, Hull–White) produce a flat-ish smile, so they are used mainly for curve-fitting and linear pricing;
- square-root, stochastic-volatility or jump models produce a richer smile and are calibrated to swaption quotes;
- the calibration target is a set of chosen instruments (caps/floors, swaptions, co-terminal or co-initial swaps), and the quality of the fit is measured against their bid–ask.

## Quality checks

- Reprice the initial curve: a calibrated model must match today's discount factors (Hull–White and HJM by construction, Vasicek and CIR only approximately).
- Check admissibility: non-negativity (Feller condition for CIR), non-explosion, and no-arbitrage across tenors.
- Check stability and sensitivity: small parameter changes should not produce large repricing errors; sensitivities to the initial curve and to $\sigma$ feed hedging.
- Check the implied volatility fit against bid–ask spreads for the calibration instruments.

**Memory rule:** short-rate models are a choice of $(\mu, \sigma)$ in one SDE template; Vasicek–Hull–White–CIR are the affine cases, HJM moves the unknown to the whole forward curve, and $\theta(t)$ is how any of them is fitted to today's curve.

## References

- Lecture notes by Lalley: <https://galton.uchicago.edu/~lalley/Courses/390/Lecture1.pdf>
- Brigo & Mercurio, *Interest Rate Models — Theory and Practice*, for the derivations of the affine bond-price formulas above.
