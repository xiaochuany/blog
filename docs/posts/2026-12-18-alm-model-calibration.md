---
date:
    created: 2026-12-18
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: from-short-rate-models-to-model-calibration
---

# Interest rate analytics — From short-rate models to model calibration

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


**Model calibration is the same inverse problem, now in model space:** identify the market quotes and the model parameters we want, parametrize the model-implied quotes, choose a fit objective, then solve. The framework has four decisions — unchanged from the curve-construction note; only the unknown changes from a curve to a model.

## The four decisions

| Decision | Question | Examples |
|---|---|---|
| **1. Identification** | What do we observe, and which model parameters do we want? | Initial curve or option prices; $\sigma$ in Hull–White, $a,b,\sigma$ in CIR, $\sigma(t,T)$ in HJM |
| **2. Parametrization** | How do the unknown parameters generate observable quantities? | Model pricing formulas for bonds, caps/floors, swaptions; $\theta(t)$ fixed by today's curve |
| **3. Objective** | What constitutes a good fit? | Exact repricing of liquid swaptions; weighted least squares on implied volatilities |
| **4. Solver** | How do we find the optimal parameters? | One-dimensional root finding for $\sigma$; multivariable optimization for $\sigma(t)$ |

## 1. Identification

Calibration is layered. Today's curve is an input, fixed by the curve-construction procedure: it pins the drift parameters, in particular $\theta(t)$ in Hull–White. What remains are the volatility parameters, pinned by instruments whose prices depend on volatility: caps and floors, swaptions, and to a lesser extent bond options.

The same model therefore answers two different questions: "what does today's curve imply about the drift?" (a curve-fitting problem) and "what do option prices imply about volatility?" (a model-calibration problem). They are not the same inverse problem. Formally, the observable quotes are the market vector $q^{\mathrm{mkt}}$ (bond prices and option prices), and the model parameters are the vector $\theta$ once the drift parameters are fixed.

## 2. Parametrization

The unknown parameters are mapped to observable quotes through the model pricing formulas of the short-rate-models note: for Hull–White, caps and floors are closed-form functions of $\theta(t)$ and $\sigma$; for CIR, of $a$, $b$ and $\sigma$; for HJM, of the volatility surface $\sigma(t,T)$.

Concretely, the pricing map $\mathcal{P}(\theta)$ collects the model-implied bond prices and option prices,

$$
\begin{aligned}
\mathcal{P}(\theta)&=\bigl(P^{\mathrm{model}}(0,T;\theta),\;V^{\mathrm{model}}_j(0;\theta)\bigr),\\
P^{\mathrm{model}}(0,T;\theta)&=\mathbb{E}^{\mathbb{Q}}\left[\exp\left(-\int_0^T r_s\,ds\right)\right],\\
V^{\mathrm{model}}_j(0;\theta)&=\mathbb{E}^{\mathbb{Q}}\left[\exp\left(-\int_0^{T_j} r_s\,ds\right)\,\Phi_j(r)\right],
\end{aligned}
$$

where $\Phi_j$ is the option payoff. For Hull–White (with $\theta(t)$ in the SDE notation, distinct from the parameter vector), the time-dependent drift is fixed by today's curve through the forward-rate condition

$$
\theta(t)=\frac{\partial f(0,t)}{\partial t}+a\,f(0,t)+\frac{\sigma^2}{2a}\left(1-e^{-2at}\right),
$$

so the model implied by the curve is fully determined once $\sigma$ is given. The model family matters because it decides what can be matched exactly:

- Hull–White fits the initial curve exactly (through $\theta(t)$) but has a single constant $\sigma$ — it cannot fit a volatility surface;
- Vasicek and CIR have no time-dependent drift, so they cannot fit the initial curve at all unless parameters are time-dependent;
- HJM is general enough to fit both, at the cost of a much larger parameter space.

## 3. Objective

Prices or implied volatilities? Implied volatility is the market convention for caps/floors and swaptions, and it is more stable and more comparable across instruments than raw prices. Writing the market quote vector $q^{\mathrm{mkt}}$ in implied-volatility terms (the vector of market implied vols), the objective is the weighted least squares of the curve-construction note:

$$
\text{Exact:}\quad \mathcal{P}(\hat\theta)=q^{\mathrm{mkt}},\qquad \text{Fitting:}\quad \hat\theta=\arg\min_\theta \bigl\{\|\mathcal{P}(\theta)-q^{\mathrm{mkt}}\|_W^2+\lambda R(\theta)\bigr\},
$$

with $\mathcal{P}(\theta)$ the model-implied quotes and weights $W$ reflecting liquidity and bid–ask spreads. The same formula, in different coordinates: curve construction parametrizes $\mathcal{P}$ directly in curve points, model calibration parametrizes it through the model dynamics.

## 4. Solver

Once the curve is fixed, the remaining calibration is usually low-dimensional: a scalar $\sigma$ for Hull–White, the vector $(a,b,\sigma)$ for CIR. The solver is the one in the curve-construction note: a multivariate root finding for the exact case, least squares for the approximate case. HJM and extended models require bootstrapping or joint optimization over many maturities. Sensitivity of the calibrated parameters to the quotes is the inverse Jacobian $\partial\theta/\partial q^{\mathrm{mkt}}=J^{-1}$ ($J=\partial\mathcal{P}/\partial\theta$ at the solution), as in curve construction; that is what hedging uses.

## Quality checks

- Reprice the instruments used in calibration against their quotes and bid–ask spreads.
- Check the fit on instruments not used in calibration (out-of-sample).
- Check stability: small quote changes should not produce large parameter changes.
- Check economic consistency: non-negative rates where the model requires it (Feller condition for CIR).

**Memory rule:** identification → parametrization → objective → solver, applied to model parameters rather than curve points. Today's curve pins the drift; option prices pin the volatility.

## References

- [QuantLib Guide — Curve bootstrapping](https://www.quantlibguide.com/Curve%20bootstrapping.html)
- [Brigo & Mercurio, Interest Rate Models — Theory and Practice](https://doi.org/10.1007/978-3-540-34604-3)
