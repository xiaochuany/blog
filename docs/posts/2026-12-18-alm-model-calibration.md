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

--8<-- "snippets/interest-rate-analytics-series.md"


**Today's curves constrain risk-neutral dynamics; option prices provide additional information about the distribution of future rates.** Calibrating these dynamics is an inverse problem, following the framework of [Note 2](2026-12-18-alm-quotes-to-curves.md) and using the stochastic valuation developed in [Note 3](2026-12-18-alm-short-rate-models.md).

## 1. Market observations

| Instrument | Contract | Main quote dimensions |
|---|---|---|
| Cap / floor | Series of options on floating-rate fixings | Maturity, strike, reference index |
| Swaption | Option to enter an interest rate swap | Option expiry, underlying swap tenor, strike |
| Bond option | Option to buy or sell a bond | Option expiry, underlying bond, strike |

Interest rate options are often quoted in implied volatility rather than price, using a specified reference pricing formula (e.g. Black, shifted Black or Bachelier). A collection of quotes across expiries, tenors and strikes describes the market's implied volatility surface.

## 2. Unknown model parameters

A model must reconcile its dynamics with today's curves. In Hull–White, Note 3 derived the drift coefficient $\theta(t)$ from the initial forward curve for any choice of mean-reversion speed $a$ and volatility $\sigma$. The remaining parameter vector is $\eta=(a,\sigma)$; the drift is recalculated whenever these parameters change.

Other model families have different free parameters: for example, HJM requires a specification of the forward-curve volatility structure. Where the model has insufficient flexibility to reproduce the initial curves exactly, curve and option quotes may instead enter a joint fitting problem.

## 3. From model dynamics to market quotations

The model and today's curves determine the value of an option through risk-neutral valuation. To compare it with a market implied volatility quote, express the calculated option price in the same quotation convention.

```mermaid
graph LR
    A["Model parameters"] --> B["Risk-neutral dynamics"]
    B --> C["Option prices"]
    C --> D["Implied volatility quotes"]
```

For example, the calculated normal implied volatility of a swaption is the volatility input to the Bachelier formula that reproduces the model's swaption price, using the same expiry, strike, forward swap rate, annuity and other conventions as the market quote.

The implied volatility is therefore a representation of an instrument price; the short-rate volatility $\sigma$ is a coefficient of the model dynamics.

## 4. Calibration

Once the model quotation $\hat q_i(\eta)$ can be calculated for each observed quote $q_i$, use the calibration framework of Note 2: exact repricing where possible, or weighted fitting when constraints conflict. Price errors and implied-volatility errors generally lead to different objectives; weights can account for bid–ask spreads, liquidity and option price sensitivity to implied volatility (vega).

### Example — Hull–White

Consider two at-the-money-forward European call options on zero-coupon bonds in a single-curve setting. Both options expire at $T=1$ year; their underlying bonds mature at different dates $S>T$.

From the affine bond-pricing formula in Note 3, the forward bond price $D(s,S)/D(s,T)$ has deterministic relative diffusion coefficient $\sigma[C(s,T)-C(s,S)]$ under the $T$-forward measure (using the bond maturing at $T$ as numeraire). Its root mean square over $[0,T]$ is the annualized Black implied volatility:

$$
\hat q(T,S;a,\sigma)=
\sigma\,C(T,S)
\sqrt{\frac{1-e^{-2aT}}{2aT}},
\qquad C(T,S)=\frac{1-e^{-a(S-T)}}{a}.
$$

Suppose we observe the following synthetic quotations:

| Option expiry $T$ | Bond maturity $S$ | Black implied volatility (annualized) |
|---|---|---:|
| 1 year | 2 years | 0.9060% |
| 1 year | 6 years | 3.7459% |

One quote provides a single constraint on $(a,\sigma)$. Taking the longer-maturity quote divided by the shorter-maturity quote eliminates $\sigma$: the ratio is $1+e^{-a}+\cdots+e^{-4a}$ (time measured in years), strictly decreasing in $a>0$. The level then determines $\sigma$. The recovered parameters are approximately $a=0.10$ and $\sigma=0.01$, with $\theta(t)$ determined by today's curve.

This example illustrates **identifiability**: instruments with different rate sensitivities provide independent information. Practical calibration of caps and swaptions uses a broader set of expiries, tenors and strikes. A finite-dimensional model generally cannot match all observed quotes exactly.

## Quality checks

- Reprice the initial curves and option calibration instruments under their correct conventions.
- Check the fit relative to bid–ask spreads, including on liquid instruments outside the calibration set.
- Check the rank and conditioning of the calibration Jacobian and the stability of parameters and hedging sensitivities under quote perturbations.
- Check admissibility and whether the model can represent the option-price patterns relevant to its intended use.

The resulting parameters describe risk-neutral dynamics. [Note 5](2026-12-19-alm-real-world-rate-dynamics.md) considers estimation of real-world dynamics from historical curves.

## References

- Brigo & Mercurio, [*Interest Rate Models — Theory and Practice*](https://doi.org/10.1007/978-3-540-34604-3).
