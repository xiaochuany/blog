---
date:
    created: 2026-12-19
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: the-big-picture
---

# Interest rate analytics — The big picture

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

**Interest rates arise from different institutional arrangements, markets and mathematical transformations.** Before studying valuation or curve construction, it helps to understand where the rates come from and how they enter valuation and risk.

## The four layers

| Layer | Question | Key concepts |
|---|---|---|
| **1. Monetary policy** | What anchors short-term funding costs? | Administered rates, central bank liquidity |
| **2. Financial markets** | How do prices and rates emerge? | Overnight funding, government bonds, derivatives |
| **3. Quantitative representation** | How do we represent market information? | Discount factors, zero rates, forward rates, spreads |
| **4. Valuation and risk** | How do we use this representation? | Valuation, income, risk measurement, hedging |

## 1. Monetary policy

The central bank sets the terms on which eligible banks can place liquidity with it or borrow from it. These administered rates provide an anchor for overnight funding in the market. The central bank also influences the supply of reserves.

For the ECB, the **Deposit Facility Rate (DFR)** and **Marginal Lending Facility rate (MLF)** define an idealized overnight interest rate corridor. Access restrictions, collateral requirements and market frictions mean that market rates need not always lie within it.

## 2. Financial markets

### Overnight funding

Participants negotiate overnight borrowing rates under the influence of policy rates and liquidity conditions. Eligible transactions are aggregated into an overnight near-risk-free reference rate (RFR). For example, €STR measures unsecured bank funding costs, while SOFR measures borrowing secured by US Treasury securities.

**Logic:** policy rates → overnight funding transactions → overnight reference rate.

### Government bonds

Governments issue securities to fund themselves. Investors' bids determine issuance yields and prices; subsequent secondary-market transactions determine market prices. Given the contractual cash flows and quotation convention, a price implies a yield.

**Logic:** government funding needs → security issuance and trading → market prices / yields.

Government bond yields are influenced by the current and expected path of short-term rates, term premia and supply-demand conditions. They are not administered rates or mechanically bounded by the overnight corridor.

### Interest rate derivatives

Market participants trade contracts referencing future rates. For example, an overnight indexed swap (OIS) exchanges fixed interest payments for payments linked to compounded overnight RFR realizations. Supply and demand determine the market par swap rate. Futures provide another source of market information about future overnight rates.

**Logic:** overnight reference rate → reference-rate-linked contracts → market quotes. Expectations and risk premia influence these quotes.

## 3. Quantitative representation

Curve construction is an inverse problem: use observed bond prices, swap rates or futures quotes to calibrate the corresponding term structures. Within a discount curve, discount factors, zero rates and instantaneous forward rates are equivalent representations.

A sovereign curve and an OIS curve have different economic identities and need not coincide. The choice of curve depends on the instrument, currency, reference index and collateral convention.

## 4. Valuation and risk

- **Valuation:** map today's curves and contractual cash flows to present values.
- **Risk measurement:** quantify sensitivities and the uncertainty of future economic value and interest income.
- **Hedging:** select instruments to manage exposures to these risk factors.

Today's curve provides a snapshot for valuation, not a law for its future evolution. To model rate dynamics, distinguish two objectives:

- **Risk-neutral modelling (Q):** specify arbitrage-consistent rate dynamics that fit today's curve and calibrate to traded option prices (e.g. caps and swaptions). The objective is valuation and hedging of rate-dependent payoffs.
- **Real-world modelling (P):** estimate the conditional distribution of future rate curves using historical observations and today's market state. The objective is scenario generation, earnings uncertainty and economic-value risk.

Market-implied forward rates and option-implied distributions need not equal real-world forecasts.

## The logic chain

**Monetary policy → overnight funding → RFR → derivative market quotes → curve calibration → valuation and risk management.**

Government bond issuance and trading form a parallel branch into curve construction. Both branches are linked through market participants' funding and investment decisions.

From today's curves, the modelling paths diverge: curves + option quotes → risk-neutral dynamics → pricing and hedging; curves + historical observations → real-world dynamics → risk scenarios.

## Quality checks

- Reprice the curve-based analytics against today's curve and quotes.
- Check that the curve's economic identity matches the instrument, currency, index and collateral.
- Check that the modelling objective matches the use: pricing and hedging (Q) or scenarios and earnings risk (P).

**Memory rule:** distinguish administered rates, observed market rates and model-implied rates. Policy anchors markets; markets supply observations; quantitative models transform observations into representations for valuation and risk management.

## References

- [ECB — Operational framework](https://www.ecb.europa.eu/ecb-and-you/explainers/html/operational_framework.en.html)
- [ECB — Overview of €STR](https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/euro_short-term_rate/html/eurostr_overview.en.html)
- [New York Fed — SOFR](https://www.newyorkfed.org/markets/reference-rates/sofr)
- [TreasuryDirect — About auctions](https://www.treasurydirect.gov/auctions/)
