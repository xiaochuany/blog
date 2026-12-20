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

    | | Note | Transformation |
    |---|---|---|
    | 0 | [The big picture](2026-12-19-alm-monetary-policy-analytics.md) | Economic mechanisms to financial decisions |
    | 1 | [From contracts to market quotes](2026-12-18-alm-contracts-to-quotes.md) | Contracts ↔ market quotes |
    | 2 | [From market quotes to interest-rate curves](2026-12-18-alm-quotes-to-curves.md) | Market quotes → today's curves |
    | 3 | [From market curves to short-rate models](2026-12-18-alm-short-rate-models.md) | Curves → arbitrage-consistent rate dynamics |
    | 4 | [From short-rate models to model calibration](2026-12-18-alm-model-calibration.md) | Option quotes → calibrated risk-neutral model |
    | 5 | [From historical curves to real-world interest rate dynamics](2026-12-19-alm-real-world-rate-dynamics.md) | Historical curves → estimated real-world dynamics |
    | — | [Companion datasets and demos](2026-12-19-alm-companion-datasets.md) | Public data sources and demo ideas for each note |

**Interest rate analytics connects economic mechanisms to financial decisions.** Markets produce prices and rates; quantitative models turn those observations into representations of today's market and its possible future evolution.

## The overarching framework

```mermaid
graph TD
    E["Economic mechanisms"] --> B["Cash markets"]
    E --> D["Derivative markets"]
    B --> S["Today's discounting and projection curves"]
    D -->|Swaps and futures| S
    D -->|Option prices| Q["Risk-neutral Q dynamics"]
    S -->|Initial curves| Q
    S -->|Current state| P["Real-world P dynamics"]
    H["Historical curves"] -->|Statistical estimation| P
    S -->|Curve-based valuation| A["Valuation, risk and hedging"]
    Q -->|Stochastic pricing| A
    P -->|Risk scenarios| A
```

Today's curves play three roles: valuation inputs for many instruments, initial constraints on risk-neutral models, and a description of the current market state for real-world models. Constructing the curves and modelling their evolution are different inverse problems with different data and objectives.

## 1. Economic origins — where do rates come from?

Central banks set the terms on which eligible banks can deposit or borrow liquidity and influence the supply of reserves. Administered policy rates anchor short-term market funding costs without directly setting all market rates.

For the ECB, the Deposit Facility Rate (DFR) and Marginal Lending Facility rate (MLF) define an idealized overnight corridor. Access restrictions, collateral requirements and market frictions mean that market rates need not always lie within it.

Beyond monetary policy, funding needs, liquidity, supply and demand, and expectations about the future shape market rates.

## 2. Market observations — what can we observe?

| Market | Observable information |
|---|---|
| Overnight funding | Unsecured borrowing rates and repo rates |
| Government bonds | Market prices and quoted yields |
| Interest rate swaps and futures | Par swap rates and futures quotes |
| Interest rate options | Option prices and quoted implied volatilities |

Overnight near-risk-free reference rates (RFRs) summarize eligible funding transactions. For example, €STR measures unsecured bank funding costs, while SOFR measures borrowing secured by US Treasury securities. An overnight indexed swap (OIS) exchanges fixed interest payments for payments linked to compounded overnight RFR realizations.

Government bonds form another source of market information through issuance and secondary-market trading. Their yields are influenced by expected short-term rates, term premia and supply-demand conditions; they are not administered rates or mechanically bounded by the overnight corridor.

Policy rates are administered; traded prices and quotations are market observations; reference rates are published benchmarks derived from eligible transactions. These quantities have meaning only together with the relevant institutional, contractual and quotation conventions. [Note 1](2026-12-18-alm-contracts-to-quotes.md) develops this distinction.

## 3. Static representation — how do we construct today's market state?

At a fixed observation date $t$, today's discount curve is a function of future maturity $T$. The discount factor $D(t,T)$ represents the present value of receiving one unit of currency at $T$ under the relevant discounting convention. Today's projection curves similarly represent reference-index forward rates across maturities.

Curve construction is an inverse problem: infer these term structures from observed instrument prices and quotes.

| Market inputs | Quantitative representation |
|---|---|
| Bond prices | Sovereign curves |
| OIS quotes | OIS curves |
| Index-linked swap and futures quotes | Projection curves |

Discount factors, zero rates and instantaneous forward rates are equivalent representations of a sufficiently regular discount curve, given the appropriate conventions. A sovereign curve and an OIS curve have different economic identities and need not coincide. The choice of curve depends on the instrument, currency, reference index and collateral convention.

[Note 2](2026-12-18-alm-quotes-to-curves.md) treats curve construction as an inverse problem.

## 4. Dynamic representation — how might the market evolve?

Today's curves describe the current market state; they do not specify a probability law for future curves. Standard bonds and linear swaps can generally be valued from the relevant discounting and projection curves, even though floating-rate payments are stochastic. Nonlinear payoffs, such as options, generally require additional information about the distribution of future rates.

| | Risk-neutral dynamics ($Q$) | Real-world dynamics ($P$) |
|---|---|---|
| Objective | Arbitrage-consistent valuation | Estimate future market uncertainty |
| Inputs | Today's curves and traded option quotes | Historical curves and today's market state |
| Output | Calibrated pricing model | Conditional distribution of future curves |

Risk-neutral models specify arbitrage-consistent rate dynamics and are fitted to today's curves and, where relevant, to option prices (e.g. caps and swaptions). [Note 3](2026-12-18-alm-short-rate-models.md) introduces such dynamics and [Note 4](2026-12-18-alm-model-calibration.md) develops their calibration.

Real-world models estimate how curves evolve under the real-world probability measure, using historical observations and modelling assumptions. [Note 5](2026-12-19-alm-real-world-rate-dynamics.md) develops this statistical problem. Market-implied forward rates and option-implied distributions need not equal real-world forecasts.

## 5. Applications — what problem are we solving?

- **Valuation:** use today's curves and, where needed, a risk-neutral model to value contractual cash flows and rate-dependent payoffs.
- **Risk measurement:** quantify sensitivities and the uncertainty of future economic value and interest income.
- **Hedging:** identify exposures and use instruments to manage them.

The two modelling perspectives are complementary. For example, generate future interest rate scenarios under $P$ and revalue the portfolio in each scenario using market-consistent pricing (including a $Q$ model where necessary). This links real-world uncertainty to valuation and risk management.

## Quality checks

- Distinguish administered rates, market observations and model-implied quantities.
- Check that curves match the instrument, currency, index and collateral convention, and reprice the calibration instruments.
- Check that the modelling objective and data match the intended application.

## References

- [ECB — Operational framework](https://www.ecb.europa.eu/ecb-and-you/explainers/html/operational_framework.en.html)
- [ECB — Overview of €STR](https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/euro_short-term_rate/html/eurostr_overview.en.html)
- [New York Fed — SOFR](https://www.newyorkfed.org/markets/reference-rates/sofr)
- [TreasuryDirect — About auctions](https://www.treasurydirect.gov/auctions/)
- [New York Fed — Treasury Term Premia](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs)
