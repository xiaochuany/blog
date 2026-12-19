---
date:
    created: 2026-12-19
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: companion-datasets-and-demos
---

# Interest rate analytics — Companion datasets and demos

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

**Objective:** a reusable data catalogue for the [Interest Rate Analytics series](https://xiaochuany.github.io/blog/2026/12/19/the-interest-rate-ecosystem/). Each demo should start from an identifiable data object and show the transformation from data to financial or mathematical insight. Use only data whose published terms permit public educational display, including monetized videos, subject to the attribution and reuse conditions below. Generate and explicitly label synthetic teaching data where observed market quotes lack confirmed reuse rights.

## Note 0 — The big picture

**USD: policy, overnight funding and Treasury yields.** Download daily data directly from the original providers: [IORB — Federal Reserve Board Policy Rates](https://www.federalreserve.gov/datadownload/Choose.aspx?rel=PRates) (daily CSV, all observations), [EFFR and SOFR — New York Fed reference rates](https://www.newyorkfed.org/markets/reference-rates), and [10-year Treasury constant-maturity yield — Board H.15](https://www.federalreserve.gov/datadownload/Choose.aspx?rel=H15). Start in August 2021 for the common IORB-era sample; add older SOFR and EFFR history separately. Board data are public domain under its [copyright policy](https://www.federalreserve.gov/disclaimer.htm); cite the Board.

**EUR: the ECB interest rate corridor.** [Deposit facility rate](https://data.ecb.europa.eu/data/datasets/FM/FM.D.U2.EUR.4F.KR.DFR.LEV), [marginal lending facility rate](https://data.ecb.europa.eu/data/datasets/FM/FM.D.U2.EUR.4F.KR.MLFR.LEV), [€STR](https://data.ecb.europa.eu/data/datasets/EST/EST.B.EU000A2X2A25.WT). Use the rates from October 2019 onward when comparing realized €STR to the policy corridor. ECB statistics are reusable under the [ESCB reuse policy](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html) and [ECB copyright terms](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html); credit the ECB and label any transformations.

**Extension:** [New York Fed markets data APIs](https://markets.newyorkfed.org/static/docs/markets-api.html) provide benchmark rates and associated published volume and distribution statistics. These are aggregate statistics, not raw transaction-level records. Reuse is permitted under the [New York Fed Terms of Use](https://www.newyorkfed.org/privacy/termsofuse.html), subject to its conditions: include the prescribed reference-rate notice and disclaimer alongside the presentation, retain source identifiers, label modifications, and do not imply endorsement. Copy the full notice from the Reference Rates subsection of the terms before publishing.

**Demo:** plot policy rates as step functions, overlay realized overnight rates, and plot their spreads in basis points. Contrast the near-term anchor with a longer Treasury yield. Zoom into the September 2019 SOFR spike using SOFR and EFFR (before IORB was introduced). Do not impose the policy corridor as a hard bound.

## Note 1 — From contracts to market quotes

**US Treasury auction results:** [Fiscal Data — Treasury Securities Auctions Data](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/). CSV and JSON access; select a bill, a fixed-rate note and a fixed-rate bond. Fields include CUSIP, security type, auction/issue/maturity dates, interest rate, price per amount, auction yield/discount rate and accrued interest. Choose completed auctions with populated values; exclude FRNs and TIPS. The [Fiscal Data licence](https://fiscaldata.treasury.gov/api-documentation/#license-and-authorization) permits copying, adaptation and commercial reuse; credit US Treasury Fiscal Data.

**Demo:** construct coupon schedules and recover a bill discount rate, money-market yield or note YTM from auction prices. Change settlement date or yield interactively to illustrate accrued interest, clean/dirty price and pull to par. These are primary-market auction outcomes, not historical secondary-market quotes. For secondary-market valuation, use a clearly hypothetical price.

## Note 2 — From market quotes to interest-rate curves

**Market instruments (synthetic inputs to calibration):**

- Generate a smooth, hypothetical overnight discount curve using your own assumed level, slope and curvature. Calculate par OIS rates on a fixed tenor grid (e.g. 1M, 3M, 6M, 1Y, 2Y, 5Y, 10Y) from the curve using explicit instrument conventions.

- Optionally simulate futures prices from implied compounded overnight rates using the relevant futures quotation convention (100 minus the rate in percent). State the simplifying assumptions, particularly any treatment of convexity.

- Freeze a dated synthetic quote panel with a known ground-truth curve. Add controlled quote noise or bid–ask ranges for the calibration experiment. Label all inputs **synthetic, not observed market quotes**.

**Published curves (outputs or benchmarks, not raw instrument quotes):**

- [ECB — Euro-area government yield curves](https://data.ecb.europa.eu/methodology/yield-curves): daily spot, instantaneous forward and par curves since September 2004. Use either the AAA-rated or all-issuer curve consistently. The ECB applies a Svensson fit. Use the ECB's own published estimates; cite the ECB and identify calculations separately.

- [Federal Reserve — Nominal yield curve data](https://www.federalreserve.gov/data/nominal-yield-curve.htm): daily estimated US Treasury curve parameters and smoothed yields (CSV). The fitted off-the-run nominal curve is distinct from constant-maturity par yields. Cite the Federal Reserve Board.

**Demo:** bootstrap from synthetic OIS quotes; deliberately add noisy/redundant quotes and compare exact fitting, least squares and smoothing. Compare recovery of the original discount curve with the known ground truth. Reconstruct zero/forward/par rates from a published government curve separately. A fit to already-smoothed rates illustrates representation, not independent construction from bond prices.

## Note 3 — From market curves to short-rate models

**Starting curve:** use the synthetic overnight discount curve calibrated in Note 2. Alternatively, take a single dated ECB or Federal Reserve government zero-rate snapshot and use it explicitly as an illustrative government-curve model input, not as an observed OIS discount curve. Convert zero rates to discount factors using the source compounding convention.

**Demo:** simulate Vasicek and CIR under stipulated Q parameters; compare their model-implied bond prices and curves. Then use Hull–White with the initial discount curve and demonstrate how its time-dependent drift fits today's term structure. Change volatility/mean reversion to show that many dynamics can be consistent with the same initial curve. Parameters in this demo are illustrative until option calibration in Note 4.

## Note 4 — From short-rate models to model calibration

**Synthetic swaption dataset:** use the hypothetical discount curve from Note 2. Choose known Hull–White mean-reversion and volatility parameters, construct a panel of European swaptions across expiries and underlying swap tenors, and generate prices and implied volatilities under consistent exercise, settlement and quotation conventions. Record those assumptions and the random seed if noise is added.

**Optional implementation:** use [QuantLib](https://www.quantlib.org/) to calculate prices and implied volatilities from your own synthetic inputs. Its [BSD-3-Clause licence](https://www.quantlib.org/license.shtml) permits commercial software use; retain required notices if redistributing code. Do not copy third-party market quote panels.

**Demo:** use the synthetic swaption expiries/tenors and prices or vols to calibrate a Hull–White model, report model-versus-synthetic-quote differences, compare price and implied-volatility objectives, and explore sensitivity of the objective to mean reversion and volatility. Test parameter recovery with and without quote noise. This experiment evaluates calibration mechanics, not fit to a live market.

## Note 5 — From historical curves to real-world interest rate dynamics

**Primary dataset:** ECB AAA government spot curves. Daily observations since 6 September 2004; select a fixed tenor grid (e.g. 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 15Y, 20Y, 30Y). Verified example series: [3M](https://data.ecb.europa.eu/data/datasets/YC/YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M), [10Y](https://data.ecb.europa.eu/data/datasets/YC/YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y), [30Y](https://data.ecb.europa.eu/data/datasets/YC/YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_30Y). Find all remaining series in the YC catalogue.

**Alternative:** [Federal Reserve nominal yield curve CSV (USD)](https://www.federalreserve.gov/data/nominal-yield-curve.htm). Use a consistent economic curve identity across the historical sample. A government curve is not an OIS curve.

**Demo:** build a date × maturity matrix; visualize curve evolution, PCA loadings and explained variance. Estimate a VAR or other joint time-series model on past curves only, generate 21-business-day scenarios, and compare predictive coverage with historical simulation. Revalue a hypothetical fixed-income portfolio across scenarios to obtain a P&L distribution.

## Minimal reproducible data workflow

- Federal Reserve Board: download original daily series via the Board's [Data Download Program](https://www.federalreserve.gov/datadownload/) and the nominal yield curve CSV; use New York Fed's reference-rates API for SOFR, EFFR and published statistics, with the required reuse disclaimer. The Board plans to retire DDP in July 2027; use its statistical release XML or another authorized access method once the DDP is retired.

- ECB: use the [SDMX API](https://data.ecb.europa.eu/help/api/data-examples). The endpoint follows `https://data-api.ecb.europa.eu/service/data/{dataset}/{key}?format=csvdata&startPeriod=YYYY-MM-DD`; e.g., for €STR use dataset `EST`, key `B.EU000A2X2A25.WT`.

- Treasury: use Fiscal Data CSV export or its [API documentation](https://fiscaldata.treasury.gov/api-documentation/). Synthetic inputs: store generation parameters, conventions and random seed alongside the generated quotes.

- Store raw downloads separately from normalized tables and record series key / instrument ID, source, licence URL, retrieval and observation dates, currency, unit, quote type and conventions. In Polars, normalize rates from percent to decimal exactly once; align observations by date without inventing market observations on holidays. Save small Parquet extracts for notebooks under the applicable reuse terms.

## Data reuse and attribution

- Credit the original data provider on the chart or table: ECB, Federal Reserve Board, New York Fed or US Treasury Fiscal Data. Include source links in the video description.

- Label calculated or transformed data as own calculations, and synthetic quotes as synthetic.

- For SOFR, EFFR or other New York Fed reference-rate data, retain source identifiers and include the full prescribed notice and disclaimer alongside the data, using the [Reference Rates section of its Terms of Use](https://www.newyorkfed.org/privacy/termsofuse.html).

- Avoid official logos and any implication of endorsement.

