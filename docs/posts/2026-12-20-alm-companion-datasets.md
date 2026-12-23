---
date:
    created: 2026-12-20
authors: [xy]
categories: [Data & tools]
tags: [interest rate analytics, ALM, interest rates]
slug: companion-datasets-and-demos
---

# Interest rate analytics — Companion datasets and demos

<!-- more -->

--8<-- "snippets/interest-rate-analytics-series.md"

The examples below use public data for overnight funding, Treasury auctions and historical yield curves. The OIS and swaption quotes are synthetic so we can measure how closely a model recovers the curve or parameters that generated them.

**Reproduce the nine figures below** with [demos.py and us-par.csv](https://github.com/xiaochuany/blog/tree/main/docs/posts/assets/ir-demos) in the same directory. Run `python demos.py` with NumPy, pandas, SciPy and Matplotlib installed. The separate ECB chart has its own daily dataset.

## Note 0 — The big picture

**USD: policy, overnight funding and Treasury yields.** Download daily data directly from the original providers: [IORB — Federal Reserve Board Policy Rates](https://www.federalreserve.gov/datadownload/Choose.aspx?rel=PRates) (daily CSV, all observations), [EFFR and SOFR — New York Fed reference rates](https://www.newyorkfed.org/markets/reference-rates), and [10-year Treasury constant-maturity yield — Board H.15](https://www.federalreserve.gov/datadownload/Choose.aspx?rel=H15). Start in August 2021 for the common IORB-era sample; add older SOFR and EFFR history separately. Board data are public domain under its [copyright policy](https://www.federalreserve.gov/disclaimer.htm); cite the Board.

**EUR: the ECB interest rate corridor.** [Deposit facility rate](https://data.ecb.europa.eu/data/datasets/FM/FM.D.U2.EUR.4F.KR.DFR.LEV), [marginal lending facility rate](https://data.ecb.europa.eu/data/datasets/FM/FM.D.U2.EUR.4F.KR.MLFR.LEV), [€STR](https://data.ecb.europa.eu/data/datasets/EST/EST.B.EU000A2X2A25.WT). Use the rates from October 2019 onward when comparing realized €STR to the policy corridor. ECB statistics are reusable under the [ESCB reuse policy](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html) and [ECB copyright terms](https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html); credit the ECB and label any transformations.

**Extension:** [New York Fed markets data APIs](https://markets.newyorkfed.org/static/docs/markets-api.html) provide benchmark rates and associated published volume and distribution statistics. These are aggregate statistics, not raw transaction-level records. Reuse is permitted under the [New York Fed Terms of Use](https://www.newyorkfed.org/privacy/termsofuse.html), subject to its conditions: include the prescribed reference-rate notice and disclaimer alongside the presentation, retain source identifiers, label modifications, and do not imply endorsement. Copy the full notice from the Reference Rates subsection of the terms before publishing.

### How far apart can two overnight rates move?

![SOFR minus EFFR rose to 295 bp on 17 September 2019. The 10-year Treasury yield moved ahead of IORB in 2022.](assets/ir-demos/funding.svg)

On 17 September 2019, the cost of borrowing overnight against Treasury collateral jumped well above the unsecured federal funds rate. The spread widened from 18 to 295 bp in one trading day. Treasury settlements and corporate tax payments put pressure on cash balances just as dealers needed to finance more securities. See the Federal Reserve Board’s [account of the episode](https://www.federalreserve.gov/econres/notes/feds-notes/what-happened-in-money-markets-in-september-2019-accessible-20200227.htm) and [FOMC staff memo](https://www.federalreserve.gov/monetarypolicy/files/FOMC20191008memo02.pdf#page=4).

The right panel shows a different horizon. The 10-year Treasury yield had already risen before the first IORB increase in March 2022. A long yield reflects expectations of future short rates and a term premium.

### Does the ECB corridor contain €STR?


![ECB policy corridor and €STR, with the spread to the deposit facility rate in basis points](assets/ecb-policy-corridor.svg)

**Observation.** From 1 October 2019 to 18 December 2026, €STR was below the deposit facility rate on all 1,850 observation dates, by 7.5 bp on average. The policy corridor anchors overnight rates without strictly bounding them: some wholesale counterparties do not have direct access to the Eurosystem's facilities ([ECB explanation](https://www.ecb.europa.eu/stats/financial_markets_and_interest_rates/euro_short-term_rate/html/eurostr_qa.en.html)).

[Download the daily dataset (CSV)](assets/ecb-policy-corridor.csv). Source: ECB Data Portal (series linked above) and the [official policy-rate effective dates](https://www.ecb.europa.eu/stats/policy_and_exchange_rates/key_ecb_interest_rates/html/index.en.html), retrieved 21 December 2026. Policy rates are carried forward from their effective dates to €STR trade dates; spreads are own calculations. Rates are in percent per annum, spreads in basis points.

## Note 1 — Contracts, valuation and market quotations

**US Treasury auction results:** [Fiscal Data — Treasury Securities Auctions Data](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/). CSV and JSON access; select a bill, a fixed-rate note and a fixed-rate bond. Fields include CUSIP, security type, auction/issue/maturity dates, interest rate, price per amount, auction yield/discount rate and accrued interest. Choose completed auctions with populated values; exclude FRNs and TIPS. The [Fiscal Data licence](https://fiscaldata.treasury.gov/api-documentation/#license-and-authorization) permits copying, adaptation and commercial reuse; credit US Treasury Fiscal Data.

### What does an auction price tell us?

The [91-day bill](https://www.treasurydirect.gov/instit/annceresult/press/preanre/2025/R_20251201_1.pdf) sold for 99.058403 per 100 of face value. Divide the discount by face value and annualize on a 360-day basis to recover **3.725%**. Divide by the cash invested instead and the rate becomes **3.760%**. Changing the year to 365 days gives the published investment rate of **3.813%**.

For coupon securities, solve for the yield that discounts every semiannual payment back to the issue price.

| Treasury auction | Coupon | Price per 100 | Recovered YTM | Price change at +100 bp |
|---|---:|---:|---:|---:|
| [2-year note](https://www.treasurydirect.gov/instit/annceresult/press/preanre/2025/R_20251222_3.pdf) | 3.375% | 99.762479 | 3.499% | −1.89 |
| [30-year bond](https://www.treasurydirect.gov/instit/annceresult/press/preanre/2025/R_20250807_3.pdf) | 4.750% | 99.005294 | 4.813% | −14.01 |

![The longer bond reacts more to a yield shock. Dirty price builds up between coupons while clean price approaches par.](assets/ir-demos/bonds.svg)

The longer bond has more of its value tied up in distant payments. The same yield shock therefore has a much larger effect on its price. Both shocks and the subsequent settlement path are hypothetical.

[Change the settlement date and yield](assets/ir-demos/settlement.html). Compare 29 and 30 June 2026. The coupon payment resets accrued interest to zero, while the clean price barely moves.

## Note 2 — Curve construction

**Market instruments (synthetic inputs to calibration):**

- Generate a smooth, hypothetical overnight discount curve using your own assumed level, slope and curvature. Calculate par OIS rates on a fixed tenor grid (e.g. 1M, 3M, 6M, 1Y, 2Y, 5Y, 10Y) from the curve using explicit instrument conventions.

- Optionally simulate futures prices from implied compounded overnight rates using the relevant futures quotation convention (100 minus the rate in percent). State the simplifying assumptions, particularly any treatment of convexity.

- Freeze a dated synthetic quote panel with a known ground-truth curve. Add controlled quote noise or bid–ask ranges for the calibration experiment. Label all inputs **synthetic, not observed market quotes**.

**Published curves (outputs or benchmarks, not raw instrument quotes):**

- [ECB — Euro-area government yield curves](https://data.ecb.europa.eu/methodology/yield-curves): daily spot, instantaneous forward and par curves since September 2004. Use either the AAA-rated or all-issuer curve consistently. The ECB applies a Svensson fit. Use the ECB's own published estimates; cite the ECB and identify calculations separately.

- [Federal Reserve — Nominal yield curve data](https://www.federalreserve.gov/data/nominal-yield-curve.htm): daily estimated US Treasury curve parameters and smoothed yields (CSV). The fitted off-the-run nominal curve is distinct from constant-maturity par yields. Cite the Federal Reserve Board.

### Can an exact fit recover the wrong curve?

![Synthetic OIS quotes and zero rates with recovery errors for exact fitting, least squares and smoothing.](assets/ir-demos/ois.svg)

Start with the [synthetic panel](assets/ir-demos/ois.csv) dated 20 December 2026. Assume a single curve, annual fixed payments, a single simple accrual below one year and no payment lag. Bootstrapping the clean par quotes recovers the input discount factors to numerical precision. The same curve gives a three-month rate starting in three months of 2.731%, or **97.269** on a futures price scale if we ignore convexity.

Now add independent Gaussian noise with a standard deviation of 2.5 bp to two copies of each quote. The error below is measured against the **known zero rates**.

| Fit | Zero-rate RMSE |
|---|---:|
| Bootstrap set A exactly | 2.36 bp |
| Least squares on A and B | 1.22 bp |
| Add a curvature penalty | 3.79 bp |

In this draw, combining quotes helps. Penalizing second differences of annual zero rates with a residual multiplier of 1.5 flattens the hump too much. The largest error appears near the two-year point.

### How much curvature comes from interpolation?

![US Treasury par yields, continuous zero yields and six-month forward rates on 29 December 2023.](assets/ir-demos/representations.svg)

Take the [Treasury par curve](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives) on 29 December 2023. Interpolate par yields linearly to semiannual coupon dates, bootstrap discount factors and take log ratios over six-month intervals. The forward curve makes the changes in slope at the input maturities conspicuous. Those kinks depend on our interpolation choice. The Treasury already fitted the starting curve.

## Note 3 — Risk-neutral dynamics

**Starting curve:** use the synthetic overnight discount curve calibrated in Note 2. Alternatively, take a single dated ECB or Federal Reserve government zero-rate snapshot and use it explicitly as an illustrative government-curve model input, not as an observed OIS discount curve. Convert zero rates to discount factors using the source compounding convention.

### Can two models agree on today’s prices and disagree about future rates?

![Vasicek and CIR zero yields alongside the input curve and two Hull–White short-rate distributions under Q.](assets/ir-demos/dynamics.svg)

Start both Vasicek and CIR at 1.9% with mean reversion 0.25 per year and a long-run mean of 3.8%. Their ten-year zero-coupon prices per 100 are **73.72** and **74.36**. The smooth synthetic curve from Note 2 gives **71.59**.

For each Hull–White parameter pair, adjust the deterministic shift to reproduce that entire input curve. Both models now price the ten-year claim at 71.59, yet the slower mean reversion and higher volatility produce a much wider range of future short rates. The shaded bands are risk-neutral percentiles.

![Ten-year simulated short rates under Vasicek and CIR, with negative draws only under Vasicek.](assets/ir-demos/support.svg)

Using exact monthly transitions for 20,000 paths, **1.62%** of Vasicek terminal rates fall below zero. CIR stays nonnegative. The diffusion coefficients are 0.012 for Vasicek and 0.12 times the square root of the short rate for CIR, so the two starting volatilities differ.

## Note 4 — Risk-neutral model calibration

**Synthetic swaption dataset:** use the hypothetical discount curve from Note 2. Choose known Hull–White mean-reversion and volatility parameters, construct a panel of European swaptions across expiries and underlying swap tenors, and generate prices and implied volatilities under consistent exercise, settlement and quotation conventions. Record those assumptions and the random seed if noise is added.

**Optional implementation:** use [QuantLib](https://www.quantlib.org/) to calculate prices and implied volatilities from your own synthetic inputs. Its [BSD-3-Clause licence](https://www.quantlib.org/license.shtml) permits commercial software use; retain required notices if redistributing code. Do not copy third-party market quote panels.

### Which parameter pair best fits the quotes?

Generate 16 synthetic at-the-money European payer swaptions with physical settlement and annual fixed payments. Cross 1, 2, 3 and 5 years for both expiry and swap tenor. With clean normal volatilities the fit recovers the generating parameters. Then add Gaussian noise of 1.5 bp per square root of a year to each volatility (seed 42) and convert back to premiums.

![Noisy normal volatility quotes and fitted lines by swap tenor, with the error profile over mean reversion.](assets/ir-demos/swaptions.svg)

| Objective | Mean reversion per year | Volatility | Premium RMSE (bp of notional) | Normal vol RMSE (bp/√year) |
|---|---:|---:|---:|---:|
| Generating parameters vs noisy quotes | 0.1200 | 1.000% | 1.95 | 1.33 |
| Fit premiums | 0.1245 | 1.015% | 1.90 | 1.54 |
| Fit normal vols | 0.1130 | 0.983% | 2.19 | 1.25 |

A one-basis-point volatility error costs more in premium for a swaption with a larger annuity or longer expiry. That changes the weights in the fit. The right panel refits volatility at each fixed mean reversion. Near the minimum, one parameter can partly offset a change in the other.

[Inspect all quotes and fitted values](assets/ir-demos/swaptions.csv).

## Note 5 — Real-world dynamics

**Primary dataset:** ECB AAA government spot curves. Daily observations since 6 September 2004; select a fixed tenor grid (e.g. 3M, 6M, 1Y, 2Y, 3Y, 5Y, 7Y, 10Y, 15Y, 20Y, 30Y). Verified example series: [3M](https://data.ecb.europa.eu/data/datasets/YC/YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_3M), [10Y](https://data.ecb.europa.eu/data/datasets/YC/YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_10Y), [30Y](https://data.ecb.europa.eu/data/datasets/YC/YC.B.U2.EUR.4F.G_N_A.SV_C_YM.SR_30Y). Find all remaining series in the YC catalogue.

**Alternative:** [Federal Reserve nominal yield curve CSV (USD)](https://www.federalreserve.gov/data/nominal-yield-curve.htm). Use a consistent economic curve identity across the historical sample. A government curve is not an OIS curve.

### How many factors explain daily changes?

For this example, use the [U.S. Treasury archive](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rate-archives). The [daily matrix](assets/ir-demos/us-par.csv) contains 2,501 USD par curves from 2014 through 2023, each with ten maturities from three months to 30 years. Yields are in percent.

![Daily Treasury yields from 2014 to 2023 and PCA loadings estimated on 2014–18 changes.](assets/ir-demos/factors.svg)

On 2014–18 daily changes in basis points, the first three principal components explain **94.7%** of total variance. The first moves maturities mostly together. The second tilts the curve. The third moves the middle against the ends.

### Does a 90% interval cover 90% of outcomes?

At each forecast date, invest 500,000 dollars at par in each of two hypothetical Treasury bonds with two and ten years to maturity. Hold the cash flows and maturities fixed and reprice under each shocked curve using the semiannual bootstrap from Note 2. This isolates the effect of yield changes and excludes carry and roll-down.

![Realized hypothetical portfolio P&L versus two 90% prediction intervals, and the final forecast distributions.](assets/ir-demos/backtest.svg)

Starting at the end of 2018, refit a VAR(1) to daily changes across all ten maturities using only observations available at each forecast date. Simulate 2,000 paths with Gaussian innovations. For comparison, apply every historical 21-trading-day change available at the same date. Use the 5th and 95th percentiles of each P&L distribution.

Across **59 non-overlapping periods**, the VAR covered **48 (81%)** and historical simulation covered **49 (83%)**. Both missed the final gain of about **19,457 dollars**. One extra covered outcome is weak evidence for choosing between models.

[Download the forecast dates, intervals and realized shock P&L](assets/ir-demos/backtest.csv).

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
