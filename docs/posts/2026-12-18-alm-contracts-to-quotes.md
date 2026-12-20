---
date:
    created: 2026-12-18
authors: [xy]
categories: [Quant methods]
tags: [interest rate analytics, ALM, interest rates]
slug: from-contracts-to-market-quotes
---

# Interest rate analytics — From contracts to market quotes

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


**A financial instrument can be understood through four layers:** contract, valuation, rate convention and market quotation. US Treasuries are the running example.

## The four buckets

| Bucket | Question | Key concepts |
|---|---|---|
| **1. Contract** | What cash flows are specified? | Notional, coupon, reference index, payment dates |
| **2. Valuation** | What are those cash flows worth? | Discount factors, present value, clean and dirty prices |
| **3. Rate convention** | How is that value expressed as a rate? | Discounting formula, day count, compounding |
| **4. Quotation** | How is the value communicated in the market? | Price or yield, bid and ask, notation |

A contract defines cash flows; market inputs determine their value. Rate and quotation conventions are ways of expressing that value. Conversely, observed market quotes can be decoded into prices and used to infer discount factors — the subject of Note 2.

## 1. Contract

A fixed-income contract specifies cash flows or rules for determining them. For deterministic cash flows, represent the contract by a schedule

$$
\{(T_i,C_i)\}_{i=1}^{N},
$$

where $T_i$ is a payment date and $C_i$ is the corresponding amount.

US nominal fixed-rate Treasuries illustrate the representation:

| Instrument | Original maturity | Cash flows |
|---|---|---|
| Treasury bill | Up to one year | Face value at maturity |
| Treasury note | 2, 3, 5, 7 or 10 years | Semiannual coupons and principal at maturity |
| Treasury bond | 20 or 30 years | Semiannual coupons and principal at maturity |

The coupon rate is a contractual parameter, not a market yield. Original maturity and remaining maturity are different: a two-year note issued one year ago has approximately one year left.

## 2. Valuation

Given a settlement date $s$ and appropriate discount factors $D(s,T_i)$, the value of the remaining deterministic cash flows is

$$
P_{\mathrm{dirty}}(s)=\sum_{T_i>s} C_iD(s,T_i).
$$

The value above is the **dirty price**: the full settlement amount before fees.

When a bond changes hands between coupon dates, the buyer receives the entire next coupon, even though part of the coupon period has already elapsed. By convention, the settlement price includes compensation to the seller for that elapsed portion. This is **accrued interest (AI)**.

For a regular coupon period with coupon payment $c$, previous coupon date $T_-$ and next coupon date $T_+$, US Treasury notes and bonds use

$$
AI(s)=c\frac{\operatorname{days}(T_-,s)}{\operatorname{days}(T_-,T_+)}.
$$

The **clean price** excludes this mechanical accrual:

$$
P_{\mathrm{clean}}=P_{\mathrm{dirty}}-AI.
$$

At an intermediate coupon date, assuming no simultaneous jump in market inputs, both the dirty price and accrued interest drop by the coupon amount. The clean price is therefore continuous across the coupon date. It still depends on remaining maturity: at an unchanged yield, a bond priced away from par generally moves toward face value as maturity approaches (*pull to par*).

## 3. Rate conventions

A rate convention specifies a family of discounting formulas. A rate can summarize a price (e.g. yield to maturity) or be implied by a par-valuation condition (e.g. a par swap rate).

Three choices need to be distinguished:

- **Functional form:** discount basis, simple interest or compounding.
- **Day-count basis:** how dates become year fractions (e.g. ACT/360, ACT/365, ACT/ACT).
- **Period treatment:** compounding frequency and how fractional periods are handled.

### Single cash flow

For a security with price $P$ and a single future cash flow $F$, the implied discount factor is $P/F$ and the accumulation factor is its reciprocal, $F/P$.

For a year fraction $t$, common ways to express a discount factor as a rate are

$$
\begin{aligned}
\text{Discount basis:}\quad &D(t)=1-dt\\
\text{Simple interest:}\quad &D(t)=(1+rt)^{-1}\\
\text{Compounding:}\quad &D(t)=(1+y/m)^{-mt}.
\end{aligned}
$$

Here $m$ is the number of compounding periods per year. The same discount factor implies different numerical rates under different conventions.

The money market is the market for short-term borrowing and lending, typically up to one year. Its instruments often use simple interest or discount-basis quotations. For US Treasury bills, with $n$ actual days to maturity:

$$
\begin{aligned}
d_{\mathrm{bank}}&=\frac{F-P}{F}\frac{360}{n}\\
r_{\mathrm{MM}}&=\frac{F-P}{P}\frac{360}{n}\\
y_{\mathrm{BEY}}&=\frac{F-P}{P}\frac{365}{n}.
\end{aligned}
$$

The bank discount rate uses face value; the money-market yield (MMY) and bond-equivalent yield (BEY) use purchase price. Both MMY and BEY here use **simple interest**: their difference is the annualization basis. The BEY formula shown applies to bills with at most half a year remaining on a 365-day year; the official Treasury investment-yield convention uses 366 where applicable and a different formula for longer bills.

### Multiple cash flows

Yield to maturity (YTM) is a single rate that reproduces the observed dirty price under a specified discounting convention:

$$
P_{\mathrm{dirty}}=\sum_i C_iD_y(s,T_i).
$$

The yield-implied factors $D_y$ need not be the market discount curve used to value each cash flow.

For a regular semiannual bond, denote by $\alpha$ the fraction of a coupon period from settlement to the next unpaid coupon. For Treasuries, use actual days over actual days in the coupon period. Number the remaining cash flows $C_1,\ldots,C_N$, including principal at maturity. Then

$$
P_{\mathrm{dirty}}=
f_\alpha(y)\sum_{k=1}^{N}\frac{C_k}{(1+y/2)^{k-1}}.
$$

Full coupon periods use semiannual compounding. The initial fractional period admits different conventions:

| Convention | Fractional-period factor $f_\alpha(y)$ |
|---|---|
| Fractional compounding (street formula) | $(1+y/2)^{-\alpha}$ |
| Official US Treasury convention | $(1+\alpha y/2)^{-1}$ |

Both agree for a full coupon period and on coupon dates. Fractional compounding satisfies the multiplicative property for a constant yield; simple discounting within the fractional period does not. This makes the treatment of fractional periods an additional convention, not a contractual feature. Market data providers may use fractional compounding even when the official Treasury formula uses simple interest; verify the convention applicable to the quote.

The effective annual yield corresponding to a nominal semiannual yield $y$ is $(1+y/2)^2-1$. Current yield, by contrast, divides the annual coupon payment by the clean price and ignores the gain or loss on redemption.

For a fixed bond, settlement date and convention, dirty price, clean price and YTM are equivalent representations of the same valuation.

## 4. Quotation

A market quote specifies three things:

- **Quantity:** price or yield.
- **Direction:** bid (price at which a buyer offers to buy) or ask (price at which a seller offers to sell); yields may be derived from either side.
- **Representation:** decimal or fractional notation.

For US Treasuries:

| Market context | Bills | Notes and bonds |
|---|---|---|
| Competitive auction | Bank discount rate | YTM |
| Traditional secondary-market quote | Bank discount rate | Clean price |
| Amount paid | Purchase price | Clean price + accrued interest |

A quote of **98-16** means $98+16/32=98.50$ per 100 of face value. Finer ticks may be fractions of a 32nd; e.g. **98-166** means $98+(16+6/8)/32$. The fraction is price notation, not a time unit.

Treasuries trade predominantly over the counter (OTC). A published bid and ask may be representative quotations at a specified time rather than executable, market-wide best prices; they are not executed transaction prices. An asked yield summarizes the price on the ask side.

Before the auction of a new coupon-bearing Treasury, when-issued trading is quoted in yield because the coupon rate is not yet fixed. After the auction, it can be quoted in price even before issuance.

## 5. Putting the four layers together

### Example A — Treasury bill

Suppose a bill with face value 100 and 90 days remaining is quoted at a bank discount rate of 4%.

$$
P=100\left(1-0.04\frac{90}{360}\right)=99.
$$

| Layer | Result |
|---|---|
| Contract | One payment of 100 at maturity |
| Valuation | Price 99; implied discount factor 0.99 |
| Rate convention | MMY $\approx 4.04\%$; short-bill BEY $\approx 4.10\%$ (365-day basis) |
| Quotation | 4% bank discount rate |

Same cash flow and valuation, three rate representations.

### Example B — Treasury note

Consider an illustrative fixed-rate note with face value 100, a 4% annual coupon, and 30 days remaining in its final 184-day coupon period. Suppose the clean ask price is quoted as **99-28**.

| Layer | Result |
|---|---|
| Contract | Final payment of 102 (principal plus final coupon) |
| Quotation | Clean ask $99+28/32=99.875$ |
| Valuation | Accrued interest $=2(154/184)\approx1.6739$; dirty ask $\approx101.5489$ |
| Rate convention | Solve the YTM equation using the dirty ask |

Under fractional compounding, solve

$$
101.548913\approx\frac{102}{(1+y/2)^{30/184}},
$$

giving $y\approx5.511\%$. Using the official Treasury simple-interest treatment instead gives $y\approx5.449\%$. The price and cash flows are identical; only the convention differs.

## Quality checks

- Identify the actual security, cash-flow schedule and settlement date.
- Decode the quotation correctly (price vs yield, bid vs ask, decimal vs fractional notation).
- Reconcile clean price, accrued interest and dirty price.
- Reproduce the quoted yield under the provider's stated or empirically verified convention.

## Why market valuations change

The Fed sets a target range for the overnight federal funds rate; it does not directly set Treasury yields. Short maturities are strongly influenced by current and expected near-term policy. Longer-maturity zero-coupon yields reflect the expected average path of future short-term rates plus a term premium. See [Note 0](2026-12-19-alm-monetary-policy-analytics.md) for the broader picture.

## References

- [US Treasury — Understanding Pricing and Interest Rates](https://treasurydirect.gov/marketable-securities/understanding-pricing/)
- [US Treasury — The XRM Yield Curve Methodology, Chapter 4](https://home.treasury.gov/system/files/226/The-XRM-Yield-Curve-Methodology.pdf)
- [31 CFR Part 356, Appendix B — Treasury pricing and interest formulas](https://www.govinfo.gov/content/pkg/CFR-2025-title31-vol2/xhtml/CFR-2025-title31-vol2-part356.html)
- [US Treasury — Daily Treasury Rates and quotation definitions](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_bill_rates)
- [TreasuryDirect — About Auctions](https://www.treasurydirect.gov/auctions/)
- [CME Group — Calculating US Treasury Pricing](https://www.cmegroup.com/education/courses/introduction-to-treasuries/calculating-us-treasury-pricing)
- [Wall Street Journal — US Treasury Quotes (secondary-market examples)](https://www.wsj.com/market-data/bonds/treasuries)
- [Federal Reserve — Trading and Capital-Markets Activities Manual, section 4020.1](https://www.federalreserve.gov/boarddocs/supmanual/trading/trad_p4.pdf)
- [New York Fed — Treasury Term Premia](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs)
