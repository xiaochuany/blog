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
| **1. Contract** | What cash flows does the contract specify? | Notional, coupon or reference index, payment dates, maturity |
| **2. Valuation** | What is it worth today? | Present value, discount factors, dirty price, clean price, accrued interest |
| **3. Rate convention** | How is that value expressed as a rate? | Discount rate, simple yield, compounded yield, par rate, day count |
| **4. Quotation** | How is the value communicated in the market? | Price or yield quotations, fractional notation, auction conventions |

For a fixed-rate nominal Treasury, contractual cash flows are fixed. Market valuation changes, but a change in quotation convention does not change the economics.

## 1. Contract

A contract specifies cash flows or the rules for determining them. For example, US Treasuries:

- **Treasury bills:** zero-coupon securities, originally maturing within one year.
- **Treasury notes:** original maturities of 2, 3, 5, 7 or 10 years, with semiannual coupons.
- **Treasury bonds:** original maturities of 20 or 30 years, also with semiannual coupons.

The coupon rate is a contractual parameter, not the market yield. Original maturity and remaining maturity are different: a two-year note issued one year ago has approximately one year left.

## 2. Valuation

Valuation maps the contractual cash-flow rules and market inputs to a present value. For fixed cash flows $C_i$ at future dates $T_i$, let $D(s,T_i)$ be the discount factors from the settlement date $s$ to each payment date.

$$
P_{\mathrm{dirty}}(s)=\sum_{T_i>s} C_iD(s,T_i)
$$

The dirty price is the full settlement value before fees. Accrued interest (AI) is the coupon payment multiplied by the elapsed fraction of the coupon period. The clean price removes this mechanical accrual.

$$
P_{\mathrm{clean}}=P_{\mathrm{dirty}}-AI
$$

For US Treasury notes and bonds, the accrued fraction uses actual elapsed days over actual days in the coupon period.

**Important:** clean price still depends on remaining maturity. Even with an unchanged yield, a bond priced away from par generally moves toward its face value as maturity approaches (*pull to par*). At an intermediate coupon date, the dirty price and accrued interest both drop by the coupon amount (assuming no simultaneous jump in market inputs). The clean price is therefore continuous across the coupon date. Clean pricing removes this mechanical discontinuity, not every effect of time.

## 3. Rate conventions

A rate can summarize a price (e.g. yield to maturity) or be implied by a par-valuation condition (e.g. a par swap rate).

For a zero-coupon security, $P$ is its price and $F$ its face value. $P/F$ is the discount factor, while $F/P$ is the accumulation factor. They are reciprocals.

Three functional forms cover the main conventions:

$$
\begin{aligned}
\text{Discount basis (money-market linear discount):}\quad &D(t)=1-dt\\
\text{Simple interest:}\quad &D(t)=(1+rt)^{-1}\\
\text{Compounding:}\quad &D(t)=(1+y/m)^{-mt}
\end{aligned}
$$

Day-count conventions define the year fraction $t$; $m$ is the compounding frequency per year.

### Treasury bills

With $n$ actual days to maturity:

$$
\begin{aligned}
d_{\mathrm{bank}}&=\frac{F-P}{F}\frac{360}{n}\\
r_{\mathrm{MM}}&=\frac{F-P}{P}\frac{360}{n}\\
y_{\mathrm{BEY}}&=\frac{F-P}{P}\frac{365}{n}
\end{aligned}
$$

Note the differences: the bank discount rate uses $F$ in the denominator and a 360-day year; the money-market yield uses $P$ and 360 days; the bond-equivalent yield uses $P$ and 365 days.

The third formula applies to bills with no more than half a year remaining, on a 365-day year; Treasury's official investment-yield convention uses 366 where applicable and a different formula for longer bills.

Example: $F = 100$, $P = 99$, $n = 90$. Bank discount rate = 4%; money-market yield ≈ 4.04%; bond-equivalent yield ≈ 4.10%. Same cash flows, different rate definitions.

### Treasury notes and bonds

Yield to maturity (YTM) is the nominal annual rate $y$ that reproduces the full price under a specified yield convention. For US Treasuries, full coupon periods use semiannual compounding, while the initial fractional coupon period uses simple interest.

For a regular coupon schedule, let $\alpha$ be the fraction of a coupon period from settlement to the next unpaid coupon (actual days over actual days), and let $C_1,\ldots,C_N$ be the remaining cash flows, including principal at maturity.

$$
P_{\mathrm{dirty}}=\frac{1}{1+\alpha y/2}
\sum_{k=1}^{N}\frac{C_k}{(1+y/2)^{k-1}}
$$

The *street convention* instead compounds the initial fractional period, replacing $1+\alpha y/2$ with $(1+y/2)^\alpha$. The two conventions agree on coupon dates.

The effective annual yield is $(1 + y/2)^2 - 1$. Current yield, by contrast, is the annual coupon payment divided by the clean price; it ignores the capital gain or loss on redemption.

For a fixed bond, settlement date and convention, clean price, dirty price and YTM are equivalent representations of the same market valuation. YTM is a useful summary of price, not necessarily the actual zero-rate curve used to value every cash flow.

## 4. Quotation

A quotation convention specifies which quantity the market communicates and how it is expressed. For US Treasuries:

| Market context | Bills | Notes and bonds |
|---|---|---|
| Competitive auction | Bank discount rate | YTM |
| Traditional secondary-market quote | Bank discount rate | Clean price |
| Amount paid | Purchase price | Clean price + accrued interest |

A quote of **98-16** means $98 + 16/32 = 98.50$ per 100 of face value. The fraction is price notation, not a time unit.

The clean price is convenient for negotiating a specific security: a difference of 0.10 price points on USD 10 million face value is USD 10,000. Yield is often more useful for comparing investments, but neither representation changes the underlying economics. Before the auction of a new coupon-bearing Treasury, when-issued trading is quoted in yield because the coupon rate is not yet fixed. After the auction, it can be quoted in price even before issuance.

## Quality checks

- Check that the quotation convention is stated alongside the price or yield.
- Check that the contract terms used match the security: original vs remaining maturity, coupon frequency, day-count convention.
- Check that the valuation is consistent with the quoted market price at the settlement date.

## Example: Treasury yield drivers

The Fed sets a target range for the overnight federal funds rate; it does not directly set Treasury yields. Short maturities are strongly influenced by current and expected near-term policy. Longer-maturity zero-coupon yields reflect the expected average path of future short-term rates plus a term premium. There is no universal cutoff separating short and long maturities.

## References

- [US Treasury — Understanding Pricing and Interest Rates](https://treasurydirect.gov/marketable-securities/understanding-pricing/)
- [US Treasury — The XRM Yield Curve Methodology, Chapter 4](https://home.treasury.gov/system/files/226/The-XRM-Yield-Curve-Methodology.pdf)
- [31 CFR Part 356, Appendix B — Treasury pricing and interest formulas](https://www.govinfo.gov/content/pkg/CFR-2025-title31-vol2/xhtml/CFR-2025-title31-vol2-part356.html)
- [US Treasury — Daily Treasury Rates and quotation definitions](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_bill_rates)
- [TreasuryDirect — About Auctions](https://www.treasurydirect.gov/auctions/)
- [CME Group — Calculating US Treasury Pricing](https://www.cmegroup.com/education/courses/introduction-to-treasuries/calculating-us-treasury-pricing)
- [New York Fed — Treasury Term Premia](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs)

**Memory rule:** contract → valuation → rate convention → quotation. Derive the formulas from the discounting mechanism; memorize only which convention applies in which market context.
