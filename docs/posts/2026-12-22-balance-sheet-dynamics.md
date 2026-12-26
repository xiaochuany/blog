---
date:
    created: 2026-12-22
authors: [xy]
categories: [Quant methods]
tags: [balance sheet dynamics, ALM, liquidity]
slug: balance-sheet-dynamics
---

# Balance sheet dynamics — The big picture

Two banks start the day with identical balance sheets, process the same payments and close with identical balance sheets. One needs a €2m credit line. The other needs €10m. What accounts for the difference?

<!-- more -->

## 1. A day in the life of a bank

Both banks open with €10m in cash and €90m in mortgages. All amounts below are in millions of euros.

| Assets | Amount | Liabilities and equity | Amount |
|---|---:|---|---:|
| Cash | 10 | Customer deposits | 80 |
| Mortgages | 90 | Equity | 20 |
| **Total** | **100** | **Total** | **100** |

During the day, borrowers repay €8m of principal, depositors withdraw €15m and each bank disburses €5m in new mortgages. All three payments settle with other banks. We ignore interest and fees for the day.

Each bank has €10m available to meet €12m of net outflows. Would a €2m line suffice? That depends on when the repayments arrive.

| Time | Bank | Event | Cash flow | Cash before funding | Line outstanding |
|---|---|---|---:|---:|---:|
| 08:00 | A | Opening | — | 10 | 0 |
| 08:00 | B | Opening | — | 10 | 0 |
| 09:00 | A | Repayment | +8 | 18 | 0 |
| 09:00 | B | Withdrawal | −15 | −5 | 5 |
| 12:00 | A | Withdrawal | −15 | 3 | 0 |
| 12:00 | B | New lending | −5 | −10 | 10 |
| 15:00 | A | New lending | −5 | −2 | 2 |
| 15:00 | B | Repayment | +8 | −2 | 2 |

Cash flow is the event's effect on cash. Negative entries in **Cash before funding** show how much cash is missing before the line is used. **Line outstanding** is the cumulative amount borrowed net of repayments after any draw or repayment at that time. Suppose each bank can draw on a credit line whenever needed and uses incoming cash to repay it as soon as possible.

Bank A draws €2m at 15:00. Bank B draws €5m at 09:00 and another €5m at noon. The €8m received at 15:00 brings its borrowing back to €2m.

Both banks close with €87m in mortgages and zero cash, financed by €65m in deposits, €2m in borrowing and €20m in equity. **Bank B needed five times as much credit during the day. The closing balance sheets give no indication of this.**

## 2. How large a credit line do we need?

Let $L_0$ be opening cash and $C_t$ cumulative net cash flows up to time $t$, excluding draws and repayments on the line. Set $C_0=0$.

To settle every payment on time, the line must cover the largest shortfall over the horizon $[0,T]$. Under the assumptions above, its minimum size is

$$
\boxed{K = \max_{0\leq t\leq T}\bigl[-(L_0+C_t)\bigr]^+}.
$$

Here $x^+=\max(x,0)$. Reading the two cash columns from top to bottom gives the answer. Keeping only the last row loses precisely the information we need.

## 3. Where do the payments come from?

So far we have supplied the bank with a complete timetable. Now put yourself at 08:00, before the first payment has arrived. How would you construct it?

Start with the €8m repayment. Suppose €5m is due today under the mortgage contracts and a borrower will prepay another €3m. Once received, both amounts reduce outstanding principal in exactly the same way. To project them, we need to read a repayment schedule for one and model a customer decision for the other.

Now change just one detail. The borrower makes the €3m prepayment out of a deposit at the lending bank. The bank reduces the mortgage and the customer's deposit by €3m each. All other payments stay the same. **How much cash arrives from outside?** Only €5m. Bank A now needs a €5m line.

This distinction runs through the series. We first determine which events occur, when and for how much. We then work out which positions each event changes and when cash moves.

```mermaid
graph TD
    C["Contracts"] -->|Scheduled instalment| E["Financial events"]
    B["Customers"] -->|Prepayment| E
    M["Management"] -->|Credit line draw| E
    E --> P["Which positions change?"]
    E --> L["When does cash move?"]
```

One event can set up the next. Bank B's decision to draw €5m at 09:00 creates a contractual obligation to repay it.

## 4. What do we want to project?

The liquidity question dictated the detail we needed in our example. Other questions require different information about the same bank.

| Perspective | Question | Information we need |
|---|---|---|
| Balance sheet | What does the bank own and owe at the close? | Opening positions and the changes booked during the day |
| Liquidity | Can every payment settle on time? | Available cash, settlement times and access to funding |
| Earnings | How much net interest will the bank earn next year? | Balances over time, applicable rates and accrual periods |
| Economic value | What are the remaining positions worth if rates rise? | Future cash flows, customer options and the curves and models used for valuation |

We write $X_t$ for the state of the institution at time $t$. What goes into $X_t$ depends on the question. For example, the €90m mortgage balance alone tells us neither how much principal falls due today nor which borrowers have an incentive to refinance.

The [interest rate analytics series](2026-12-17-alm-monetary-policy-analytics.md) describes how to construct today's curves and model their evolution. Here we take an economic scenario as given and ask how the institution evolves within it. A fall in rates may prompt borrowers to refinance, changing the very cash flows we want to value.

## 5. The series

We will build a projection of this bank one step at a time. The final test is to return to 08:00 and size the credit line **before** we know the day's payments.

--8<-- "snippets/balance-sheet-dynamics-series.md"
