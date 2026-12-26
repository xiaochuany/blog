---
date:
    created: 2026-12-27
authors: [xy]
categories: [Quant methods]
tags: [balance sheet dynamics, ALM, liquidity, python]
slug: integrated-balance-sheet-simulation
---

# Balance sheet dynamics — Integrated balance sheet simulation

It is 08:00. Bank A has €10m in cash and must choose a credit line before it knows the day's payments. The desk wants to settle every payment on time on at least 95% of days. How large a line should it arrange?

<!-- more -->

--8<-- "snippets/balance-sheet-dynamics-series.md"

## 1. Twelve possible days

We start with the balance sheet of [Note 0](2026-12-22-balance-sheet-dynamics.md). Cash and mortgages are €10m and €90m. Deposits and equity are €80m and €20m. There is no opening borrowing. We continue to set aside interest and fees during the day.

The [contracts](2026-12-27-bsd-contractual-obligations.md) give us €5m of principal due today. The bank will also disburse €5m to other banks at 15:00. Three questions remain.

| Question | Possible outcomes | Probabilities |
|---|---|---|
| Does the long loan prepay? | No / from a deposit at Bank A / from another bank | 75% / 5% / 20% |
| How much leaves at noon? | €12m / €15m | 60% / 40% |
| When do external mortgage receipts settle? | 09:00 / 16:00 | 90% / 10% |

These are the illustrative assumptions of [Note 3](2026-12-27-bsd-note-3-customer-behaviour.md) and [Note 4](2026-12-27-bsd-note-4-payment-flows-and-settlement.md). External receipts settle together. An internal prepayment is booked at 09:00. Initially we assume the three answers are independent.

There are only $3 \times 2 \times 2 = 12$ combinations. We can enumerate them all. For example, Bank A's day in Note 0 required an external prepayment, a €15m withdrawal and early settlement. Its probability is $0.20 \times 0.40 \times 0.90 = 7.2\%$.

## 2. Run one day at a time

Consider the same payments with late settlement. The desk follows the [funding rule](2026-12-27-bsd-note-5-management-decisions.md) from Note 5. For now, allow every necessary draw so that we can measure how much capacity the desk would use.

Each row shows the balances **after** the event, in millions of euros. Equity stays at €20m.

| Time | Event | Cash | Mortgages | Deposits | Borrowing |
|---|---|---:|---:|---:|---:|
| 08:00 | Opening | 10 | 90 | 80 | 0 |
| 12:00 | Draw 5 and pay 15 | 0 | 90 | 65 | 5 |
| 15:00 | Draw 5 and lend 5 | 0 | 95 | 65 | 10 |
| 16:00 | Receive 8 and repay 8 | 0 | 87 | 65 | 2 |

At each step we check the [accounting identity](2026-12-26-bsd-financial-events.md). We also update the contracts behind the balances. At 15:00 we add the new mortgages. At 16:00 we reduce the amortising loan from €15m to €10m and remove the €3m loan due in ten years.

The state $X_t$ must retain enough information to do both jobs. To report closing borrowing we need only the last row. To measure the required line $K$ we keep the largest amount outstanding along the way. Here $K=10$ even though the bank closes owing €2m.

## 3. Choose the line at 08:00

Repeat the calculation for each day and add the probabilities of days requiring the same line. We seek the smallest limit $b$ satisfying

$$
\Pr(K \leq b \mid \text{information at 08:00}) \geq 95\%.
$$

| Required line $K$ | Probability | Days covered by a line of this size |
|---:|---:|---:|
| €0m | 10.8% | 10.8% |
| €2m | 50.4% | 61.2% |
| €5m | 28.8% | 90.0% |
| €7m | 6.0% | 96.0% |
| €10m | 4.0% | 100.0% |

**A €7m line covers 96% of the modelled days.** We can see why by looking at the two bottom rows. Whenever receipts are late, the bank must cover the withdrawal and the new lending with its €10m of opening cash. A €12m withdrawal leaves a €7m gap. A €15m withdrawal leaves a €10m gap.

The €7m line fails precisely when the €15m withdrawal coincides with late settlement. Under independence this happens on $40\% \times 10\% = 4\%$ of days. To cover 99% of days the bank needs the full €10m. These targets are choices for the example.

### What if large withdrawals and delays coincide?

Keep the frequency of large withdrawals at 40% and late receipts at 10%. Suppose every late receipt now occurs on a day with a large withdrawal. All three rows of the input table in Section 1 remain correct.

The €7m line now fails on 10% of days. **Even at the original 95% target, the bank needs €10m.** When checking the model against settlement records, we should count how often these events occurred together. Separate backtests of withdrawal amounts and receipt times would miss the difference.

### Why not use the average timetable?

On average €5.6m comes from outside, of which €5.04m arrives early. The mean withdrawal is €13.2m. At 15:00 the shortfall on this timetable is €13.2m + €5m − €10m − €5.04m = €3.16m. A line of that size covers only 61.2% of days under independence.

## 4. What does the bank earn overnight?

Take the closing positions from Section 2. Assume all mortgages earn 4%, deposits cost 2%, borrowing costs 5% and cash earns zero. Begin fresh accrual periods at the close and use a 360-day year. With balances in millions, the net interest income for the next day in euros is

$$
\frac{10^6}{360}(87 \times 0.04 - 65 \times 0.02 - 2 \times 0.05)
\approx 5{,}777.78.
$$

Change just the source of the €3m prepayment. If the borrower uses a deposit at Bank A, the bank closes with €62m of deposits and €5m of borrowing. Mortgage income stays the same. Replacing €3m of deposits with borrowing costs an extra €250 overnight, bringing net interest income down to €5,527.78.

This is one day's accrual. For a year of earnings we would repeat the calculation over successive intervals, letting repayments, rate resets and new lending change the balances and rates.

## 5. What are the remaining positions worth?

Return to the external prepayment in Section 2. Suppose market rates rise immediately after the close. Which future payments should we discount?

Of the €87m in mortgages, €3m matures tomorrow and €10m remains on the amortising loan from Note 2. For simplicity, let the other €74m, including today's new €5m, pay principal and one year's interest in a year. Assume the line is repaid tomorrow with interest. Value demand deposits at par and allow the remaining loans to run off as scheduled.

| Date | Mortgage receipts (€m) | Funding payments (€m) |
|---|---:|---:|
| On demand | — | 65 at par |
| Tomorrow | 3 × (1 + 0.04/360) | 2 × (1 + 0.05/360) |
| In 3 months | 5.10 | — |
| In 6 months | 5.05 | — |
| In 1 year | 74 × 1.04 | — |

Use the simple discount factor $1/(1+yt)$ for each maturity $t$ in years. Subtract the present value of funding payments from that of asset receipts to obtain the **economic value of equity**. Under these assumptions it falls from €20.0004m at $y=4\%$ to €19.2590m at $y=5\%$, a loss of about €741,400.

The one-year payment alone explains about €704,800 of the loss. It is worth €74m at 4% and €76.96m divided by 1.05 at 5%. The rate shock changes today's value even though the borrower owes exactly the same amount.

The two calculations use the same positions for different questions. For earnings we assumed that deposits stay overnight. For valuation we allow depositors to withdraw at par immediately. We hold the remaining loan payments fixed to isolate discounting. If higher rates also change prepayment incentives, the projected payments themselves must be reconsidered. The [interest rate series](2026-12-19-alm-real-world-rate-dynamics.md) discusses the distinction between projecting real-world outcomes and valuing positions within a scenario.

## 6. Reproduce the calculation

Run [simulation.py](assets/bsd/simulation.py) with Python 3.10 or later. It uses only the standard library. The [twelve scenarios](assets/bsd/paths.csv) include closing balances, peak borrowing, overnight interest income and both valuations. If the long loan survives, the example gives it a 4% annual coupon and repays principal in ten years.

Compare the two rows with an external prepayment and a €15m withdrawal. They agree on every closing balance, on overnight income and on both valuations. One day needs a €2m line and the other needs €10m. At 08:00 the question is how often the second day can happen.
