---
date:
    created: 2026-12-27
authors: [xy]
categories: [Quant methods]
tags: [balance sheet dynamics, ALM, liquidity]
slug: contractual-obligations
---

# Balance sheet dynamics — Contractual obligations

At 09:00, borrowers repay €8m of principal to Bank A. At 08:00, the bank's records show €5m due today. Where does the €5m come from? And once the extra €3m arrives, which future payment should we cross out?

<!-- more -->

--8<-- "snippets/balance-sheet-dynamics-series.md"

## 1. What falls due today?

Open the €90m mortgage book from [Note 0](2026-12-22-balance-sheet-dynamics.md). Suppose one loan has €15m outstanding. The next instalment is due today, payments are quarterly and the loan matures in six months. That gives us three payment dates. No other mortgage has principal due today.

The contract calls for **equal repayments of principal**, with interest paid in arrears at 4% per year on the opening principal for each quarter. Take each quarter to be exactly a quarter of a year. For now, assume the borrower pays on time and makes no additional repayments.

Each quarter the borrower repays €5m of principal. The interest due today is 1% of €15m. Once the borrower pays, only €10m earns interest over the next quarter. Repeating the calculation gives the following schedule, in euros.

| Due date | Opening principal | Interest | Principal due | Total due | Closing principal |
|---|---:|---:|---:|---:|---:|
| Today | 15,000,000 | 150,000 | 5,000,000 | 5,150,000 | 10,000,000 |
| In 3 months | 10,000,000 | 100,000 | 5,000,000 | 5,100,000 | 5,000,000 |
| In 6 months | 5,000,000 | 50,000 | 5,000,000 | 5,050,000 | 0 |

The borrower owes €5.15m today. Paying it reduces the mortgage balance by €5m. We used the **principal due** column in [Note 1](2026-12-26-bsd-financial-events.md), where we set interest aside. The due date alone tells us nothing about whether the money will arrive by 09:00.

## 2. What if the instalments are equal?

Suppose instead that the contract requires equal **total** payments, including interest. Would €5m of principal still fall due today?

Let $A$ be the quarterly payment and $M_i$ the principal outstanding just after payment $i$, with $M_0$ the opening balance. At the end of each quarter, interest takes up $0.01M_{i-1}$ of the payment. The remainder reduces principal. Hence

$$
M_i = 1.01 M_{i-1} - A.
$$

We know both ends of this recursion. The loan starts the first remaining quarter with €15m outstanding and must end the third with $M_3=0$. Working backwards, the balance just before the last quarter is $A/1.01$. Going back two more quarters gives

$$
15{,}000{,}000 = \frac{A}{1.01} + \frac{A}{1.01^2} + \frac{A}{1.01^3}.
$$

The instalment is €5,100,332 to the nearest euro. Deduct €150,000 of interest and today's principal repayment is **€4,950,332**. The outstanding balance, rate and maturity are identical in the two examples. The repayment clause alone accounts for the difference.

The equation looks like a present value calculation. Here the rate comes from the loan agreement. We can calculate the instalment without knowing what the loan would sell for today.

## 3. Which entries can we fill in at 08:00?

Return to equal principal repayments. Suppose the rate for each quarter is now three-month Euribor observed at the start of that quarter plus 1.5 percentage points. The rate for the quarter ending today was fixed three months ago at 4%.

We can still fill in today's entire row. For the last row, we know that interest will accrue on €5m, but the relevant Euribor fixing is three months away. If it comes in at 3%, the interest due in six months will be €5m × 4.5% × ¼ = €56,250.

We could use a [projection curve](2026-12-18-alm-quotes-to-curves.md) to fill in that row today. **The contract supplies the calculation. The projected rate is an additional input.**

Now look at the other side of Bank A's balance sheet. The bank owes its depositors €80m. What can we put on the calendar?

| Contract | What we can schedule | What remains open |
|---|---|---|
| Fixed-rate term deposit without early withdrawal or automatic renewal | Principal and interest payable at maturity | Whether the customer places a new deposit |
| Current account payable on demand | No fixed date for repayment | When the customer will ask and for how much |

In particular, the €15m withdrawal at noon in Note 0 cannot be read off the opening deposit balances. A payment instruction already on file at 08:00 would give us information beyond the deposit contract.

## 4. Which payment disappears?

Return to the two €3m loans at the end of Note 1. One matures tomorrow, the other in ten years. Each borrower owes the entire principal at maturity and may prepay in full. At 08:00 neither has given notice. At 09:00 one of them prepays.

Here is the principal schedule for **these two loans alone**, in millions of euros.

| What we know | Today | Tomorrow | In 10 years | Total |
|---|---:|---:|---:|---:|
| 08:00, scheduled repayments | 0 | 3 | 3 | 6 |
| 09:00, if the short loan was prepaid | 3 | 0 | 3 | 6 |
| 09:00, if the long loan was prepaid | 3 | 3 | 0 | 6 |

The last two rows combine principal already paid today with principal still due. Simply adding €3m to the first row would have us collecting €9m on €6m of loans.

Include the loan from Section 1 and follow just these three loans. Either prepayment brings today's principal receipts to €8m. If the remaining borrowers pay as scheduled, cumulative receipts by tomorrow evening will be **€8m if the short loan was prepaid and €11m if the long loan was prepaid**.

At 08:00 we can already work out the consequences of either decision. What we still need is a way to estimate **which borrowers will prepay and when**. This is the subject of Note 3.
