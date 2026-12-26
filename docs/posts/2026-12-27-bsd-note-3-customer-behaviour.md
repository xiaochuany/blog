---
date:
    created: 2026-12-27
authors: [xy]
categories: [Quant methods]
tags: [balance sheet dynamics, ALM, liquidity, survival analysis]
slug: customer-behaviour
---

# Balance sheet dynamics — Customer behaviour

A model predicts €750,000 of early repayments today. Bank A expects only €600,000 of that money to arrive from other banks. Both figures come from a single borrower who can either repay €3m in full or pay nothing. How should we enter them in the projection?

<!-- more -->

--8<-- "snippets/balance-sheet-dynamics-series.md"

## 1. Who can still prepay?

At the end of [Note 2](2026-12-27-bsd-contractual-obligations.md), two borrowers each owed €3m. One loan matures tomorrow, the other in ten years. To keep the number of cases small, suppose the first borrower will pay at maturity. The second is considering refinancing today.

Put yourself at 08:00. You know the second borrower's contractual rate, the balance outstanding and the remaining term. You may also know that the borrower recently requested a redemption statement. Which of these observations would you use to predict today's decision?

Start with the incentive. A borrower paying 4% who can refinance at 2% stands to save roughly €60,000 in interest over the first year on a constant €3m balance. With one day left, the same rate difference is worth about €167 on a 360-day basis. Even a modest fee could wipe out the saving on the short loan.

The [Cox survival guide](2025-02-15-survive.md) describes how to estimate a hazard. Here we need the probability of full prepayment over the next interval **given that the loan is still outstanding**. If $S$ is the survival curve for a given borrower profile and $t$ is loan age, this probability is

$$
p_t = 1-\frac{S(t+\Delta t)}{S(t)}.
$$

Among the loans that survive to age $t$, the fraction that also survive to $t+\Delta t$ is the ratio in the formula. We consider intervals before maturity and leave default and partial repayments aside.

Suppose 80% of an initial group are still outstanding this morning and 60% are expected to remain this evening. Of the 80 loans still at risk per 100 original loans, 20 are expected to prepay. That gives a probability of 25% for a surviving loan in this group.

## 2. What changes if the borrower prepays?

Use that 25% probability for the long loan. Conditional on prepaying, the borrower has an 80% chance of paying from another bank and a 20% chance of using a deposit at Bank A. Assume the deposit is sufficient. These deliberately large probabilities are illustrative.

Applying the entries from [Note 1](2026-12-26-bsd-financial-events.md) gives three possible outcomes. Amounts are in millions of euros.

| Outcome | Probability | Change in mortgages | Change in deposits | Cash from outside |
|---|---:|---:|---:|---:|
| Loan stays outstanding | 75% | 0 | 0 | 0 |
| Paid from a deposit at Bank A | 5% | −3 | −3 | 0 |
| Paid from another bank | 20% | −3 | 0 | +3 |
| **Mean** | **100%** | **−0.75** | **−0.15** | **+0.60** |

The expected reduction in principal is 25% of €3m. Only 20% of €3m is expected to arrive from outside. To simulate a single day, draw one of the first three rows with the indicated probabilities. In either repayment case, cancel the €3m due in ten years and the future interest on that loan. In the first case, leave the schedule intact.

Why keep the individual outcomes? Suppose the bank needs €500,000 from this borrower to make a payment. The expected inflow exceeds €500,000, yet there is an **80% chance that no money arrives from outside**.

## 3. How much will depositors withdraw?

A depositor can transfer money out repeatedly without closing the account. A model for the time to account closure would miss every one of those transfers.

Suppose Bank A already has instructions for €12m of external transfers at noon. Another customer may transfer a further €3m at the same time, with probability 40%. This customer is distinct from the mortgage borrower. The total withdrawal is €12m or €15m, with a mean of €13.2m.

This distinction also matters when estimating the model. Suppose deposits fell by €15m yesterday. The bank's payment records show €12m transferred out and €3m used to repay a mortgage at Bank A. If we fit the external withdrawal model to the full €15m and then simulate the mortgage repayment separately, we count the same €3m twice.

## 4. How would we check the model?

Reconstruct the information available at 08:00 on past days. A request for a redemption statement at 07:45 can help predict today's prepayment. One received at 10:00 cannot enter that morning's forecast.

On later dates held out for testing, compare the predicted and observed numbers of prepayments, then repeat the comparison in euros. A model can predict the right number of borrowers and miss the large loans. Finally, reconcile the external amounts with the settlement account. This last check also requires the time of receipt.

Suppose the borrower does send €3m from another bank. Bank A receives notice at 09:00. Can it use the money at noon? [Note 4](2026-12-27-bsd-note-4-payment-flows-and-settlement.md) follows the payment through settlement.
