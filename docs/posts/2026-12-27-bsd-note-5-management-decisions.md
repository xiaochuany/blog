---
date:
    created: 2026-12-27
authors: [xy]
categories: [Quant methods]
tags: [balance sheet dynamics, ALM, liquidity]
slug: management-decisions
---

# Balance sheet dynamics — Management decisions

Bank A opens with €90m of mortgages. By the close, borrowers have repaid €8m and the bank has lent €5m. A projection that keeps the mortgage book constant shows €90m at the close. Who approved the extra €3m of loans, and how did the bank pay for them?

<!-- more -->

--8<-- "snippets/balance-sheet-dynamics-series.md"

## 1. Which decisions are still open?

Suppose Bank A signed the €5m of new mortgages yesterday. The buyers have met all the conditions for disbursement. At 08:00, the bank is already committed to pay at 15:00. Management can still decide what to offer the **next** applicant.

Start with the cash flows of [Bank A in Note 0](2026-12-22-balance-sheet-dynamics.md). The €8m arrives early and the €15m withdrawal settles at noon. After the committed €5m disbursement the bank has €87m of mortgages and owes €2m on its line. Consider three assumptions about additional lending, all paid to other banks after 15:00. Amounts are in millions of euros.

| Assumption | Additional lending | Closing mortgages | Closing borrowing |
|---|---:|---:|---:|
| Run off the book after existing commitments | 0 | 87 | 2 |
| Replace enough principal to keep mortgages at €90m | 3 | 90 | 5 |
| Fund €1m of further applications accepted today | 1 | 88 | 3 |

The second row applies a **constant balance sheet** assumption to mortgages alone. Extending it to deposits would require another rule to replace the €15m withdrawn. The third row is one possible outcome of a **dynamic** projection in which offers, demand and approvals determine new business.

The difference matters when a borrower prepays unexpectedly. The second row assumes the bank can find an extra €3m of borrowers at short notice. A desk with a two-week origination process could meet a month-end target and still miss today's target.

## 2. What price would keep a deposit?

In [Note 3](2026-12-27-bsd-note-3-customer-behaviour.md), a customer might transfer €3m to another bank. Consider a separate one-year pricing decision. Suppose the bank pays 2% on a group of €20m of deposits, including this €3m. Replacement funding costs 5%. An increase of 25 basis points must apply to the entire group.

How much would the offer have to retain to pay for itself? Assume the offer keeps the whole group, all other customers would stay anyway and any funds lost without the offer would be replaced for a year.

- Raising the rate on €20m costs €50,000 a year relative to paying 2% on the full balance.
- Replacing €1m of deposits at 5% instead of 2% costs €30,000 a year relative to the same baseline.

The break-even amount is therefore about €1.67m. If the €3m would certainly leave and the offer would certainly keep it, the bank saves €90,000 less €50,000, or €40,000.

But at 08:00 the probability of departure is only 40%. Even if the offer eliminates that risk, the expected saving on replacement funding is €36,000. **The offer costs €14,000 more in expectation.** A targeted offer or a higher cost of replacement could change the decision.

To project a pricing policy we need the customer's response at each proposed rate. Observing that customers who received special offers left more often would be hard to interpret if the bank targeted those already most likely to leave.

## 3. When should the desk draw?

Return to the day in [Note 4](2026-12-27-bsd-note-4-payment-flows-and-settlement.md). Assume the line is immediately available, can be redrawn after repayment and has limit $b$. The desk wants to hold as little cash as possible after each settlement. Let $L$ be cash just before the next payment and $B$ the amount already borrowed.

For an outgoing payment of size $w$, the desk needs to draw

$$
d=(w-L)^+ \qquad \text{subject to } B+d\leq b.
$$

If the draw is feasible, the desk draws $d$ and pays $w$. When money comes in, it uses the available cash to repay as much of $B$ as possible. A draw changes both cash and borrowing, so it also changes the capacity available for the next payment.

Suppose $b=7$ and the €8m receipt is late. At noon the desk borrows €5m to settle the withdrawal. At 15:00 it needs another €5m and has only €2m of capacity left. The projection should record a **€3m funding shortfall at 15:00**. If the transfer is indivisible, the whole €5m payment must wait unless another source of funds is available.

## 4. What information can the desk use?

Suppose a draw for noon must be requested at 11:00. At 11:00 the desk knows whether the 09:00 receipt arrived. It may still be waiting for the customer to decide on the additional €3m withdrawal.

If no cash has arrived, €10m is available. To cover the known €12m payment the desk requests €2m. To cover both possible withdrawals it requests €5m. A simulation that always requests exactly the amount needed at noon gives the desk information it may only obtain an hour later.

For [Note 6](2026-12-27-bsd-note-6-integrated-balance-sheet-simulation.md) we keep the 2% deposit rate, honour the committed €5m of lending and make no further loans today. Draws are immediate and the facility allows outstanding balances to be carried overnight. The decision we leave open at 08:00 is the size of the line.
