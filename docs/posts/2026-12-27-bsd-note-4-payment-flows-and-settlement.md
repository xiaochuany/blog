---
date:
    created: 2026-12-27
authors: [xy]
categories: [Quant methods]
tags: [balance sheet dynamics, ALM, liquidity]
slug: payment-flows-and-settlement
---

# Balance sheet dynamics — Payment flows and settlement

At 09:00 Bank A receives a message announcing €8m of incoming mortgage payments. At noon it must send €15m. With €10m in the settlement account, can the bank make the payment without borrowing?

<!-- more -->

--8<-- "snippets/balance-sheet-dynamics-series.md"

## 1. Which clock matters?

Suppose the borrowers instruct their banks to pay Bank A. The sending banks check the instructions and submit payment orders. An order may wait for liquidity before the settlement system debits the sending bank and credits Bank A.

For this example, Bank A holds a single euro settlement account. Each transfer settles individually in central bank money. The bank can use incoming funds as soon as its account is credited. The ECB's [description of T2](https://www.ecb.europa.eu/paym/target/t2/html/index.en.html) gives a concrete example of a real-time gross settlement system.

Line up the incoming payment records with the deadline Bank A faces.

| Time in the example | Record | What does Bank A know? |
|---|---|---|
| 09:00 | Advance notice | The sending bank expects to pay €8m |
| 12:00 | Deadline for a separate outgoing payment | Bank A must have €15m available |
| 16:00 | Settlement account credit | The €8m is available for use |

If the €8m arrives at 16:00, Bank A still has only €10m at noon. It must borrow €5m.

## 2. Where is the money while a payment is pending?

Group the €15m of outgoing transfers into one payment. Suppose Bank A debits the customers' accounts at 11:55 and records an amount payable until settlement. This is one possible booking convention. Amounts are in millions of euros.

| Event | Settlement cash | Customer deposits | Payments payable |
|---|---:|---:|---:|
| 11:55 — accept and debit | 0 | −15 | +15 |
| 12:00 — settle | −15 | 0 | −15 |
| **Combined** | **−15** | **−15** | **0** |

At 11:55 the customers can no longer spend the €15m. The bank still has the same settlement balance and now owes €15m on the pending transfers. At noon the payable disappears when cash leaves. Combining the rows recovers the withdrawal in [Note 1](2026-12-26-bsd-financial-events.md).

Another bank might reserve the customer's funds and post the debit only at settlement. In either case we need a way to match the instruction to the eventual settlement. Otherwise a projection can keep the pending outflow on its calendar after the cash has already left.

## 3. How much does a delay cost in liquidity?

Keep both outgoing payments fixed. The withdrawal settles at noon and €5m of new mortgage proceeds goes to other banks at 15:00. The €5m scheduled repayment and €3m external prepayment arrive together, either at 09:00 or at 16:00. We group them to isolate the effect of timing.

The table gives cash **before funding**. A negative number measures the shortfall that would arise without a credit line.

| Time | Event | Early receipt | Late receipt |
|---|---|---:|---:|
| 08:00 | Opening | 10 | 10 |
| 09:00 | Early receipts settle | 18 | 10 |
| 12:00 | Withdrawal | 3 | −5 |
| 15:00 | New lending | −2 | −10 |
| 16:00 | Late receipts settle | −2 | −2 |
| **Minimum line** | | **2** | **10** |

In the late case the bank draws €5m at noon and another €5m at 15:00. At 16:00 it repays €8m. **Moving a single receipt past two deadlines adds €8m to the peak draw and nothing to closing borrowing.**

Suppose instead the €8m arrives at 14:00. The bank still draws €5m at noon. It repays that draw at 14:00, keeps €3m and draws €2m at 15:00. The line needs to be €5m. For this question we can group arrival times according to which payment deadlines they precede.

## 4. What would we measure?

Take a day of settlement records, sort the entries by settlement time and accumulate the signed amounts. The largest cumulative net debit gives the peak amount the bank had to finance from opening resources and intraday funding. The Basel Committee describes this measurement in [Monitoring tools for intraday liquidity management](https://www.bis.org/publ/bcbs248.htm).

For the credit line question we first set aside the draws and repayments on that very line. In the late case the peak cumulative net debit on the remaining payments is €20m. Opening cash covers €10m. The line covers the rest.

For [Note 6](2026-12-27-bsd-note-6-integrated-balance-sheet-simulation.md) we will assign a 10% probability to late receipt and 90% to early receipt. Estimating these probabilities would require matching expected receipts to settlement timestamps, including days when payments arrived after the last deadline.

We have so far allowed the bank to draw whatever it needs, immediately. What if the facility has a limit, or the treasury desk must request a draw in advance? [Note 5](2026-12-27-bsd-note-5-management-decisions.md) turns these constraints into decisions.
