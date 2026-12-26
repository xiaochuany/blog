---
date:
    created: 2026-12-26
authors: [xy]
categories: [Quant methods]
tags: [balance sheet dynamics, ALM, liquidity]
slug: financial-events-and-accounting-transformations
---

# Balance sheet dynamics — Financial events and accounting transformations

At 15:00, Bank A has €3m in cash and is about to disburse €5m in new mortgages. Does it need to borrow €2m? Ask where the sellers bank.

<!-- more -->

--8<-- "snippets/balance-sheet-dynamics-series.md"

## 1. When does the cash leave?

Suppose Bank A first credits the buyers' current accounts with the proceeds of the mortgages. The bank now has a claim of €5m on the buyers. It also owes them €5m on demand. **The bank still has €3m in cash.**

The buyers instruct Bank A to pay the sellers. Consider two cases.

- If the sellers bank with A, the bank debits the buyers' accounts and credits the sellers' accounts. The deposits change hands. Total deposits and cash stay the same.
- If the sellers bank elsewhere, Bank A debits the buyers' accounts and transfers €5m to the sellers' banks. It needs to borrow €2m to settle the payments.

Here are the changes on Bank A's books in the second case, before taking the borrowing into account. All amounts are in millions of euros. Cash includes the bank's settlement balance at the central bank.

| Event | Cash | Mortgages | Deposits |
|---|---:|---:|---:|
| Credit the buyers' accounts | 0 | +5 | +5 |
| Pay the sellers at other banks | −5 | 0 | −5 |
| **Combined effect** | **−5** | **+5** | **0** |

The last row explains the €5m cash outflow for new lending in [Note 0](2026-12-22-balance-sheet-dynamics.md). We could combine the two events there because we knew where the money went and both steps took place at 15:00.

For the same transaction viewed from both banks' balance sheets, see Figure 2 of the Bank of England's [Money creation in the modern economy](https://www.bankofengland.co.uk/quarterly-bulletin/2014/q1/money-creation-in-the-modern-economy).

## 2. A check on every event

Each row of the table describes an **accounting transformation**. It tells us how much to add to each position when an event occurs. Since assets equal liabilities plus equity both before and after the event, subtracting the two balance sheets gives

$$
\underbrace{\Delta L + \Delta M}_{\text{change in assets}}
=
\underbrace{\Delta D + \Delta B}_{\text{change in liabilities}}
+ \Delta E,
$$

where $L$ is cash, $M$ mortgage principal, $D$ deposits, $B$ borrowing on the line and $E$ equity. A positive entry means the balance increases, on either side of the balance sheet.

Apply this check to the €3m prepayment in Note 0. We know that $\Delta M=-3$. What is the other entry?

- If the borrower pays from another bank, cash rises by €3m. One asset replaces another.
- If the borrower pays from a deposit at Bank A, deposits fall by €3m. Both sides of the balance sheet shrink.

Both versions balance. **The accounting identity can detect a missing entry. It cannot tell us which account the borrower used.**

## 3. Reconstructing Bank A's day

Return to the original case in which all payments settle with other banks. We ignore interest and fees as in Note 0. The first and last rows are balances. Each intervening row gives the changes due to one event.

| Time | Event | Cash | Mortgages | Deposits | Borrowing | Equity |
|---|---|---:|---:|---:|---:|---:|
| 08:00 | **Opening** | **10** | **90** | **80** | **0** | **20** |
| 09:00 | Scheduled principal | +5 | −5 | 0 | 0 | 0 |
| 09:00 | Prepayment | +3 | −3 | 0 | 0 | 0 |
| 12:00 | Withdrawal | −15 | 0 | −15 | 0 | 0 |
| 15:00 | Credit buyers' accounts | 0 | +5 | +5 | 0 | 0 |
| 15:00 | Draw on the line | +2 | 0 | 0 | +2 | 0 |
| 15:00 | Pay sellers | −5 | 0 | −5 | 0 | 0 |
| | **Closing** | **0** | **87** | **65** | **2** | **20** |

Read across a row to check that the event balances. Read down a column to recover the history of a position. For instance, cash reaches €18m at 09:00, falls to €3m at noon and stays there when the buyers' accounts are credited. Bank A draws €2m just before the €5m payment leaves.

Now suppose only €4m goes to other banks. The remaining €1m goes to a seller at Bank A. The bank closes with €66m in deposits and €1m in borrowing. **The same €87m mortgage book is now funded differently.**

## 4. What do we need to remember for tomorrow?

Look again at the two rows at 09:00. We could merge them into a single €8m repayment and recover every closing balance. Could we also recover tomorrow's payments?

Suppose two borrowers each owe €3m. One loan matures tomorrow, the other in ten years, with principal due in full at maturity. Today one borrower prepays in full from another bank.

Whichever borrower prepays, cash rises by €3m and mortgages fall by €3m. If the short loan was repaid, nothing falls due tomorrow. If the long loan was repaid, the bank is still due €3m tomorrow.

The five closing balances tell us the size of the mortgage book. To project tomorrow's payments, the state $X_t$ introduced in Note 0 must also tell us **when the remaining principal falls due**. One way to retain this information is to update the payment schedule of each loan as we book repayments.

How do we construct that schedule from the loan contract in the first place? This is the subject of Note 2.
