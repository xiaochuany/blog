"""Reproduce BSD Note 6 with Python 3.10+ and the standard library.

Run python simulation.py for the summary, or python simulation.py --csv
to write the twelve baseline paths to standard output. Amounts in the
ledger are EUR millions. Probabilities are illustrative, not estimates.
"""

import csv
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction as F
from itertools import product


@dataclass(frozen=True)
class Path:
    prepayment: str
    withdrawal: int
    receipt_hour: int
    probability: F
    cash: int
    mortgages: int
    deposits: int
    borrowing: int
    peak_draw: int

    def overnight_nii(self):
        """One day's accrual, in euros. Cash earns zero."""
        return (0.04*self.mortgages - 0.02*self.deposits - 0.05*self.borrowing) * 1e6/360

    def eve(self, y):
        """Closing run-off value in EUR millions, using simple zero rates."""
        # All mortgages start fresh accrual periods at the close.
        assets = (
            self.cash
            + 3*(1 + 0.04/360)/(1 + y/360)   # short loan
            + 5.10/(1 + y/4) + 5.05/(1 + y/2)  # Note 2
            + 74*1.04/(1 + y)   # remaining 69 plus 5 of new lending
        )
        if self.prepayment == "none":
            # Ten-year bullet, 4% annual coupon, no further early exercise.
            assets += sum(3*0.04/(1 + y*t) for t in range(1, 11)) + 3/(1 + 10*y)
        liabilities = self.deposits + self.borrowing*(1 + 0.05/360)/(1 + y/360)
        return assets - liabilities


def project(prepayment, withdrawal, receipt_hour, probability):
    """Find the smallest sufficient line by allowing all necessary draws."""
    cash, mortgages, deposits, borrowing, peak = 10, 90, 80, 0, 0
    for hour in (9, 12, 15, 16):
        if hour == 9 and prepayment == "internal":
            mortgages -= 3
            deposits -= 3
        if hour == receipt_hour:
            receipt = 5 + (3 if prepayment == "external" else 0)
            cash += receipt
            mortgages -= receipt
            repayment = min(cash, borrowing)
            cash -= repayment
            borrowing -= repayment
        if hour in (12, 15):
            payment = withdrawal if hour == 12 else 5
            draw = max(payment - cash, 0)
            borrowing += draw
            peak = max(peak, borrowing)
            cash += draw - payment
            if hour == 12:
                deposits -= withdrawal
            else:
                mortgages += payment
        assert cash + mortgages == deposits + borrowing + 20
        assert min(cash, mortgages, deposits, borrowing) >= 0
    return Path(prepayment, withdrawal, receipt_hour, probability,
                cash, mortgages, deposits, borrowing, peak)


def scenarios(joint=F(4, 100)):
    """Change P(large withdrawal AND late receipt), holding marginals fixed."""
    large, late = F(40, 100), F(10, 100)
    weights = {(15, 16): joint, (15, 9): large - joint,
               (12, 16): late - joint, (12, 9): 1 - large - late + joint}
    if min(weights.values()) < 0:
        raise ValueError("Infeasible joint probability")
    modes = {"none": F(75, 100), "internal": F(5, 100), "external": F(20, 100)}
    paths = [project(mode, w, hour, p*q)
             for (mode, p), ((w, hour), q) in product(modes.items(), weights.items())
             if p*q > 0]
    assert sum(s.probability for s in paths) == 1
    return paths


def summary(paths):
    distribution = defaultdict(F)
    for s in paths:
        distribution[s.peak_draw] += s.probability
    cumulative = F(0)
    limits = {}
    print("Line (EUR m)   Probability   Coverage")
    for k, p in sorted(distribution.items()):
        cumulative += p
        print(f"{k:12}   {float(p):11.1%}   {float(cumulative):8.1%}")
        for target in (95, 99):
            if cumulative >= F(target, 100):
                limits.setdefault(target, k)
    print("Minimum limits (EUR m) by coverage target (%):", limits)


def main():
    paths = scenarios()
    if sys.argv[1:] == ["--csv"]:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow([*asdict(paths[0]), "nii_eur", "eve_4pct_m", "eve_5pct_m"])
        for s in paths:
            row = asdict(s)
            row["probability"] = float(s.probability)
            writer.writerow([*row.values(), f"{s.overnight_nii():.2f}",
                             f"{s.eve(0.04):.6f}", f"{s.eve(0.05):.6f}"])
        return
    print("Independent inputs")
    summary(paths)
    print("\nEvery late receipt coincides with a large withdrawal")
    summary(scenarios(F(10, 100)))
    print("\nEarly receipt, EUR 15m withdrawal")
    for s in paths:
        if s.receipt_hour == 9 and s.withdrawal == 15:
            print(f"{s.prepayment:10} NII EUR {s.overnight_nii():,.2f}, "
                  f"EVE (EUR m) {s.eve(0.04):.6f} -> {s.eve(0.05):.6f}")


if __name__ == "__main__":
    main()
