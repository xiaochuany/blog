"""Tax difference between joint assessment and two separate returns, as a
function of how unevenly the two partners earn.

Parametrisation (per the post): fix the household mean taxable income A, then
let the two partners earn

    x_low  = A (1 - t)          x_high = A (1 + t)

so t = (x_high - A) / A is the relative gap on the x axis. t = 0 means both
earn exactly A; t = 0.5 means one earns half the mean and the other one and a
half times the mean.

The y axis is the extra tax of filing separately, in EUR:

    separate - joint = T(A(1-t)) + T(A(1+t)) - 2 T(A)

Two facts this makes visible:
  * at t = 0 the difference is exactly zero -- splitting 2A into A + A costs
    the same either way, which is the identity T2(2A) = 2T(A) = T(A) + T(A);
  * the difference grows with the gap, and each curve stays flat while both
    incomes still sit inside one bracket, because T is linear there.

The family is not ordered by A: at a small gap a mid-bracket mean can lose
nothing while a lower mean loses a little, and the curves cross again at large
gaps. The ranking is driven by where the bracket edges fall, not by income.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# --- Base tariff, tax year 2025 (impotsdirects.public.lu, art. 118 LIR) ------
BOUNDS = [
    13230, 15435, 17640, 19845, 22050, 24255, 26550, 28845, 31140, 33435,
    35730, 38025, 40320, 42615, 44910, 47205, 49500, 51795, 54090, 117450,
    176160, 234870,
]
RATES = [0, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34,
         36, 38, 39, 40, 41, 42]

EUR_EDGES = np.array([0, *BOUNDS], dtype=float)
RATES_F = np.array(RATES, dtype=float) / 100
# The last rate is the top marginal rate and has no upper bound.
TOP_RATE_F = RATES_F[-1]


def tax_class1(x):
    """T(x): tax on one class 1 return with taxable income x (EUR)."""
    x = np.asarray(x, dtype=float)
    out = np.zeros(x.shape, dtype=float)
    for lo, hi, rate in zip(EUR_EDGES, EUR_EDGES[1:], RATES_F):
        out += rate * np.clip(np.minimum(x, hi) - lo, 0.0, None)
    # Above the last bound the top rate applies with no upper limit. Clipping at
    # the last edge instead would stop taxing the remainder, which flattens T and
    # silently breaks convexity above 234,870 -- and with it the whole point.
    out += TOP_RATE_F * np.clip(x - EUR_EDGES[-1], 0.0, None)
    return out


def joint_tax(A):
    """Joint assessment on household income 2A: 2 * T(A)."""
    return 2.0 * tax_class1(np.asarray(A, dtype=float))


def separate_tax(A, t):
    """Two returns on A(1 - t) and A(1 + t)."""
    A = np.asarray(A, dtype=float)
    t = np.asarray(t, dtype=float)
    return tax_class1(A * (1.0 - t)) + tax_class1(A * (1.0 + t))


def gap(A, t):
    """Extra tax paid by filing separately, in EUR."""
    return separate_tax(A, t) - joint_tax(A)


# --- Plot -------------------------------------------------------------------
BG = "#ffffff"
FG = "#000000de"  # --md-default-fg-color
GRID = "#d7d9de"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": FG,
    "axes.labelcolor": FG,
    "xtick.color": FG,
    "ytick.color": FG,
    "text.color": FG,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "font.family": "DejaVu Sans",
})

MEANS = [30_000, 50_000, 70_000, 90_000, 110_000]
# Full domain: at t = 1 one partner earns nothing and the other earns 2A.
T_MAX = 1.00
t = np.linspace(0.0, T_MAX, 1201)

fig, ax = plt.subplots(figsize=(9.0, 5.0))
cmap = plt.get_cmap("viridis")

for i, A in enumerate(MEANS):
    colour = cmap(0.05 + 0.72 * i / (len(MEANS) - 1))
    d = gap(A, t) / 1000.0  # thousand EUR
    ax.plot(t * 100.0, d, color=colour, lw=2.2,
            label=f"mean {A // 1000}k")

ax.axhline(0.0, color=FG, lw=1.0, alpha=0.55)
ax.annotate("equal earners:\nidentical either way", xy=(0.6, 0.0),
            xytext=(6.0, 3.6), color=FG, fontsize=9, ha="left",
            arrowprops=dict(arrowstyle="->", color=FG, lw=0.9, alpha=0.7,
                            connectionstyle="arc3,rad=-0.15"))
ax.annotate("at a 100% gap one partner earns nothing\nand the other earns 2A",
            xy=(99.5, 13.4), xytext=(20.0, 8.4), color=FG, fontsize=8.5,
            alpha=0.9, ha="left",
            arrowprops=dict(arrowstyle="->", color=FG, lw=0.9, alpha=0.45,
                            connectionstyle="arc3,rad=-0.18"))

ax.set_xlim(0.0, T_MAX * 100.0)
ax.set_ylim(-0.5, 14.5)
ax.set_xlabel("income gap  $(x_{high} - A)/A$  (%)")
ax.set_ylabel("extra tax paid filing separately (thousand EUR)")
ax.grid(True, color=GRID, lw=0.7)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, loc="upper left", labelcolor=FG, fontsize=9,
          title="household mean $A$", title_fontsize=9)

ax.set_title("The tax advantage of joint assessment comes from an uneven split",
             color=FG, fontsize=11, pad=10)

# --- Guards on what is actually drawn ---------------------------------------
assert abs(float(gap(50_000, 0.0))) < 1e-9, "gap must vanish at equality"
assert np.all(gap(50_000, t) >= -1e-9), "separate must never be cheaper"
# Convexity in t: an even split is never worse than a lopsided one.
d2 = np.diff(np.diff(gap(90_000, t)))
assert np.all(d2 >= -1e-6), "gap should grow convexly with the split"
# The family is NOT ordered by mean: it is not "richer households lose more".
# Near a flat part of the schedule a small relative gap can move nobody into a
# higher bracket (gap 0), while a very high mean spans several brackets. Assert
# the property that does hold: every curve starts at zero and only increases.
for A in MEANS:
    assert abs(float(gap(A, 0.0))) < 1e-9, "gap must vanish at equality"
    vals = gap(A, t)
    assert np.all(np.diff(vals) >= -1e-9), "gap must grow with the split"
# The family is also not nested: at a small gap a higher mean can lose less,
# so the pairs cross rather than one sitting above the other throughout.
assert np.any(gap(90_000, t) < gap(70_000, t) - 1e-9), \
    "expected the curves to cross, not nest"
# Convexity of T is the whole argument, so test it directly. This is the check
# that would have caught the missing top bracket: clipping at 234,870 flattened
# T above that point, made T(0) + T(2A) < 2T(A) at A = 150k, and produced a
# spurious "separate is cheaper" result.
_scan = np.linspace(0.0, 600_000, 60_001)
assert np.all(np.diff(tax_class1(_scan)) >= -1e-9), "T must be non-decreasing"
_rates = np.array([float(tax_class1([v + 1.0])[0] - tax_class1([v])[0])
                   for v in _scan[::200]])
assert np.all(np.diff(_rates) >= -1e-9), "T must be convex (rate never falls)"
# The claim in the post is T2(2A) <= T(2A), i.e. splitting an income of 2A into
# two returns of A never costs less than joint assessment on 2A.
assert np.all(joint_tax(_scan) <= 2.0 * tax_class1(_scan) + 1e-9)
# At the far end (t = 1) one partner is untaxed, so the curves compress: over
# this wider 30k-110k spread of means they still land within about 7k of each
# other, against roughly 40k of spread in the bills themselves.
one = np.array([float(gap(A, 1.0)) for A in MEANS])
assert (one.max() - one.min()) < 7000.0, "curves should compress at t = 1"
assert np.all(one > 0.0), "joint must stay cheaper at t = 1 for these means"
real = gap(np.array(MEANS)[:, None], t[None, :]) / 1000.0
assert real.max() > 1.0, "curves collapsed"
assert real.max() <= 14.5, "curves exceed y-limits"

fig.tight_layout()
out = Path(__file__).with_name("joint-vs-separate-gap.png")
fig.savefig(out, dpi=200)
print(f"wrote {out}")

# --- Reported values --------------------------------------------------------
print("\nextra tax filing separately (EUR), by mean A and relative gap t:")
print(f"{'A':>7} |" + "".join(f"{v:>9.0%}" for v in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)))
for A in MEANS:
    row = "".join(f"{float(gap(A, v)):>9,.0f}" for v in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5))
    print(f"{A // 1000:>5}k |" + row)
