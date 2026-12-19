---
date:
    created: 2026-12-19
authors: [xy]
categories: [Quant methods]
tags: [quant methods]
draft: true
slug: ideas
---

# Ideas

Short notes for future posts. Each one is a seed — the direction and the main point, not the full argument.

## Welch t test

The two-sample t test with unknown and unequal variances; a natural follow-up to [Unpacking the n-1 in the t test](../2025-07-23-ttest.md), which only covers the pooled equal-variance case.

Main point: the Welch statistic has the same shape as the pooled t statistic, but its denominator is a weighted sum of two independent scaled chi-squares, not a single one. So it is **not** exactly Student-t — the Welch–Satterthwaite degrees of freedom are a moment-matching approximation (exact only when the two population variances are equal). Sketch the statistic, the approximation, and where it breaks down.

## Unit root testing for autoregression

Follow-up to the AR(1) asymptotic-distribution note: move from the limit theory to the tests.

Direction: why the Dickey-Fuller distribution is non-standard, what changes when an intercept or trend is added, how AR(p) reduces to a vector form, and what a unit root even means for a VAR. Keep it as a map of the questions (the original draft's list is a good outline).

## F tests

A walk-through of the F distribution as a ratio of two scaled chi-squares and where the F test shows up.

Main point: the same ratio unifies three things that look different — equality of two variances (Gaussian case), ANOVA (equality of means across groups), and comparing nested regression models. Note where the Gaussian assumption matters and how the large-sample case behaves.

## Luxembourg school options

Notes for a practical "how to choose a school in Luxembourg" piece.

Direction: the state international schools (6+1, ESL1/ESL2), private subsidised options (Sainte-Sophie, Vauban), catchment areas and language sections, starting ages, deadlines (spots go in March), conditional enrolment outside the home commune, and the long-term tracks (Athénée, LGL, LML). Written as a parent's checklist, not a ranking.
