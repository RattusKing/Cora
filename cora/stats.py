"""Exact tests, written out rather than pulled in.

Cora has no SciPy dependency and should not grow one for two functions: a wheel that
large is a real cost for a tool people install with `pip install -e .`, and the two tests
here are short enough to read and check by hand. Both are verified against published
worked examples in the test suite rather than against another implementation.
"""

from __future__ import annotations

from math import exp, lgamma


def _log_choose(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1)


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p for the 2x2 table [[a, b], [c, d]].

    Two-sided by the conventional *probability* method: sum the probability of every
    table with the same margins whose probability is no greater than the observed one.
    That is what R's `fisher.test` does, and it is the one a reader is likely to check
    against. Returns 1.0 for an empty or degenerate table, because no row or column
    margin of zero can carry evidence of association.

    Counts must be non-negative; a negative count means the caller built the table wrong
    (double-counting a paper, say) and is a bug rather than a p-value of 1.
    """
    for n in (a, b, c, d):
        if n < 0:
            raise ValueError(f"negative count in a 2x2 table: {(a, b, c, d)}")
    n = a + b + c + d
    row1, row2, col1 = a + b, c + d, a + c
    if n == 0 or row1 == 0 or row2 == 0 or col1 == 0 or (b + d) == 0:
        return 1.0

    # Hypergeometric probability of each table with these margins, indexed by its top-left
    # cell. The observed probability sets the cut-off; floating point makes exact equality
    # unreliable, so allow a relative slack of 1e-9 to keep the test symmetric.
    log_denom = _log_choose(n, col1)

    def log_p(x: int) -> float:
        return _log_choose(row1, x) + _log_choose(row2, col1 - x) - log_denom

    observed = log_p(a)
    lo, hi = max(0, col1 - row2), min(col1, row1)
    total = 0.0
    for x in range(lo, hi + 1):
        lp = log_p(x)
        if lp <= observed + 1e-9 * abs(observed) + 1e-12:
            total += exp(lp)
    # Summing the whole support should be exactly 1; floating point leaves it a few ulps
    # short, and a p-value of 0.9999999999999928 invites a reader to wonder what it means.
    # Clamped only at the top end, so a genuinely tiny p is never rounded to zero.
    return 1.0 if total > 1 - 1e-9 else total


def benjamini_hochberg(pvalues: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg adjusted p-values (q-values), keyed as the input is.

    A topic tests every mechanism in its vocabulary at once - eighteen of them for aging -
    so an unadjusted 0.05 would be expected to turn up a "finding" by chance roughly once
    per run. Reporting a raw p next to eighteen tests is how a tool manufactures
    discoveries; this is the cheapest honest correction.

    Monotonicity is enforced from the largest p downwards, so a q-value is never smaller
    than that of a less significant test.
    """
    if not pvalues:
        return {}
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 1.0
    for rank in range(m, 0, -1):
        key, p = items[rank - 1]
        running = min(running, min(1.0, p * m / rank))
        # Unrounded: every caller compares this to 0.05, and rounding first turned a true
        # q of 0.04996 into exactly 0.05, flipping the row to "not significant". Renderers
        # round when they print.
        out[key] = running
    return out
