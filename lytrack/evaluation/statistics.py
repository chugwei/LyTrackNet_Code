"""Statistics of the paper: percentile bootstrap over trees (Sec. IV-A3, IV-C1, IV-C3) and the exact
two-sided Wilcoxon signed-rank test (Sec. IV-C3)."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from lytrack.evaluation.counting import counting_errors

LOW_PERCENTILE, HIGH_PERCENTILE = 2.5, 97.5  # bounds of the 95% interval


def _resample_indices(n: int, samples: int, seed: int) -> np.ndarray:
    """Row ``b`` holds the tree indices of resample ``b``: ``samples`` rows of ``n`` draws from ``range(n)``.

    One draw of ``default_rng(seed)`` followed by ``integers(0, n, size=(samples, n))``; keep it as
    it is so that the intervals match those of the paper.
    """
    if n < 1:
        raise ValueError("bootstrapping needs at least one tree")
    if samples < 1:
        raise ValueError("samples must be a positive number of resamples")
    return np.random.default_rng(seed).integers(0, n, size=(samples, n))


def _interval(values: np.ndarray, indices: np.ndarray) -> Tuple[float, float, float]:
    """Mean of ``values`` and the 2.5% and 97.5% percentiles of the resampled means."""
    means = values[indices].mean(axis=1)
    low, high = np.percentile(means, [LOW_PERCENTILE, HIGH_PERCENTILE])
    return float(values.mean()), float(low), float(high)


def bootstrap_interval(values, samples: int = 100000, seed: int = 2026) -> Tuple[float, float, float]:
    """Mean of the per-tree ``values`` and its 95% percentile bootstrap interval, ``(mean, low, high)``.

    Trees are resampled with replacement ``samples`` times (100,000 in the paper) in the order the
    values are given; ``low`` and ``high`` are the 2.5% and 97.5% percentiles of the resampled means.
    ``mean`` is the mean of ``values`` itself. The index matrix takes ``8 * samples * n`` bytes,
    8 MB for ten trees.
    """
    x = np.asarray(list(values), dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("values must be a non-empty flat sequence of per-tree numbers")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite")
    return _interval(x, _resample_indices(x.size, samples, seed))


def paired_bootstrap(reference, method_a, method_b, samples: int = 100000, seed: int = 2026) -> Dict[str, float]:
    """Bootstrap the MAPE of two counting methods and their paired difference over the same trees.

    ``reference``, ``method_a`` and ``method_b`` map a tree to a count. Trees are taken in the
    natural order of their names (:func:`lytrack.evaluation.counting.tree_order`) and every resample
    draws them once and applies the draw to both methods, so the difference is paired. Returns
    ``mape_a``, ``mape_b`` and their intervals (``mape_a_low``, ``mape_a_high``, ``mape_b_low``,
    ``mape_b_high``), ``mean_delta = mean(ape_b - ape_a)`` in percentage points with
    ``delta_low``, ``delta_high`` (positive: ``method_a`` is the more accurate one), and ``mae_a``, ``mae_b``.
    """
    errors_a = counting_errors(method_a, reference)
    errors_b = counting_errors(method_b, reference)
    trees = list(errors_a)  # both were built in the same natural tree order
    ape_a = np.array([errors_a[tree]["ape"] for tree in trees])
    ape_b = np.array([errors_b[tree]["ape"] for tree in trees])
    mae_a = sum(errors_a[tree]["abs_error"] for tree in trees) / len(trees)  # Eq. (16)
    mae_b = sum(errors_b[tree]["abs_error"] for tree in trees) / len(trees)  # Eq. (16)
    indices = _resample_indices(len(trees), samples, seed)
    mape_a, a_low, a_high = _interval(ape_a, indices)
    mape_b, b_low, b_high = _interval(ape_b, indices)
    mean_delta, delta_low, delta_high = _interval(ape_b - ape_a, indices)
    return {
        "mape_a": mape_a,
        "mape_a_low": a_low,
        "mape_a_high": a_high,
        "mape_b": mape_b,
        "mape_b_low": b_low,
        "mape_b_high": b_high,
        "mean_delta": mean_delta,
        "delta_low": delta_low,
        "delta_high": delta_high,
        "mae_a": mae_a,
        "mae_b": mae_b,
    }


def _subset_sum_counts(n: int) -> np.ndarray:
    """``counts[s]``: number of subsets of the ranks ``{1, ..., n}`` that sum to ``s``.

    Under the null hypothesis every sign pattern is equally likely, so ``counts / 2**n`` is the exact
    distribution of W+, the sum of the ranks of the positive differences.
    """
    counts = np.zeros(n * (n + 1) // 2 + 1)
    counts[0] = 1.0
    filled = 0  # sums 0..filled are reachable with the ranks handled so far
    for rank in range(1, n + 1):
        counts[rank:rank + filled + 1] += counts[:filled + 1].copy()
        filled += rank
    return counts


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """1-based ranks; tied values share the average of their ranks."""
    unique, repeats = np.unique(values, return_counts=True)
    last = np.cumsum(repeats)  # rank of the last member of each group of tied values
    first = last - repeats + 1  # rank of its first member
    return ((first + last) / 2.0)[np.searchsorted(unique, values)]


def wilcoxon_exact(deltas) -> Dict[str, float]:
    """Exact two-sided Wilcoxon signed-rank test on the paired differences ``deltas``.

    Returns ``{"p": two-sided exact p-value, "n": number of differences that are not zero,
    "all_same_sign": 1.0 when every difference has the same sign, else 0.0}``.

    Zero differences are dropped and the ranks of ``|d|`` are averaged over ties. With ``w`` the sum
    of the ranks of the positive differences, ``p = min(1, 2 * min(P(W+ >= floor(w)), P(W+ <= ceil(w))))``
    from the exact null distribution (``2**n`` equally likely sign patterns), the convention of
    ``scipy.stats.wilcoxon(..., method="exact")``. With ``n`` same-sign differences this is ``2 / 2**n``.
    """
    d = np.asarray(list(deltas), dtype=float)
    if d.ndim != 1:
        raise ValueError("deltas must be a flat sequence of paired differences")
    if d.size and not np.all(np.isfinite(d)):
        raise ValueError("deltas must be finite")
    d = d[d != 0]
    n = int(d.size)
    if n == 0:
        return {"p": 1.0, "n": 0.0, "all_same_sign": 0.0}
    w_plus = float(_average_ranks(np.abs(d))[d > 0].sum())
    pmf = _subset_sum_counts(n) / 2.0 ** n
    cdf = np.cumsum(pmf)  # cdf[s] = P(W+ <= s)
    survival = np.cumsum(pmf[::-1])[::-1]  # survival[s] = P(W+ >= s)
    lower, upper = cdf[math.ceil(w_plus)], survival[math.floor(w_plus)]
    p = min(1.0, max(0.0, 2.0 * min(lower, upper)))
    return {
        "p": float(p),
        "n": float(n),
        "all_same_sign": 1.0 if (d > 0).all() or (d < 0).all() else 0.0,
    }
