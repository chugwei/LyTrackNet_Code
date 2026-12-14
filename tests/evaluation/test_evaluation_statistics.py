"""Percentile bootstrap over trees and the exact Wilcoxon signed-rank test, against hand values and the figures of the paper."""
import numpy as np
import pytest

from lytrack import evaluation

# Ten videos of Sec. IV-C1 and IV-C3, in video order: manual count, LyTrackNet count, and the
# absolute count error of DeepOCSort.
REFERENCE = [513, 143, 198, 433, 144, 132, 199, 547, 412, 250]
LYTRACKNET = [528, 135, 210, 440, 154, 123, 209, 553, 401, 264]
DEEPOCSORT_ABSOLUTE = [20, 9, 13, 11, 12, 10, 11, 9, 13, 18]
TREES = [f"Video_{i}" for i in range(1, 11)]

LYTRACKNET_APE = 100 * np.abs(np.array(LYTRACKNET) - np.array(REFERENCE)) / np.array(REFERENCE)
PAIRED_DIFFERENCE = 100 * (np.array(DEEPOCSORT_ABSOLUTE) - np.abs(np.array(LYTRACKNET) - np.array(REFERENCE))) \
    / np.array(REFERENCE)


def ten_trees():
    """``{tree: count}`` for the manual count, LyTrackNet and DeepOCSort (its error taken as an overcount)."""
    reference = dict(zip(TREES, REFERENCE))
    lytracknet = dict(zip(TREES, LYTRACKNET))
    deepocsort = {tree: r + e for tree, r, e in zip(TREES, REFERENCE, DEEPOCSORT_ABSOLUTE)}
    return reference, lytracknet, deepocsort


def test_bootstrap_interval_matches_the_paper():
    # bootstrap over the trees (seed 2026, 100,000 resamples), at full precision:
    #     MAPE 4.435016338104642 [3.127749829157022 5.666903844047456]
    assert evaluation.bootstrap_interval(LYTRACKNET_APE) == pytest.approx(
        (4.435016338104642, 3.127749829157022, 5.666903844047456), rel=1e-12)
    mean, low, high = evaluation.bootstrap_interval(list(LYTRACKNET_APE))
    assert round(mean, 2) == 4.44 and (round(low, 2), round(high, 2)) == (3.13, 5.67)  # Sec. IV-C1


def test_paired_bootstrap_matches_the_paper():
    reference, lytracknet, deepocsort = ten_trees()
    result = evaluation.paired_bootstrap(reference, lytracknet, deepocsort)
    assert set(result) == {"mape_a", "mape_a_low", "mape_a_high", "mape_b", "mape_b_low", "mape_b_high",
                           "mean_delta", "delta_low", "delta_high", "mae_a", "mae_b"}
    assert (result["mape_a"], result["mape_a_low"], result["mape_a_high"]) == pytest.approx(
        (4.435016338104642, 3.127749829157022, 5.666903844047456), rel=1e-12)
    # paired difference: 0.8385657774567712 [0.6282020412136669 1.080855353697964]
    assert (result["mean_delta"], result["delta_low"], result["delta_high"]) == pytest.approx(
        (0.8385657774567712, 0.6282020412136669, 1.080855353697964), rel=1e-12)
    assert result["mape_b"] == pytest.approx(100 * (20 / 513 + 9 / 143 + 13 / 198 + 11 / 433 + 12 / 144 + 10 / 132
                                                    + 11 / 199 + 9 / 547 + 13 / 412 + 18 / 250) / 10)
    assert (result["mae_a"], result["mae_b"]) == pytest.approx((10.2, 12.6))  # Sec. IV-C3
    assert round(result["mean_delta"], 2) == 0.84  # 0.84 percentage points, 95% CI 0.63--1.08
    assert (round(result["delta_low"], 2), round(result["delta_high"], 2)) == (0.63, 1.08)


def test_paired_bootstrap_hand_example_and_pairing():
    reference = {"t1": 100, "t2": 200, "t3": 50, "t4": 10}
    method_a = {"t1": 90, "t2": 220, "t3": 50, "t4": 11}  # absolute errors 10, 20, 0, 1
    method_b = {"t1": 120, "t2": 180, "t3": 40, "t4": 8}  # absolute errors 20, 20, 10, 2
    result = evaluation.paired_bootstrap(reference, method_a, method_b)
    assert result["mape_a"] == pytest.approx((10 + 10 + 0 + 10) / 4)
    assert result["mape_b"] == pytest.approx((20 + 10 + 20 + 20) / 4)
    assert result["mae_a"] == pytest.approx(31 / 4) and result["mae_b"] == pytest.approx(52 / 4)
    # positive difference: method_a is the more accurate one on every tree
    assert result["mean_delta"] == pytest.approx((10 + 0 + 20 + 10) / 4)
    assert 0 < result["delta_low"] < result["delta_high"]
    # one draw of the trees serves both methods: each interval is the interval bootstrap_interval
    # computes for the same seed on the corresponding per-tree values
    assert (result["mape_a"], result["mape_a_low"], result["mape_a_high"]) == pytest.approx(
        evaluation.bootstrap_interval([10, 10, 0, 10]))
    assert (result["mape_b"], result["mape_b_low"], result["mape_b_high"]) == pytest.approx(
        evaluation.bootstrap_interval([20, 10, 20, 20]))
    assert (result["mean_delta"], result["delta_low"], result["delta_high"]) == pytest.approx(
        evaluation.bootstrap_interval([10, 0, 20, 10]))
    # swapping the methods negates the difference and exchanges the two MAPEs
    swapped = evaluation.paired_bootstrap(reference, method_b, method_a)
    assert swapped["mean_delta"] == pytest.approx(-result["mean_delta"])
    assert (swapped["mape_a"], swapped["mape_b"]) == pytest.approx((result["mape_b"], result["mape_a"]))
    assert swapped["delta_low"] == pytest.approx(-result["delta_high"])
    assert swapped["delta_high"] == pytest.approx(-result["delta_low"])


def test_paired_bootstrap_does_not_depend_on_dictionary_order():
    reference, lytracknet, deepocsort = ten_trees()
    forward = evaluation.paired_bootstrap(reference, lytracknet, deepocsort)
    backward = evaluation.paired_bootstrap(dict(reversed(list(reference.items()))),
                                           dict(reversed(list(deepocsort.items()))),
                                           dict(reversed(list(lytracknet.items()))))
    assert (backward["mape_b"], backward["mape_a"]) == pytest.approx((forward["mape_a"], forward["mape_b"]))
    assert (backward["delta_low"], backward["delta_high"]) == pytest.approx(
        (-forward["delta_high"], -forward["delta_low"]))


def test_bootstrap_interval_properties():
    assert evaluation.bootstrap_interval([4.0] * 9) == (4.0, 4.0, 4.0)  # no spread: a point
    assert evaluation.bootstrap_interval([3.0]) == (3.0, 3.0, 3.0)  # one tree: a point
    assert evaluation.bootstrap_interval([3.0, 7.0])[0] == 5.0  # the mean is the mean of the values
    wide = evaluation.bootstrap_interval([0.0, 10.0], samples=4000, seed=5)
    narrow = evaluation.bootstrap_interval([4.0, 6.0], samples=4000, seed=5)
    assert wide[1] < 5.0 < wide[2]
    # same seed, same trees: the resamples are the same and the values are scaled by 0.2 around 5
    assert (narrow[1], narrow[2]) == pytest.approx((5 + 0.2 * (wide[1] - 5), 5 + 0.2 * (wide[2] - 5)))
    assert evaluation.bootstrap_interval([0.0, 10.0], samples=4000, seed=5) == wide  # reproducible
    # with two trees a quarter of the resamples holds the low value twice: the interval is the whole range
    assert wide[1:] == (0.0, 10.0)
    spread = [float(value) for value in range(10)]
    assert evaluation.bootstrap_interval(spread, samples=4000, seed=5)[1:] != \
        evaluation.bootstrap_interval(spread, samples=4000, seed=6)[1:]  # the seed drives the resamples


def test_bootstrap_rejects_bad_input():
    with pytest.raises(ValueError):
        evaluation.bootstrap_interval([])
    with pytest.raises(ValueError):
        evaluation.bootstrap_interval([1.0, 2.0], samples=0)


def test_wilcoxon_ten_same_sign_trees():
    result = evaluation.wilcoxon_exact(PAIRED_DIFFERENCE)
    assert result["n"] == 10.0 and result["all_same_sign"] == 1.0
    # both extreme sign patterns out of 2^10, not the normal approximation (about 0.006)
    assert result["p"] == 2 / 1024
    assert round(result["p"], 3) == 0.002  # Sec. IV-C3


def test_wilcoxon_hand_examples():
    # ranks 1, 2, 3, 4: W+ = 6 over the 16 sign patterns; P(W+ <= 6) = 10/16, P(W+ >= 6) = 7/16
    assert evaluation.wilcoxon_exact([1, 2, 3, -4]) == {"p": 0.875, "n": 4.0, "all_same_sign": 0.0}
    # all magnitudes tied: every rank is 2.5, W+ = 7.5, three of four differences positive
    # P(W+ >= 7) = 5/16 and P(W+ <= 8) = 14/16 over the 16 patterns
    assert evaluation.wilcoxon_exact([2, -2, 2, 2]) == {"p": 0.625, "n": 4.0, "all_same_sign": 0.0}
    # zero differences are dropped: two positive differences, p = 2 * 1/4
    assert evaluation.wilcoxon_exact([0, 3, 3]) == {"p": 0.5, "n": 2.0, "all_same_sign": 1.0}
    assert evaluation.wilcoxon_exact([0, 0]) == {"p": 1.0, "n": 0.0, "all_same_sign": 0.0}
    assert evaluation.wilcoxon_exact([5]) == {"p": 1.0, "n": 1.0, "all_same_sign": 1.0}


def test_wilcoxon_symmetry_and_monotonicity():
    signs = [1, 2, 3, -4]
    flipped = [-value for value in signs]
    assert evaluation.wilcoxon_exact(flipped)["p"] == evaluation.wilcoxon_exact(signs)["p"]
    assert evaluation.wilcoxon_exact([3, -4, 1, 2])["p"] == evaluation.wilcoxon_exact(signs)["p"]
    # one more difference in the prevailing direction halves the p-value
    assert evaluation.wilcoxon_exact([1, 2, 3])["p"] == 0.25
    assert evaluation.wilcoxon_exact([1, 2, 3, 4])["p"] == 0.125
    assert evaluation.wilcoxon_exact([1, 2, 3, -4])["p"] > evaluation.wilcoxon_exact([1, 2, 3])["p"]


def test_wilcoxon_matches_scipy_exact():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(0)
    samples = [rng.normal(size=n) for n in (1, 2, 5, 8, 15, 30) for _ in range(4)]
    samples += [[1, -1, 2], [2, -2, 2, 2], [0, 3, 3], [1.5, 1.5, -0.5, 0, 2, -2]]  # ties and zeros
    for deltas in samples:
        expected = stats.wilcoxon(deltas, alternative="two-sided", method="exact").pvalue
        assert evaluation.wilcoxon_exact(deltas)["p"] == pytest.approx(expected, rel=1e-12)


def test_wilcoxon_rejects_bad_input():
    with pytest.raises(ValueError):
        evaluation.wilcoxon_exact([1.0, float("nan")])
