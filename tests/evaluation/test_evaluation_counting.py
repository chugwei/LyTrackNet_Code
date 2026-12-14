"""Counting metrics, Eqs. (15)-(17), and the processing speed on hand-computed trees."""
import pytest

from lytrack import evaluation

# The ten videos of Sec. IV-C1: manual count and LyTrackNet count, in video order.
REFERENCE = [513, 143, 198, 433, 144, 132, 199, 547, 412, 250]
LYTRACKNET = [528, 135, 210, 440, 154, 123, 209, 553, 401, 264]
TREES = [f"Video_{i}" for i in range(1, 11)]


def test_counting_errors_hand_example():
    errors = evaluation.counting_errors({"a": 110, "b": 45, "c": 200}, {"a": 100, "b": 50, "c": 200})
    # a: over by 10 of 100 -> 10 %; b: under by 5 of 50 -> 10 %; c: exact
    assert errors["a"] == pytest.approx({"reference": 100, "predicted": 110, "abs_error": 10,
                                         "signed_error": 10, "ape": 10})
    assert errors["b"] == pytest.approx({"reference": 50, "predicted": 45, "abs_error": 5,
                                         "signed_error": -5, "ape": 10})
    assert errors["c"] == pytest.approx({"reference": 200, "predicted": 200, "abs_error": 0,
                                         "signed_error": 0, "ape": 0})


def test_summary_is_the_mean_over_trees():
    summary = evaluation.counting_summary(evaluation.counting_errors({"a": 110, "b": 45, "c": 200},
                                                                     {"a": 100, "b": 50, "c": 200}))
    assert set(summary) == {"mape", "mae", "me"}
    assert summary["mape"] == pytest.approx((10 + 10 + 0) / 3)  # Eq. (15)
    assert summary["mae"] == pytest.approx((10 + 5 + 0) / 3)  # Eq. (16)
    assert summary["me"] == pytest.approx((10 - 5 + 0) / 3)  # Eq. (17), positive = overcounting
    # not the errors summed first and divided by the total reference count
    assert summary["mape"] != pytest.approx(100 * summary["mae"] / 350)


def test_ten_videos_match_the_paper():
    predicted = dict(zip(TREES, LYTRACKNET))
    reference = dict(zip(TREES, REFERENCE))
    errors = evaluation.counting_errors(predicted, reference)
    assert list(errors) == TREES  # natural order: Video_2 before Video_10
    signed = [15, -8, 12, 7, 10, -9, 10, 6, -11, 14]  # LyTrackNet - manual, by hand
    assert [errors[tree]["signed_error"] for tree in TREES] == signed
    summary = evaluation.counting_summary(errors)
    assert summary["me"] == pytest.approx(46 / 10)  # +4.60
    assert summary["mae"] == pytest.approx(102 / 10)  # 10.20 fruits
    mape = 100 * (15 / 513 + 8 / 143 + 12 / 198 + 7 / 433 + 10 / 144 + 9 / 132 + 10 / 199 + 6 / 547
                  + 11 / 412 + 14 / 250) / 10
    assert summary["mape"] == pytest.approx(mape)
    assert round(summary["mape"], 2) == 4.44  # average MAPE, Sec. IV-C1
    # the order of the dictionaries does not matter
    backwards = evaluation.counting_errors(dict(reversed(list(predicted.items()))),
                                           dict(reversed(list(reference.items()))))
    assert evaluation.counting_summary(backwards) == pytest.approx(summary)


@pytest.mark.parametrize("predicted, reference, message", [
    ({"a": 1}, {"a": 1, "b": 2}, r"missing in predicted: \['b'\]"),
    ({"a": 1, "c": 3}, {"a": 1, "b": 2}, r"not in reference: \['c'\]"),
    ({"a": 1}, {"a": 0}, "must be positive"),
    ({"a": 1}, {}, "at least one tree"),
])
def test_counting_errors_rejects_inconsistent_trees(predicted, reference, message):
    with pytest.raises(ValueError, match=message):
        evaluation.counting_errors(predicted, reference)


def test_summary_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        evaluation.counting_summary({})


def test_fps_from_an_injected_clock():
    ticks = iter([0.0, 0.5, 0.5, 0.75, 0.75, 1.0])
    timer = evaluation.FrameTimer(lambda: next(ticks))
    for _ in range(3):
        with timer.frame():
            pass
    assert timer.seconds == [0.5, 0.25, 0.25]
    assert evaluation.sequence_fps(timer.seconds) == pytest.approx(3.0)  # 3 frames in 1.0 s
    assert timer.fps == pytest.approx(3.0)
    # not the mean of the per-frame rates, which would be (2 + 4 + 4) / 3
    assert timer.fps != pytest.approx((2 + 4 + 4) / 3)


def test_fps_edge_cases():
    assert evaluation.sequence_fps([]) == 0.0
    assert evaluation.mean_fps([19.0, 21.0]) == pytest.approx(20.0)
    with pytest.raises(ValueError):
        evaluation.mean_fps([])
