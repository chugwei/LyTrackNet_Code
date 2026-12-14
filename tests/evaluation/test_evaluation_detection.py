"""Detection summary of Sec. IV-A3: fractions in, percent out, confidence 0.25."""
import pytest

from lytrack import evaluation

# LyFocusDet in Tables tab:ablation and tab:detection: P 92.10, R 91.86, mAP@0.5 95.72, mAP@0.5:0.95 72.31
VALIDATE_RESULT = {"precision": 0.9210, "recall": 0.9186, "map50": 0.9572, "map5095": 0.7231, "speed_fps": 20.53}


def test_detection_summary_converts_to_percent():
    summary = evaluation.detection_summary(VALIDATE_RESULT)
    assert summary == pytest.approx({"precision": 92.10, "recall": 91.86, "map50": 95.72,
                                     "map5095": 72.31, "speed_fps": 20.53})


def test_detection_summary_accepts_the_stated_confidence():
    assert evaluation.detection_summary(dict(VALIDATE_RESULT, conf=0.25)) == pytest.approx(
        evaluation.detection_summary(VALIDATE_RESULT))


def test_detection_summary_rejects_another_confidence():
    # P and R are read at confidence 0.25 (Sec. IV-A3)
    with pytest.raises(ValueError, match="confidence"):
        evaluation.detection_summary(dict(VALIDATE_RESULT, conf=0.10))


@pytest.mark.parametrize("key, value", [
    ("precision", 92.10),  # already in percent: not a fraction
    ("map50", 1.5),
    ("recall", float("nan")),
])
def test_detection_summary_rejects_values_that_are_not_fractions(key, value):
    with pytest.raises(ValueError, match="fraction"):
        evaluation.detection_summary(dict(VALIDATE_RESULT, **{key: value}))


def test_detection_summary_requires_the_four_accuracy_figures():
    result = dict(VALIDATE_RESULT)
    del result["map5095"]
    with pytest.raises(KeyError):
        evaluation.detection_summary(result)
