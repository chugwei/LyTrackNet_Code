"""Hand-computed values of the seven similarity metrics (Sec. III-C2, Eq. 7-10)."""
import math

import numpy as np
import pytest

from lytrack.tracker.metrics import METRIC_NAMES, build_metric, ciou, diou, eiou, gaussian_iou, giou, iou, siou


def boxes(*xyxy):
    return np.asarray(xyxy, dtype=float).reshape(-1, 4)


A = boxes(0, 0, 2, 2)          # 2 x 2 square, centre (1, 1)
B = boxes(1, 0, 3, 2)          # the same square one pixel to the right
IOU_AB = 2.0 / 6.0             # 1 x 2 overlap, 4 + 4 - 2 = 6
NEAR = dict(abs=1e-9)           # metrics without an epsilon


@pytest.mark.parametrize("name, expected, tol", [
    ("iou", IOU_AB, NEAR),
    ("diou", (1.0 + IOU_AB - 1.0 / 13.0) / 2.0, NEAR),   # centre offset 1; enclosing 3 x 2 -> 9 + 4 = 13
    ("ciou", (1.0 + IOU_AB - 1.0 / 13.0) / 2.0, NEAR),   # same aspect ratio -> the aspect term vanishes
    ("eiou", (1.0 + IOU_AB - 1.0 / 13.0) / 2.0, dict(abs=1e-6)),   # same width and height -> no aspect terms
    ("giou", (1.0 + 1.0 / 3.0) / 2.0, NEAR),             # enclosing 6 = union 6: the penalty vanishes, GIoU = IoU
    ("siou", (1.0 + IOU_AB - 0.5 * (1.0 - math.exp(-2.0 / 9.0))) / 2.0, dict(abs=1e-6)),  # pure x offset, rho_x = (1 / 3)^2
    ("gaussian", 0.4 * IOU_AB + 0.6 * math.exp(-2.0), dict(abs=1e-6)),  # W = H = 10: (1 / 10)^2 / (2 * 0.05^2) = 2
])
def test_hand_computed_pair(name, expected, tol):
    metric = build_metric(name, image_size=(10, 10))
    assert metric(A, B).shape == (1, 1)
    assert metric(A, B)[0, 0] == pytest.approx(expected, **tol)


def test_hand_computed_iou_of_the_paper():
    # Sec. III-C2: a four-pixel shift of two identical squares: 6 / 14 for 10 px, 36 / 44 for 40 px.
    assert iou(boxes(0, 0, 10, 10), boxes(4, 0, 14, 10))[0, 0] == pytest.approx(6.0 / 14.0)
    assert iou(boxes(0, 0, 40, 40), boxes(4, 0, 44, 40))[0, 0] == pytest.approx(36.0 / 44.0)


def test_different_shapes_hand_computed():
    a = boxes(0, 0, 2, 2)
    b = boxes(1, 0, 4, 3)      # 3 x 3, centre (2.5, 1.5)
    overlap = 2.0 / 11.0       # 1 x 2 overlap, 4 + 9 - 2 = 11
    enclosing = 25.0           # 4 x 3
    # DIoU: centre offset (1.5, 0.5) -> 2.5
    assert diou(a, b)[0, 0] == pytest.approx((1.0 + overlap - 2.5 / enclosing) / 2.0)
    # EIoU adds the width and height differences (1 px each) over the enclosing width 4 and height 3
    assert eiou(a, b)[0, 0] == pytest.approx((1.0 + overlap - 2.5 / enclosing - 1.0 / 16.0 - 1.0 / 9.0) / 2.0, abs=1e-6)
    assert eiou(a, b)[0, 0] < diou(a, b)[0, 0]
    # CIoU: v = (4 / pi^2) * (atan(3 / 4) - atan(2 / 3))^2; the heights carry +1 px as in DeepOCSort's ciou_batch
    v = 4.0 / math.pi**2 * (math.atan(3.0 / 4.0) - math.atan(2.0 / 3.0)) ** 2
    alpha = v / (1.0 - overlap + v)
    assert ciou(a, b)[0, 0] == pytest.approx((1.0 + overlap - 2.5 / enclosing - alpha * v) / 2.0)
    assert ciou(a, b)[0, 0] < diou(a, b)[0, 0]
    # GIoU: enclosing 12, union 11 -> 2 / 11 - 1 / 12
    assert giou(a, b)[0, 0] == pytest.approx((1.0 + overlap - (12.0 - 11.0) / 12.0) / 2.0)
    assert eiou(a, b)[0, 0] < giou(a, b)[0, 0] < 0.6
    # SIoU: |s_cw| / sigma > sqrt(2) / 2, so the angle uses sin_alpha_2 = 0.5 / sqrt(2.5)
    sigma = math.sqrt(2.5)
    angle = math.cos(2.0 * math.asin(0.5 / sigma) - math.pi / 2.0)
    gamma = angle - 2.0
    distance = 2.0 - math.exp(gamma * (1.5 / 4.0) ** 2) - math.exp(gamma * (0.5 / 3.0) ** 2)
    shape = 2.0 * (1.0 - math.exp(-1.0 / 3.0)) ** 4
    assert siou(a, b)[0, 0] == pytest.approx((1.0 + overlap - 0.5 * (distance + shape)) / 2.0, abs=1e-6)


def test_gaussian_iou_terms_hand_computed():
    a = boxes(0, 0, 4, 2)        # 4 x 2, centre (2, 1), aspect 2
    b = boxes(1, 0, 6, 4)        # 5 x 4, centre (3.5, 2), aspect 1.25; IoU = 3 * 2 / (8 + 20 - 6) = 3 / 11
    g_pos = math.exp(-((1.5 / 10.0) ** 2) / (2 * 0.05**2) - ((1.0 / 10.0) ** 2) / (2 * 0.05**2))
    aspect = min(2.0 / 1.25, 1.25 / 2.0)  # Eq. (9) = 0.625
    assert gaussian_iou(a, b, 10, 10)[0, 0] == pytest.approx(0.4 * 3.0 / 11.0 + 0.6 * g_pos * (0.7 + 0.3 * aspect), abs=1e-6)


def test_gaussian_iou_reduces_to_06_plus_04_iou_for_concentric_boxes():
    # Sec. IV-C2: for concentric boxes with equal aspect ratios Eq. (10) is 0.6 + 0.4 * IoU, above the
    # 0.50 threshold whatever the areas.
    for small, big in ((10.0, 20.0), (10.0, 100.0), (3.0, 60.0)):
        a = boxes(50 - small / 2, 50 - small / 2, 50 + small / 2, 50 + small / 2)
        b = boxes(50 - big / 2, 50 - big / 2, 50 + big / 2, 50 + big / 2)
        value = gaussian_iou(a, b, 640, 360)[0, 0]
        assert value == pytest.approx(0.6 + 0.4 * iou(a, b)[0, 0], abs=1e-6)
        assert value > 0.5


def test_gaussian_iou_keeps_a_pair_that_iou_rejects():
    # Two 10 px squares eight pixels apart: IoU 20 / 180 = 1 / 9 (far below 0.5). In a 640 x 360 frame
    # the positional term keeps the pair above the threshold.
    a, b = boxes(0, 0, 10, 10), boxes(8, 0, 18, 10)
    assert iou(a, b)[0, 0] == pytest.approx(1.0 / 9.0)
    assert gaussian_iou(a, b, 640, 360)[0, 0] == pytest.approx(0.4 / 9.0 + 0.6 * math.exp(-0.03125), abs=1e-6)
    assert gaussian_iou(a, b, 640, 360)[0, 0] > 0.5
    # The same boxes in a 100 px wide image are far apart in relative terms and no longer match.
    assert gaussian_iou(a, b, 100, 100)[0, 0] < 0.5


def test_properties_identity_bounds_monotonicity():
    rng = np.random.default_rng(0)

    def random_boxes():
        origin = rng.uniform(0, 50, (40, 2))
        size = rng.uniform(10, 60, (40, 2))
        return np.column_stack((origin, origin + size))

    a, b = random_boxes(), random_boxes()
    for name in METRIC_NAMES:
        metric = build_metric(name, image_size=(640, 360))
        matrix = metric(a, b)
        assert matrix.shape == (40, 40)
        assert np.all(np.isfinite(matrix))
        if name != "ciou":   # DeepOCSort's ciou_batch divides 0 by 0 for exactly identical boxes
            assert np.all(np.diag(metric(a, a)) == pytest.approx(1.0, abs=1e-6)), name  # identical boxes -> 1
        assert np.all(matrix <= 1.0 + 1e-9), name
        if name != "eiou" and name != "siou":  # the wider penalty ranges of EIoU / SIoU can map below zero
            assert np.all(matrix >= 0.0), name
        # far-apart boxes never match
        assert np.all(metric(boxes(0, 0, 10, 10), boxes(500, 300, 510, 310)) < 0.5), name

    # The positional term decays monotonically with the offset ...
    offsets = np.arange(0, 40, 4.0)
    values = [gaussian_iou(boxes(0, 0, 10, 10), boxes(0, o, 10, o + 10), 640, 360)[0, 0] for o in offsets]
    assert all(x > y for x, y in zip(values, values[1:]))
    # ... and is normalised by the frame size: the same relative offset gives the same score at any scale.
    small = gaussian_iou(boxes(0, 0, 10, 10), boxes(0, 5, 10, 15), 640, 360)[0, 0]
    large = gaussian_iou(boxes(0, 0, 40, 40), boxes(0, 20, 40, 60), 2560, 1440)[0, 0]
    assert small == pytest.approx(large)


def test_weights_change_the_balance():
    a, b = boxes(0, 0, 10, 10), boxes(8, 0, 18, 10)
    g_pos = math.exp(-((8.0 / 100.0) ** 2) / (2 * 0.05**2))
    assert gaussian_iou(a, b, 100, 100, beta=0.0)[0, 0] == pytest.approx(iou(a, b)[0, 0], abs=1e-6)  # beta = 0 -> IoU
    assert gaussian_iou(a, b, 100, 100, alpha=0.0, beta=1.0)[0, 0] == pytest.approx(g_pos, abs=1e-6)  # -> G_pos
    assert gaussian_iou(a, b, 100, 100, alpha=1.0, beta=1.0)[0, 0] == pytest.approx(g_pos, abs=1e-6)  # AR = 1


def test_build_metric_dispatch():
    assert METRIC_NAMES == ("iou", "diou", "ciou", "eiou", "siou", "giou", "gaussian")
    with pytest.raises(ValueError):
        build_metric("nope")
    with pytest.raises(ValueError):
        build_metric("gaussian")  # needs the frame size
    a, b = boxes(0, 0, 10, 10), boxes(3, 0, 13, 10)
    configured = build_metric("gaussian", (640, 360), {"sigma_x": 0.05, "sigma_y": 0.05, "alpha": 0.30, "beta": 0.60})
    assert configured(a, b)[0, 0] == pytest.approx(gaussian_iou(a, b, 640, 360)[0, 0])
    assert build_metric("gaussian", (640, 360), {"beta": 0.0})(a, b)[0, 0] == pytest.approx(iou(a, b)[0, 0], abs=1e-6)
    # the shape convention is (detections, tracks); the score column is ignored
    assert build_metric("iou")(boxes(0, 0, 1, 1, 5, 0, 6, 1), boxes(0, 0, 1, 1)).shape == (2, 1)
