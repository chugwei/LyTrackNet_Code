"""Speed-adaptive process noise (Sec. III-C3, Eq. 11-13) and its pixel conversion."""
import numpy as np
import pytest

from lytrack.tracker import AdaptiveKalmanBoxTracker, ProcessNoise, detector_scale, multipliers, regime
from lytrack.tracker.motion import MODES, REGIMES

LAMBDA_XY, LAMBDA_S = (0.3, 1.0, 2.8), (0.3, 1.0, 2.2)


@pytest.mark.parametrize("speed, expected", [
    (0.0, "low"), (1.49, "low"), (1.4999, "low"),
    (1.5, "mid"), (3.0, "mid"), (6.0, "mid"),
    (6.0001, "high"), (20.0, "high"),
])
def test_regime_boundaries(speed, expected):
    assert regime(speed) == expected


@pytest.mark.parametrize("mode, speed, expected", [
    ("all", 1.0, (0.3, 0.3)), ("all", 3.0, (1.0, 1.0)), ("all", 9.0, (2.8, 2.2)),
    ("all", 1.5, (1.0, 1.0)), ("all", 6.0, (1.0, 1.0)),           # boundaries belong to the medium regime
    ("low_mid", 1.0, (0.3, 0.3)), ("low_mid", 3.0, (1.0, 1.0)), ("low_mid", 9.0, (1.0, 1.0)),  # omitted regime -> mid
    ("mid_high", 1.0, (1.0, 1.0)), ("mid_high", 3.0, (1.0, 1.0)), ("mid_high", 9.0, (2.8, 2.2)),
    ("fixed", 1.0, (1.0, 1.0)), ("fixed", 3.0, (1.0, 1.0)), ("fixed", 9.0, (1.0, 1.0)),
])
def test_multipliers_in_the_three_regimes(mode, speed, expected):
    assert multipliers(speed, mode) == expected


def test_multipliers_grow_with_the_regime_and_default_to_mid():
    assert multipliers(1.0, "all") < multipliers(3.0, "all") < multipliers(9.0, "all")
    assert multipliers(9.0, "low_mid") == multipliers(3.0, "all")
    assert multipliers(1.0, "mid_high") == multipliers(3.0, "all")
    assert multipliers(None, "all") == (1.0, 1.0)   # a track seen once has no speed yet
    for mode in MODES:
        assert multipliers(None, mode) in ((1.0, 1.0),)
    with pytest.raises(ValueError):
        multipliers(1.0, "sometimes")


def test_detector_scale():
    assert detector_scale(2560, 1440) == pytest.approx(0.25)   # letterbox of a 1440p frame to 640 x 640
    assert detector_scale(640, 360) == pytest.approx(1.0)
    assert detector_scale(1280, 720) == pytest.approx(0.5)
    assert detector_scale(360, 640) == pytest.approx(1.0)      # scale set by the shorter side
    assert detector_scale(1000, 1000, imgsz=320) == pytest.approx(0.32)
    with pytest.raises(ValueError):
        detector_scale(0, 10)


def test_process_noise_matrix_in_frame_pixels():
    noise = ProcessNoise(scale=0.25)  # 2560 x 1440 sequence
    assert noise.thresholds_in_frame_pixels() == pytest.approx((6.0, 24.0))   # 1.5 / r and 6.0 / r
    assert noise.to_detector_pixels(24.0) == pytest.approx(6.0)

    for speed, lambda_xy, lambda_s in ((4.0, 0.3, 0.3), (10.0, 1.0, 1.0), (30.0, 2.8, 2.2)):
        matrix = noise.matrix(speed, "all")    # speeds in original px: 1.0, 2.5, 7.5 detector px
        assert matrix.shape == (8, 8) and np.allclose(matrix, matrix.T)
        assert np.all(np.diag(matrix) > 0)
        q_xy, q_s = lambda_xy * 0.35 / 0.25**2, lambda_s * 0.10 / 0.25**2   # Eq. (12) with Q / r^2
        expected = np.diag((q_xy, q_xy, q_s, q_s, q_xy / 64, q_xy / 64, q_s / 64, q_s / 64))  # velocity ratio 1/8
        assert np.allclose(matrix, expected)
    # The same speed classified in detector pixels: 7.5 px/frame is above tau_high.
    assert noise.multipliers(30.0, "all") == (2.8, 2.2)
    assert noise.multipliers(30.0, "fixed") == (1.0, 1.0)
    assert noise.multipliers(None, "all") == (1.0, 1.0)


def test_process_noise_is_larger_for_faster_regimes():
    noise = ProcessNoise(scale=1.0)
    slow = noise.matrix(0.5, "all")
    medium = noise.matrix(3.0, "all")
    fast = noise.matrix(10.0, "all")
    assert np.all(np.diag(slow) < np.diag(medium))
    assert np.all(np.diag(medium) < np.diag(fast))
    # The low / high regimes act on position and scale with their own multipliers.
    assert np.diag(fast)[0] / np.diag(medium)[0] == pytest.approx(2.8)
    assert np.diag(fast)[2] / np.diag(medium)[2] == pytest.approx(2.2)
    assert noise.matrix(3.0, "all")[0, 0] == pytest.approx(0.35)   # Q^base_xy
    assert noise.matrix(3.0, "all")[2, 2] == pytest.approx(0.10)   # Q^base_s


def _drive(mode, centres, size=14):
    """One track fed with observations whose centre follows ``centres[t]``; returns the predicted
    centre error (prediction - truth) of every frame and the speeds measured on the track."""
    track = AdaptiveKalmanBoxTracker(np.array([centres[0] - size / 2, 100, centres[0] + size / 2, 100 + size, 0.9]),
                                     process_noise=mode, noise=ProcessNoise(scale=1.0))
    errors, speeds = [], []
    for t in range(1, len(centres)):
        box = track.predict()[0]
        errors.append((box[0] + box[2]) / 2 - centres[t])
        track.update(np.array([centres[t] - size / 2, 100, centres[t] + size / 2, 100 + size, 0.9]))
        speeds.append(track.speed)
    return np.array(errors), speeds


def _profile(own_motion, frames=70):
    """Centre positions of a fruit that starts at x = 100 and moves by ``own_motion(t)`` per frame."""
    x = np.zeros(frames)
    for t in range(1, frames):
        x[t] = x[t - 1] + own_motion(t)
    return 100.0 + x


def test_measured_speed_and_regime_on_a_track():
    # 8 px per frame is the high regime, standing still the low one; one observation -> no speed yet.
    errors, speeds = _drive("all", _profile(lambda t: 8.0 if t < 35 else 0.0))
    assert speeds[0] is None                       # first observation: no displacement yet
    assert speeds[1] == pytest.approx(8.0)         # index t - 1: frames 2..34 move
    assert speeds[33] == pytest.approx(8.0)
    assert speeds[34] == pytest.approx(0.0)        # frame 35 stands still
    assert speeds[36] == pytest.approx(0.0)


def test_sudden_acceleration_high_multiplier_reduces_the_lag():
    centre = _profile(lambda t: 0.0 if t < 35 else 8.0)
    fixed, _ = _drive("fixed", centre)
    low_mid, _ = _drive("low_mid", centre)        # lambda_mid at high speed
    mid_high, _ = _drive("mid_high", centre)      # lambda_high at high speed
    # The three share the same history while the fruit stands still; the first moving frame cannot be
    # predicted by anyone, from then on the high-speed multiplier tracks the motion with less lag.
    assert np.all(fixed[35:] < 0) and np.all(mid_high[35:] < 0)
    window = slice(37, 46)                        # frames 38..46, right after the jump
    assert np.sum(np.abs(mid_high[window])) < np.sum(np.abs(fixed[window]))
    assert np.sum(np.abs(low_mid[window])) > np.sum(np.abs(fixed[window]))
    assert np.all(np.abs(mid_high[36:42]) < np.abs(fixed[36:42]))   # frame by frame over frames 37..42


def test_sudden_stop_low_multiplier_reduces_the_drift():
    centre = _profile(lambda t: 8.0 if t < 35 else 0.0)
    fixed, _ = _drive("fixed", centre)
    low_mid, _ = _drive("low_mid", centre)        # lambda_low once it stands still
    mid_high, _ = _drive("mid_high", centre)      # lambda_mid once it stands still
    all_modes, _ = _drive("all", centre)          # lambda_high while moving, lambda_low once still
    window = slice(40, 60)                        # frames 41..60: the prediction overshoots the stop
    assert np.all(fixed[window] > 0) and np.all(all_modes[window] > 0)
    assert np.sum(np.abs(low_mid[window])) < np.sum(np.abs(fixed[window]))
    assert np.sum(np.abs(all_modes[window])) < np.sum(np.abs(mid_high[window]))


def test_fixed_and_adaptive_differ_after_a_sudden_stop():
    centre = _profile(lambda t: 8.0 if t < 35 else 0.0)
    fixed, _ = _drive("fixed", centre)
    adaptive, _ = _drive("all", centre)
    assert not np.allclose(fixed[1:], adaptive[1:])              # different process noise, different filter
    window = slice(40, 60)                                       # frames 41..60
    assert np.sum(np.abs(adaptive[window])) < np.sum(np.abs(fixed[window]))
    assert np.sum(np.abs(adaptive[window])) > 0


def test_five_motion_models_give_five_different_predictions():
    centre = _profile(lambda t: 0.0 if t < 35 else (8.0 if t < 60 else 0.0))
    predictions = {mode: _drive(mode, centre)[0] for mode in MODES}
    for i, first in enumerate(MODES):
        for second in MODES[i + 1:]:
            assert not np.allclose(predictions[first], predictions[second]), (first, second)
    # Constant velocity extrapolates exactly once the speed is constant; the Kalman filters lag.
    assert np.allclose(predictions["cv"][37:58], 0.0)
    assert np.all(predictions["fixed"][37:46] < -1.0)
    with pytest.raises(ValueError):
        multipliers(1.0, "deepocsort")
    assert set(REGIMES) == {"low", "mid", "high"}
