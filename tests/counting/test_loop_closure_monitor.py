"""Sec. III-C4, Eq. (14): arming, window and trigger of the loop-closure monitor.

The behavioural tests feed hand-written score sequences, so the monitor runs
without any video. Frames are used only to check the SSIM front end.
"""
import cv2
import numpy as np
import pytest
from skimage.metrics import structural_similarity

from helpers import read_config

from lytrack.counting import DEFAULTS, LoopClosureMonitor, resolve_settings

C1 = (0.01 * 255) ** 2  # SSIM luminance constant of 8-bit images


def feed(scores, cfg=None, interval=10):
    """Samples taken every ``interval`` frames from frame ``interval`` on."""
    monitor = LoopClosureMonitor(cfg)
    stop = monitor.feed_scores([(interval * (i + 1), float(s)) for i, s in enumerate(scores)])
    return monitor, stop


def fire_frames(scores, cfg=None, interval=10):
    """Frames at which Eq. (14) fires when the samples are fed on past the first trigger."""
    monitor = LoopClosureMonitor(cfg)
    fired = []
    for i, score in enumerate(scores):
        frame = interval * (i + 1)
        if monitor.step_score(frame, float(score)):
            fired.append(frame)
    return fired


# The operator leaves the start early, so the similarity is already low at T_min
# (frame 150) and comes back at frame 190: the normal case of the paper.
LEAVE_AND_RETURN = [0.9] * 2 + [0.2] * 12 + [0.2, 0.2, 0.3, 0.45, 0.62]


def test_settings_default_to_the_paper_values():
    settings = resolve_settings(None)
    assert (settings.sample_interval, settings.template_size, settings.t_min, settings.window) == (10, 256, 150, 5)
    assert settings.arm_threshold == 0.35
    assert settings.trigger_threshold == 0.60
    assert settings.auto_stop is True
    public = read_config()["counting"]  # the public file carries the same values
    for key, value in DEFAULTS.items():
        if key in public:
            assert public[key] == value, key


def test_high_similarity_before_arming_never_triggers():
    # The start stays in view: every score is high, rising or not.
    for scores in ([0.9] * 40, [0.5, 0.9] * 20):
        monitor, stop = feed(scores)
        assert stop is None
        assert monitor.armed_at is None
        assert monitor.scores[-1] == (400, scores[-1])


def test_return_to_the_start_triggers_once_armed():
    monitor, stop = feed(LEAVE_AND_RETURN)
    assert monitor.armed_at == 150  # first sample below 0.35 at or after T_min
    assert stop == 190              # max(W_t) = 0.62 > 0.6 and 0.62 > S_180 = 0.45
    assert len(monitor.scores) == 19
    assert monitor.scores[0] == (10, 0.9) and monitor.scores[-1] == (190, 0.62)
    assert monitor.window_scores == [0.62, 0.45, 0.3, 0.2, 0.2]


def test_no_trigger_while_the_score_does_not_rise():
    # max(W_t) = 0.62 > 0.6 in all three samples after the return; only the rise at 220 fires.
    assert fire_frames(LEAVE_AND_RETURN + [0.62, 0.61, 0.63]) == [190, 220]


def test_window_holds_the_five_most_recent_scores_and_uses_their_peak():
    # 0.62 (frame 190) is the peak of W_t while the latest score climbs from 0.5:
    # 210-230 fire although the latest score stays below 0.6. At 240 the 0.62 has
    # left the five-sample window and the rising 0.58 is no longer enough.
    scores = LEAVE_AND_RETURN + [0.5, 0.55, 0.56, 0.57, 0.58]
    assert fire_frames(scores) == [190, 210, 220, 230]
    wider = read_config(["counting.window=7"])  # the window length 7 of the sweep in Sec. IV-C4
    assert fire_frames(scores, wider) == [190, 210, 220, 230, 240]


def test_low_scores_before_t_min_do_not_arm():
    # Low from frame 10 on, but never low at or after T_min: no arming, hence no
    # trigger although 0.9 at frame 150 is a rising peak.
    monitor, stop = feed([0.1] * 14 + [0.9] * 5)
    assert (stop, monitor.armed_at) == (None, None)


def test_arming_needs_a_score_strictly_below_the_threshold_at_or_after_t_min():
    low = [0.1] * 14  # frames 10..140
    assert feed(low + [0.34])[0].armed_at == 150        # frame 150 is the first eligible sample
    assert feed(low + [0.35, 0.2])[0].armed_at == 160   # 0.35 itself is not "below 0.35"
    assert feed(low + [0.5, 0.2])[0].armed_at == 160
    assert feed(low + [0.1, 0.1], read_config(["counting.t_min=151"]))[0].armed_at == 160
    assert feed(low + [0.1, 0.1], read_config(["counting.t_min=155"]))[0].armed_at == 160


def test_armed_flag_stays_set():
    monitor, stop = feed([0.1] * 14 + [0.2, 0.5, 0.4, 0.45, 0.62])
    assert (monitor.armed_at, monitor.armed, stop) == (150, True, 190)  # 0.5, 0.4, 0.45 do not re-arm


def test_trigger_threshold_is_a_strict_upper_bound():
    # 150: 0.2 arms; 160: 0.5 rises but is below the threshold; 170: the rising peak.
    assert feed([0.1] * 14 + [0.2, 0.5, 0.6])[1] is None
    assert feed([0.1] * 14 + [0.2, 0.5, 0.61])[1] == 170


def test_scores_from_before_arming_stay_in_the_window():
    # Eq. (14) does not clear W_t when the monitor arms. The scores of the initial
    # overlap (0.9 up to frame 140) are still inside the window at frames 150-180,
    # so there the rise alone decides although the view is far from the start.
    monitor = LoopClosureMonitor()
    assert monitor.feed_scores([(10 * (i + 1), 0.9) for i in range(14)] + [(150, 0.3)]) is None
    assert monitor.armed_at == 150
    assert monitor.window_scores == [0.3, 0.9, 0.9, 0.9, 0.9]
    assert monitor.step_score(160, 0.3) is False  # equal to the previous sample
    assert monitor.step_score(170, 0.2) is False  # lower than the previous sample
    assert monitor.step_score(180, 0.25) is True  # higher, and max(W_t) = 0.9 from frame 140


def test_stricter_thresholds_never_stop_later():
    rng = np.random.default_rng(0)
    scores = [float(s) for s in rng.uniform(0.0, 0.3, 20)] + [float(s) for s in rng.uniform(0.0, 1.0, 80)]
    end = 10 * (len(scores) + 1)

    def stop(overrides):
        return feed(scores, read_config(overrides))[1]

    def key(frame):
        return end if frame is None else frame

    by_trigger = [stop([f"counting.trigger_threshold={t}"]) for t in (0.3, 0.45, 0.6, 0.75, 0.9)]
    by_arm = [stop([f"counting.arm_threshold={a}"]) for a in (0.5, 0.35, 0.2, 0.1)]
    assert [key(f) for f in by_trigger] == sorted(key(f) for f in by_trigger)
    assert [key(f) for f in by_arm] == sorted(key(f) for f in by_arm)
    assert by_trigger[0] is not None and by_arm[0] is not None


def test_plain_scores_are_sampled_every_interval():
    monitor = LoopClosureMonitor()
    assert monitor.feed_scores([0.2] * 14 + [0.2, 0.3, 0.45, 0.62]) == 180
    assert monitor.scores[0] == (10, 0.2) and monitor.scores[-1] == (180, 0.62)
    assert LoopClosureMonitor().feed_scores([0.2] * 30) is None


# ------------------------------------------------------------- SSIM front end


def gray(value, shape=(48, 64)):
    return np.full(shape, value, np.uint8)


def test_flat_images_give_the_hand_computed_ssim():
    # Flat images have zero variance, so SSIM reduces to the luminance term with
    # C1 = (K1 * L)^2 and L = data_range = 255.
    monitor = LoopClosureMonitor()
    assert monitor.step(gray(10), 0) is False
    assert monitor.step(gray(20), 10) is False
    score = monitor.scores[-1][1]
    eight_bit = (2 * 10 * 20 + C1) / (10 ** 2 + 20 ** 2 + C1)
    unit_range = (2 * 10 * 20 + 0.01 ** 2) / (10 ** 2 + 20 ** 2 + 0.01 ** 2)
    assert score == pytest.approx(eight_bit, abs=1e-4)
    assert abs(score - unit_range) > 1e-3


def test_bgr_frames_match_a_direct_skimage_call():
    rng = np.random.default_rng(1)
    first = rng.integers(0, 256, (72, 128, 3)).astype(np.uint8)
    later = np.clip(first.astype(int) + rng.integers(-60, 61, first.shape), 0, 255).astype(np.uint8)

    def template(frame):  # the documented front end, written out
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)

    expected = structural_similarity(template(first), template(later), win_size=7, data_range=255)
    monitor = LoopClosureMonitor()
    monitor.step(first, 0)
    monitor.step(later, 10)
    assert monitor.scores == [(10, pytest.approx(expected))]


def test_frames_are_read_as_bgr():
    # B=200, G=100, R=50 -> 0.114*200 + 0.587*100 + 0.299*50 = 96.45 -> 96; read as RGB it would be 124.
    frame = np.full((32, 32, 3), (200, 100, 50), np.uint8)
    monitor = LoopClosureMonitor()
    monitor.step(frame, 0)
    monitor.step(gray(96, (32, 32)), 10)
    assert monitor.scores == [(10, pytest.approx(1.0))]
    swapped = LoopClosureMonitor()
    swapped.step(frame, 0)
    swapped.step(gray(124, (32, 32)), 10)
    assert swapped.scores[0][1] < 0.999


def test_first_frame_is_the_template_and_only_every_tenth_frame_is_scored():
    rng = np.random.default_rng(2)
    start = rng.integers(0, 256, (48, 64, 3)).astype(np.uint8)
    monitor = LoopClosureMonitor(read_config(["counting.t_min=10"]))
    stopped = []
    for index in range(21):
        frame = 255 - start if index == 10 else start
        if monitor.step(frame, index):
            stopped.append(index)
    assert [frame for frame, _ in monitor.scores] == [10, 20]  # frames 1-9 are not sampled
    assert monitor.armed_at == 10 and monitor.scores[0][1] < 0.35  # the negative of the template
    assert monitor.scores[1][1] == pytest.approx(1.0)  # frame 20 is the start again; frame 15 is not scored
    assert stopped == [20]


def test_similarity_falls_as_the_frame_moves_away_from_the_template():
    rng = np.random.default_rng(3)
    start = rng.integers(0, 256, (48, 64)).astype(np.uint8)
    scores = []
    for delta in (0, 10, 30, 90):
        monitor = LoopClosureMonitor()
        monitor.step(start, 0)
        monitor.step(np.clip(start.astype(int) + delta, 0, 255).astype(np.uint8), 10)
        scores.append(monitor.scores[0][1])
    assert scores[0] == pytest.approx(1.0)
    assert scores[0] > scores[1] > scores[2] > scores[3]
