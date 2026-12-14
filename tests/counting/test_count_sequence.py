"""Counting by distinct track IDs up to the stop of Eq. (14) (Sec. III-C4)."""
import numpy as np
import pytest

from helpers import ROOT, read_config

import lytrack.counting.monitor as monitor_module
from lytrack.counting import count_sequence
from lytrack.config import load_config

# Scripted SSIM: the fake reads the score off the constant gray value of a frame.
SCORE_OF_VALUE = {1: 0.2, 2: 0.9, 3: 0.58}


def frame(value):
    return np.full((8, 8, 3), value, np.uint8)


def blip(value, first, length=10, n=400):
    """Frames far from the start (score 0.2) that show ``value`` for ``length`` frames."""
    for index in range(n):
        yield frame(value if first <= index < first + length else 1)


@pytest.fixture
def scripted_ssim(monkeypatch):
    monkeypatch.setattr(
        monitor_module,
        "structural_similarity",
        lambda template, current, **kwargs: SCORE_OF_VALUE[int(current[0, 0])],
    )


def rows(track_id, first, last, x=5.0):
    """MOT rows of one ID over the 1-based frames ``first..last``."""
    return [[f, track_id, x, 10.0, 6.0, 6.0, 0.9, -1, -1, -1] for f in range(first, last + 1)]


# Rows are not sorted by frame on purpose. Frames are 1-based, so the stop at
# 0-based frame 200 cuts at track frame 201.
TRACKS = np.array(
    rows(3, 100, 210)  # seen before the stop, still alive after it
    + rows(5, 202, 230)  # first seen one frame after the stop
    + rows(4, 201, 205)  # first seen exactly at the stop
    + rows(1, 1, 30)
    + rows(1, 61, 90)  # one fruit whose track broke and resumed: the same ID
    + rows(9, 1, 30)  # another ID on the very same boxes: not merged with ID 1
    + rows(7, 31, 60),
    dtype=float,
)


def orbit_frames(waypoints, width=400, n=240, seed=0):
    """Real frames: a pan across a wrapped noise panorama of ``width`` columns.

    ``waypoints`` are (frame, offset) pairs; the offset moves linearly between them
    and wraps every ``width`` columns. With ``width`` 400 an offset of 400 shows
    the same columns as frame 0, i.e. the starting view.
    """
    rng = np.random.default_rng(seed)
    panorama = rng.integers(0, 256, (48, width, 3)).astype(np.uint8)
    frames, offsets = (np.array([w[0] for w in waypoints]), np.array([w[1] for w in waypoints]))
    offsets = np.interp(np.arange(n), frames, offsets).astype(int)
    for offset in offsets:
        yield panorama[:, (offset + np.arange(100)) % width]


def load(name):
    return load_config(ROOT / "configs" / "counting" / name)


def test_count_is_the_number_of_distinct_ids_seen_up_to_the_stop(scripted_ssim):
    result = count_sequence(blip(2, 200), TRACKS, read_config())
    assert (result.count, result.stop_frame, result.armed_at) == (5, 200, 150)  # IDs 1, 9, 7, 3, 4
    assert result.scores[0] == (10, 0.2) and result.scores[-1] == (200, 0.9)
    assert len(result.scores) == 20  # frames 10, 20, ..., 200
    as_ints = count_sequence(blip(2, 200), TRACKS.astype(int), read_config())
    assert (as_ints.count, as_ints.stop_frame) == (5, 200)
    assert result.table_row("one_loop", 240) == {
        "sequence": "one_loop", "count": 5, "n_frames": 240, "stop_frame": 200
    }


def test_an_id_first_seen_after_the_stop_is_not_counted(scripted_ssim):
    # The return at frame 170: ID 3 is already there, IDs 4 and 5 are not yet.
    result = count_sequence(blip(2, 170), TRACKS, read_config())
    assert (result.count, result.stop_frame) == (4, 170)  # IDs 1, 9, 7, 3


def test_without_a_return_the_count_runs_to_the_last_frame(scripted_ssim):
    result = count_sequence(blip(1, 10**6), TRACKS, read_config())  # never back at the start
    assert (result.count, result.stop_frame, result.armed_at) == (6, None, 150)
    assert result.scores == [(f, 0.2) for f in range(10, 400, 10)]
    assert result.table_row("s", 400) == {"sequence": "s", "count": 6, "n_frames": 400, "stop_frame": 399}


def test_auto_stop_off_counts_to_the_end_without_reading_frames():
    def forbidden():
        raise AssertionError("no frame is needed when auto_stop is off")
        yield

    result = count_sequence(forbidden(), TRACKS, read_config(["counting.auto_stop=false"]))
    assert (result.count, result.stop_frame, result.scores, result.armed_at) == (6, None, [], None)


def test_frames_are_not_read_past_the_stop(scripted_ssim):
    read = []

    def frames():
        for index in range(400):
            read.append(index)
            yield frame(2 if 200 <= index < 210 else 1)

    result = count_sequence(frames(), TRACKS, read_config())
    assert result.stop_frame == 200
    assert read == list(range(201))  # halted at the trigger: nothing is decoded after it


def test_settings_come_from_the_counting_section_or_the_module_defaults(scripted_ssim):
    reference = count_sequence(blip(2, 200), TRACKS, read_config())
    assert count_sequence(blip(2, 200), TRACKS, read_config().counting) == reference
    assert count_sequence(blip(2, 200), TRACKS, None) == reference
    other = read_config(["counting.sample_interval=5", "counting.t_min=20"])
    early = count_sequence(blip(2, 200), TRACKS, other)
    assert (early.stop_frame, early.armed_at) == (200, 20)
    assert [f for f, _ in early.scores] == list(range(5, 201, 5))


def test_real_frames_stop_the_count_at_the_return_to_the_start():
    # Two columns per frame for 150 frames (the far side at T_min), a pause, then
    # back to the starting view at frame 200, where the camera stays.
    waypoints = [(0, 0), (150, 300), (180, 300), (190, 340), (200, 400), (239, 400)]
    tracks = np.array(rows(1, 1, 240) + rows(2, 100, 240) + rows(3, 202, 240) + rows(4, 201, 240))
    result = count_sequence(orbit_frames(waypoints), tracks, read_config())
    assert (result.armed_at, result.stop_frame, result.count) == (150, 200, 3)  # IDs 1, 2, 4
    assert result.scores[-1] == (200, pytest.approx(1.0))
    assert result.scores[-2][1] < 0.6  # ten frames earlier the view has not returned
    # A tree four times as wide: no return, so nothing fires and every ID is counted.
    wide = count_sequence(orbit_frames([(0, 0), (239, 478)], width=1600), tracks, read_config())
    assert (wide.count, wide.stop_frame, wide.armed_at) == (4, None, 150)
    off = count_sequence(orbit_frames(waypoints), tracks, read_config(["counting.auto_stop=false"]))
    assert (off.count, off.stop_frame, off.scores) == (4, None, [])


ABLATIONS = {
    "stop_on.yaml": {"auto_stop": True, "sample_interval": 10, "trigger_threshold": 0.60},
    "stop_off.yaml": {"auto_stop": False, "sample_interval": 10, "trigger_threshold": 0.60},
    "interval_5.yaml": {"auto_stop": True, "sample_interval": 5, "trigger_threshold": 0.60},
    "trigger_055.yaml": {"auto_stop": True, "sample_interval": 10, "trigger_threshold": 0.55},
    "trigger_065.yaml": {"auto_stop": True, "sample_interval": 10, "trigger_threshold": 0.65},
}


def test_ablation_configs_change_only_their_own_keys():
    default = read_config()
    assert sorted(p.name for p in (ROOT / "configs" / "counting").glob("*.yaml")) == sorted(ABLATIONS)
    for name, expected in ABLATIONS.items():
        cfg = load(name)
        for key, value in expected.items():
            assert cfg.counting[key] == value, (name, key)
        assert (cfg.counting.t_min, cfg.counting.window, cfg.counting.arm_threshold) == (150, 5, 0.35)
        for section in default:  # everything else is inherited from the default file
            if section != "counting":
                assert cfg[section] == default[section], (name, section)


def test_ablation_configs_change_the_behaviour(scripted_ssim):
    weak = blip(3, 200)  # the return peaks at 0.58
    assert count_sequence(weak, TRACKS, load("trigger_055.yaml")).stop_frame == 200
    assert count_sequence(weak, TRACKS, load("stop_on.yaml")).stop_frame is None
    assert count_sequence(weak, TRACKS, load("trigger_065.yaml")).stop_frame is None
    short = blip(2, 205, length=5)  # a 0.9 peak over frames 205-209 only
    assert count_sequence(short, TRACKS, load("interval_5.yaml")).stop_frame == 205
    assert count_sequence(short, TRACKS, load("stop_on.yaml")).stop_frame is None
    assert count_sequence(blip(2, 200), TRACKS, load("stop_off.yaml")).stop_frame is None
