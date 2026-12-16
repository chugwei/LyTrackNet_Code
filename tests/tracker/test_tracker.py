"""The improved DeepOCSort on a synthetic sequence: IDs, output format, switches (Sec. III-C1)."""
import warnings

import numpy as np
import pytest

import scenario
from helpers import read_config
from lytrack.formats import SequenceMeta, read_tracks, unique_ids, write_tracks
from lytrack.tracker import SparseCMCComputer, TrackResult, build_tracker, track_sequence, tracker_options

cv2 = pytest.importorskip("cv2")


_CACHE = {}


def run(frames, detections, meta, overrides=(), **kwargs):
    """``track_sequence`` with appearance off; identical calls share one run (CMC is deterministic)."""
    key = (tuple(overrides), frames is None, meta.n_frames, tuple(sorted(kwargs.items())), len(detections), id(detections))
    if key not in _CACHE:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _CACHE[key] = track_sequence(detections, meta, read_config(["tracker.reid.enabled=false", *overrides]), frames=frames, **kwargs)
    return _CACHE[key]


@pytest.fixture(scope="module")
def sequence():
    cv2.setRNGSeed(0)
    frames, detections, truth = scenario.build()
    meta = SequenceMeta(width=scenario.WIDTH, height=scenario.HEIGHT, fps=30.0, n_frames=len(frames))
    return frames, detections, truth, meta


def ids_per_fruit(tracks, truth):
    """{true fruit: sorted list of tracker ids that were ever reported on it}."""
    by_frame = scenario.tracks_by_frame(tracks)
    found = {}
    for t, fruits in truth.items():
        for identity, (x, y, w, h, _) in by_frame.get(t + 1, {}).items():
            overlaps = []
            for fruit_id, (tx, ty, tw, th) in fruits.items():
                inter = max(0.0, min(x + w, tx + tw) - max(x, tx)) * max(0.0, min(y + h, ty + th) - max(y, ty))
                overlaps.append((inter / (w * h + tw * th - inter), fruit_id))
            if overlaps and max(overlaps)[0] > 0.5:
                found.setdefault(max(overlaps)[1], set()).add(identity)
    return {fruit: sorted(ids) for fruit, ids in found.items()}


def test_default_settings_keep_every_id(sequence):
    frames, detections, truth, meta = sequence
    result = run(frames, detections, meta)
    assert scenario.id_switches(result.tracks, truth) == 0
    # one tracker id per fruit, and different fruits get different ids
    per_fruit = ids_per_fruit(result.tracks, truth)
    assert sorted(per_fruit) == [1, 2, 3, 4, 5]
    assert all(len(ids) == 1 for ids in per_fruit.values())
    assert len({ids[0] for ids in per_fruit.values()}) == 5
    assert len(unique_ids(result.tracks)) == 5
    # the fruit that vanishes for ten frames (0-based 50..59) keeps its id when it comes back; like
    # every track it is reported again after min_hits = 3 consecutive hits (1-based frame 63)
    by_frame = scenario.tracks_by_frame(result.tracks)
    assert set(by_frame[50]) == {1, 2, 3, 4, 5}
    assert all(3 not in by_frame[frame] for frame in range(51, 63))
    assert set(by_frame[63]) == {1, 2, 3, 4, 5}
    assert len(by_frame[45]) == len(by_frame[70]) == 5  # after the sudden acceleration and the stop


def test_output_is_mot_formatted(sequence, tmp_path):
    frames, detections, truth, meta = sequence
    result = run(frames, detections, meta)
    tracks = result.tracks
    assert isinstance(result, TrackResult) and tracks.shape[1] == 10
    assert len(result.seconds) == meta.n_frames and all(s > 0 for s in result.seconds)
    assert np.all(tracks[:, 7:] == -1.0)
    assert tracks[:, 0].min() == 1 and tracks[:, 0].max() == meta.n_frames      # 1-based frames
    assert sorted(unique_ids(tracks)) == [1, 2, 3, 4, 5]                          # ids start at 1
    # the confidence of the detection; -1 only for a track reported before its first update
    assert np.all((tracks[:, 6] == -1.0) | ((tracks[:, 6] > 0) & (tracks[:, 6] <= 1)))
    assert np.all(tracks[tracks[:, 0] > 3, 6] == 0.9)
    assert np.all(tracks[tracks[:, 0] == 1, 6] == -1.0)
    # boxes are xywh in original-frame pixels: converting back gives the detections (x, y, x+w, y+h)
    by_frame = scenario.tracks_by_frame(tracks)
    for t in (10, 45, 80):
        for identity, (x, y, w, h, _) in by_frame[t + 1].items():
            det = detections[t]
            d = det[np.argmin(np.abs(det[:, 0] - x) + np.abs(det[:, 1] - y))]
            assert (x, y, w, h) == pytest.approx(tuple(d[:4]), abs=1e-9)
            assert w > 0 and h > 0
    path = tmp_path / "tracks" / "seq.txt"
    write_tracks(path, tracks)
    assert read_tracks(path).shape == tracks.shape


def test_iou_metric_loses_the_accelerating_fruit_but_gaussian_iou_keeps_it(sequence):
    frames, detections, truth, meta = sequence
    gaussian = run(frames, detections, meta)
    plain = run(frames, detections, meta, ["tracker.metric=iou"])
    assert scenario.id_switches(plain.tracks, truth) > 0
    assert scenario.id_switches(gaussian.tracks, truth) == 0
    assert not np.array_equal(plain.tracks, gaussian.tracks)
    assert len(unique_ids(plain.tracks)) > len(unique_ids(gaussian.tracks))


def test_track_buffer_controls_how_long_a_lost_track_survives(sequence):
    frames, detections, truth, meta = sequence
    # the fruit is away for ten frames: a buffer of 5 gives it a new id, one of 30 keeps it
    short = run(frames, detections, meta, ["tracker.track_buffer=5"])
    long = run(frames, detections, meta, ["tracker.track_buffer=30"])
    by_frame = scenario.tracks_by_frame(short.tracks)
    assert set(by_frame[50]) != set(by_frame[70]) or len(unique_ids(short.tracks)) > len(unique_ids(long.tracks))
    assert len(unique_ids(short.tracks)) > len(unique_ids(long.tracks))


def test_frame_count_and_empty_input(sequence):
    frames, detections, truth, meta = sequence
    trimmed = {t: detections[t] for t in range(40)}
    shorter = run(None, trimmed, SequenceMeta(width=meta.width, height=meta.height))     # n_frames = 0
    assert len(shorter.seconds) == 40 and shorter.tracks[:, 0].max() <= 40
    empty = run(None, {}, SequenceMeta(width=meta.width, height=meta.height, n_frames=12))
    assert empty.tracks.shape == (0, 10) and len(empty.seconds) == 12
    assert run(None, {}, SequenceMeta(width=meta.width, height=meta.height)).tracks.shape == (0, 10)


def test_missing_frames_warn_and_still_run(sequence):
    frames, detections, truth, meta = sequence
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = track_sequence(detections, meta, read_config(["tracker.reid.enabled=false"]))
    messages = [str(item.message) for item in caught]
    assert any("camera motion" in message.lower() for message in messages)
    assert result.tracks.shape[1] == 10 and len(unique_ids(result.tracks)) == 5
    with pytest.raises(ValueError, match="original resolution"):
        run([np.zeros((10, 10, 3), dtype=np.uint8)], detections, SequenceMeta(width=meta.width, height=meta.height, n_frames=1))


def test_cmc_removes_the_camera_motion_before_the_speed_is_measured(sequence):
    frames, detections, truth, meta = sequence
    cv2.setRNGSeed(0)
    wall_fruit = [scenario.Fruit(1, 400, 120, 14, lambda t: (0.0, 0.0), (40, 60, 220))]
    moving, dets, _ = scenario.build(n_frames=70, fruits=wall_fruit, pan=lambda t: (4 * min(t, 45), 0), jitter=0.0)
    speeds = {}
    for cmc in ("true", "false"):
        cv2.setRNGSeed(0)
        tracker = build_tracker(meta, read_config([f"tracker.reid.enabled=false", f"tracker.cmc={cmc}"]), backend=None)
        seen = []
        for t, image in enumerate(moving):
            d = dets[t]
            tracker.update(np.column_stack((d[:, :2], d[:, :2] + d[:, 2:4], d[:, 4])), image, f"pan:{t}")
            seen += [track.speed for track in tracker.trackers if track.speed is not None and track.hits > 5]
        speeds[cmc] = float(np.median(np.abs(seen)))
        if cmc == "true":
            # the camera pans by 4 px per frame for 45 frames and then stops; CMC estimates exactly that
            assert tracker.cmc.cache["pan:30"][0, 2] == pytest.approx(-4.0, abs=0.05)
            assert tracker.cmc.cache["pan:60"][0, 2] == pytest.approx(0.0, abs=0.05)
            assert isinstance(tracker.cmc, SparseCMCComputer)
    # With CMC the residual speed of a fruit at rest on the wall is the low regime (s < tau_low = 1.5);
    # without it the whole camera motion is seen (the medium regime).
    assert speeds["true"] < 1.5 and speeds["false"] > 1.5
    assert speeds["false"] == pytest.approx(4.0, abs=0.5)


def test_process_noise_modes_change_the_output(sequence):
    frames, detections, truth, meta = sequence
    # Two fruits in single file, 6 px apart, that start moving at 8 px per frame. With the medium
    # multiplier at that speed (low_mid) the filter lags by 12 px at the second fast frame: the
    # leader's prediction then overlaps the follower's box more than its own (IoU 0.35 > 0.3) and
    # the pairing goes wrong; with the other motion models the fruits are tracked to the end.
    dets = {}
    for t in range(80):
        shift = 0.0 if t < 35 else 8.0 * (t - 35)
        dets[t] = np.array([[200.0 + shift - 7, 100, 14, 14, 0.9], [180.0 + shift - 7, 100, 14, 14, 0.9]])
    small = SequenceMeta(width=meta.width, height=meta.height, n_frames=len(dets))
    outputs = {mode: run(None, dets, small, [f"tracker.process_noise={mode}"]) for mode in ("cv", "fixed", "low_mid", "mid_high", "all")}
    for mode in ("cv", "fixed", "mid_high", "all"):
        assert unique_ids(outputs[mode].tracks) == [1, 2]
        assert outputs[mode].tracks[:, 0].max() == len(dets)
    # in low_mid one fruit is lost at 1-based frame 39, the other at frame 41, and the tracks
    # created afterwards never reach min_hits: nothing is reported after frame 40
    late = outputs["low_mid"].tracks[outputs["low_mid"].tracks[:, 0] >= 39]
    assert len(late) == 2 and outputs["low_mid"].tracks[:, 0].max() == 40
    assert not np.array_equal(outputs["low_mid"].tracks, outputs["fixed"].tracks)
    assert not np.array_equal(outputs["low_mid"].tracks, outputs["all"].tracks)


def test_tracker_options_merge_defaults_and_validate():
    options = tracker_options(read_config(["tracker.metric=siou", "tracker.process_noise=fixed"]))
    assert options.metric == "siou" and options.process_noise == "fixed"
    assert options.first_stage_threshold == 0.3 and options.det_thresh == 0.25     # aligned with detector.conf
    assert options.second_stage_threshold == 0.5 and options.track_buffer == 30    # paper
    assert options.adaptive.tau_low == 1.5 and options.gaussian.alpha == 0.30
    bare = tracker_options(None)
    assert bare.metric == "gaussian" and bare.process_noise == "all" and bare.reid.backend == "fastreid"
    with pytest.raises(ValueError):
        tracker_options(read_config(["tracker.metric=nope"]))
    with pytest.raises(ValueError):
        tracker_options(read_config(["tracker.process_noise=deepocsort"]))
