"""Tracking metrics through the vendored TrackEval, on small clips whose values are worked out by hand."""
import contextlib
import io
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from helpers import read_config

from lytrack import evaluation, formats

ROOT = Path(__file__).resolve().parents[2]
VENDORED = ROOT / "third_party" / "TrackEval"
METRICS = ("HOTA", "MOTA", "IDF1", "IDSW")


def track(identity, x, y, frames):
    """MOT rows of one still 10 x 10 box, reported with ``identity`` in ``frames``."""
    return [[frame, identity, float(x), float(y), 10.0, 10.0, 0.9] for frame in frames]


# sequence name: (ground-truth rows, tracker rows); the ground truth uses the first six columns
CLIPS = {
    # two fruits in two frames, the tracker keeps both identities
    "perfect": (track(1, 100, 100, [1, 2]) + track(2, 200, 100, [1, 2]),) * 2,
    # the second fruit is id 2 in frames 1-2 and id 3 in frames 3-5: one identity switch
    "switch": (track(1, 100, 100, range(1, 6)) + track(2, 200, 100, range(1, 6)),
               track(1, 100, 100, range(1, 6)) + track(2, 200, 100, [1, 2]) + track(3, 200, 100, [3, 4, 5])),
    # one fruit; the tracker box lies 5.5 px to the right: intersection 45, union 155, IoU 0.29
    "offset": (track(1, 100, 100, [1]), track(1, 105.5, 100, [1])),
    # the fruit is seen in frames 1-2; the tracker also reports it in frame 3, where there is no fruit
    "tail": (track(1, 100, 100, [1, 2]), track(1, 100, 100, [1, 2, 3])),
}

EXPECTED = {
    "perfect": {"HOTA": 100.0, "MOTA": 100.0, "IDF1": 100.0, "IDSW": 0.0},
    # MOTA = 1 - (0 FN + 0 FP + 1 IDSW) / 10 boxes. IDTP = 5 + 3, IDFP = IDFN = 2,
    # IDF1 = 2 * 8 / (2 * 8 + 2 + 2). Every box matches, so DetA = 1; the association score of a
    # match is the overlap of the frames of the fruit with those of the tracker identity:
    # AssA = (5 * 5/5 + 2 * 2/5 + 3 * 3/5) / 10 = 0.76 and HOTA = sqrt(DetA * AssA).
    "switch": {"HOTA": 100 * math.sqrt(0.76), "MOTA": 90.0, "IDF1": 80.0, "IDSW": 1.0},
    # IoU 0.29 is below the 0.5 threshold: one miss and one false positive on a single box, MOTA = 1 - 2 / 1.
    # HOTA averages over its 19 localization thresholds 0.05, 0.10, ..., 0.95: the box matches at the
    # five of them up to 0.25 (HOTA 100) and nowhere else (HOTA 0), so 100 * 5 / 19.
    "offset": {"HOTA": 100 * 5 / 19, "MOTA": -100.0, "IDF1": 0.0, "IDSW": 0.0},
    # two of three tracker boxes match: MOTA = 1 - 1 / 2, IDF1 = 2 * 2 / (2 * 2 + 1 + 0),
    # DetA = 2 / 3 and AssA = 2 / 3 (the tracker identity lives in three frames, the fruit in two)
    "tail": {"HOTA": 200 / 3, "MOTA": 50.0, "IDF1": 80.0, "IDSW": 0.0},
}
FRAMES = {"perfect": 2, "switch": 5, "offset": 1, "tail": 3}  # by hand


def mot_text(rows, trailing):
    return "".join(f"{int(r[0])},{int(r[1])},{r[2]:g},{r[3]:g},{r[4]:g},{r[5]:g}," + trailing + "\n"
                   for r in rows)


def write_mot(path, rows):
    """A MOT track file as the tracker writes it: ten columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(mot_text(rows, "0.9,-1,-1,-1"), encoding="utf-8")


def write_ground_truth(root, sequence, rows):
    file = root / "gt" / sequence / "gt" / "gt.txt"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(mot_text(rows, "1,1,1"), encoding="utf-8")  # counted, class 1, visible


def write_tracker(root, sequence, rows, tracker="hand"):
    file = root / "trackers" / tracker / "data" / f"{sequence}.txt"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(mot_text(rows, "0.9,-1,-1,-1"), encoding="utf-8")


def run(layout, sequences, cfg=None):
    gt_dir, trackers_dir = layout
    return evaluation.tracking_metrics(gt_dir, sequences, trackers_dir, cfg)


@pytest.fixture
def layout(tmp_path):
    """The four clips in the TrackEval layout, written by hand; returns ``(gt_dir, trackers_dir)``."""
    for sequence, (gt_rows, tracker_rows) in CLIPS.items():
        write_ground_truth(tmp_path, sequence, gt_rows)
        write_tracker(tmp_path, sequence, tracker_rows)
    return str(tmp_path / "gt"), str(tmp_path / "trackers")


def trackeval_direct(layout, sequences, out_dir):
    """The same evaluation through the TrackEval API alone, without ``lytrack.evaluation``."""
    gt_dir, trackers_dir = layout
    sys.path.insert(0, str(VENDORED))
    aliases = {"float": float, "int": int}  # removed from NumPy, still used by this TrackEval commit
    missing = [name for name in aliases if not hasattr(np, name)]
    for name in missing:
        setattr(np, name, aliases[name])
    try:
        import trackeval

        dataset = trackeval.datasets.MotChallenge2DBox({
            "GT_FOLDER": gt_dir, "TRACKERS_FOLDER": trackers_dir, "OUTPUT_FOLDER": str(out_dir),
            "BENCHMARK": "TEST", "SPLIT_TO_EVAL": "train", "SKIP_SPLIT_FOL": True,
            "SEQ_INFO": {sequence: FRAMES[sequence] for sequence in sequences},
            "TRACKERS_TO_EVAL": ["hand"], "CLASSES_TO_EVAL": ["pedestrian"],
            "TRACKER_SUB_FOLDER": "data", "PRINT_CONFIG": False,
        })
        metrics = [getattr(trackeval.metrics, name)({"THRESHOLD": 0.5, "PRINT_CONFIG": False})
                   for name in ("HOTA", "CLEAR", "Identity")]
        config = trackeval.Evaluator.get_default_eval_config()
        config.update({"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                       "PLOT_CURVES": False, "LOG_ON_ERROR": None})
        with contextlib.redirect_stdout(io.StringIO()):
            output_res, output_msg = trackeval.Evaluator(config).evaluate([dataset], metrics)
        assert output_msg["MotChallenge2DBox"]["hand"] == "Success"
    finally:
        for name in missing:
            delattr(np, name)
    res = output_res["MotChallenge2DBox"]["hand"]
    fields = {"HOTA": ("HOTA", "HOTA"), "MOTA": ("CLEAR", "MOTA"),
              "IDF1": ("Identity", "IDF1"), "IDSW": ("CLEAR", "IDSW")}
    # the summary tables of TrackEval: array fields (HOTA over its 19 thresholds) averaged per sequence
    return {name: (1 if name == "IDSW" else 100)
            * float(np.mean([np.mean(res[seq]["pedestrian"][metric][field]) for seq in sequences]))
            for name, (metric, field) in fields.items()}


def test_hota_is_averaged_over_the_localization_thresholds(layout, tmp_path):
    """HOTA is the mean over TrackEval's 19 thresholds, not the value at the lowest one (0.05)."""
    gt_dir, trackers_dir = layout
    trackeval = evaluation.tracking.import_trackeval()
    dataset = trackeval.datasets.MotChallenge2DBox({
        "GT_FOLDER": gt_dir, "TRACKERS_FOLDER": trackers_dir, "OUTPUT_FOLDER": str(tmp_path / "out"),
        "BENCHMARK": "TEST", "SPLIT_TO_EVAL": "train", "SKIP_SPLIT_FOL": True,
        "SEQ_INFO": {"offset": 1}, "TRACKERS_TO_EVAL": ["hand"], "CLASSES_TO_EVAL": ["pedestrian"],
        "TRACKER_SUB_FOLDER": "data", "PRINT_CONFIG": False,
    })
    metrics = [trackeval.metrics.HOTA({"THRESHOLD": 0.5, "PRINT_CONFIG": False})]
    config = trackeval.Evaluator.get_default_eval_config()
    config.update({"PRINT_RESULTS": False, "PRINT_CONFIG": False, "TIME_PROGRESS": False,
                   "PLOT_CURVES": False, "LOG_ON_ERROR": None})
    with evaluation.tracking._legacy_numpy_aliases(), contextlib.redirect_stdout(io.StringIO()):
        output_res, _ = trackeval.Evaluator(config).evaluate([dataset], metrics)
    per_threshold = output_res["MotChallenge2DBox"]["hand"]["offset"]["pedestrian"]["HOTA"]["HOTA"]
    assert len(per_threshold) == 19
    assert per_threshold == pytest.approx([1.0] * 5 + [0.0] * 14)  # IoU 0.29 clears 0.05 ... 0.25
    assert run(layout, ["offset"])["HOTA"] == pytest.approx(100 * np.mean(per_threshold))
    assert 100 * per_threshold[0] == 100.0  # "HOTA(0)" would be a different number


@pytest.mark.parametrize("sequence", sorted(CLIPS))
def test_tracking_metrics_hand_values(layout, sequence, capsys):
    result = run(layout, [sequence])
    assert result == pytest.approx(EXPECTED[sequence])
    assert all(math.isfinite(value) for value in result.values())
    assert capsys.readouterr().out == ""  # the progress lines of TrackEval stay inside


def test_metrics_are_averaged_over_sequences(layout):
    sequences = ["perfect", "switch", "tail"]
    result = run(layout, sequences)
    assert result == pytest.approx({metric: sum(EXPECTED[s][metric] for s in sequences) / len(sequences)
                                    for metric in METRICS})
    assert result["IDSW"] == pytest.approx(1 / 3)  # pooled over the clips it would be 1
    assert result["MOTA"] == pytest.approx(80.0)  # pooled: 1 - (1 + 1) / 16 = 87.5


def test_tracking_metrics_matches_a_direct_trackeval_call(layout, tmp_path):
    sequences = ["perfect", "switch", "offset", "tail"]
    assert run(layout, sequences) == pytest.approx(trackeval_direct(layout, sequences, tmp_path / "out"))
    assert (tmp_path / "out" / "hand" / "pedestrian_summary.txt").is_file()  # TrackEval really ran
    assert run(layout, ["switch"]) == pytest.approx(trackeval_direct(layout, ["switch"], tmp_path / "out2"))


def test_ground_truth_in_the_tracker_format_is_accepted(tmp_path):
    # The smoke pipeline copies <seq>/gt.txt as lytrack.formats.write_tracks wrote it (rows end in
    # conf,-1,-1,-1) straight into <gt_dir>/<seq>/gt/gt.txt and lists the sequence in seqmap.ini.
    sequences = ["perfect", "switch", "tail"]
    gt_dir = tmp_path / "gt"
    ignored = CLIPS["perfect"][0] + [[3, 9, 50.0, 50.0, 10.0, 10.0, 0.0]]  # conf 0: not a fruit
    formats.write_tracks(gt_dir / "perfect" / "gt" / "gt.txt", np.array(ignored))
    formats.write_tracks(gt_dir / "tail" / "gt" / "gt.txt", np.array(CLIPS["tail"][0]))
    # the ground truth of "switch" in the MOT form, with one row flagged 0: not a fruit either
    mot_gt = gt_dir / "switch" / "gt" / "gt.txt"
    mot_gt.parent.mkdir(parents=True)
    mot_gt.write_text(mot_text(CLIPS["switch"][0], "1,1,1") + "4,9,50,50,10,10,0,1,1\n", encoding="utf-8")
    for sequence in sequences:
        formats.write_tracks(tmp_path / "tracks" / f"{sequence}.txt", np.array(CLIPS[sequence][1]))
    (gt_dir / "seqmap.ini").write_text("name\n" + "".join(f"{s}\n" for s in sequences), encoding="utf-8")
    result = run((str(gt_dir), str(tmp_path / "tracks")), sequences, read_config())
    assert result == pytest.approx({metric: sum(EXPECTED[s][metric] for s in sequences) / len(sequences)
                                    for metric in METRICS})
    # the dropped rows are no fruit: with one counted, its sequence would have a miss
    assert result["MOTA"] == pytest.approx((100 + 90 + 50) / 3)
    # a ground truth made of flagged rows only has nothing to evaluate
    formats.write_tracks(gt_dir / "tail" / "gt" / "gt.txt", np.array([[1, 1, 100.0, 100.0, 10.0, 10.0, 0.0]]))
    with pytest.raises(ValueError, match="no ground-truth box"):
        run((str(gt_dir), str(tmp_path / "tracks")), ["tail"])


def test_tracker_rows_after_the_last_ground_truth_frame_are_evaluated(tmp_path):
    # length from the ground truth alone would make TrackEval reject frame 3
    write_ground_truth(tmp_path, "tail", CLIPS["tail"][0])
    write_tracker(tmp_path, "tail", CLIPS["tail"][1])
    assert run((str(tmp_path / "gt"), str(tmp_path / "trackers")), ["tail"]) == pytest.approx(EXPECTED["tail"])


def test_plain_mot_folder_is_staged(tmp_path, layout):
    gt_dir, _ = layout
    plain = tmp_path / "plain"
    for sequence, (_, tracker_rows) in CLIPS.items():
        write_mot(plain / f"{sequence}.txt", tracker_rows)
    for sequence in CLIPS:
        assert evaluation.tracking_metrics(gt_dir, [sequence], str(plain)) == pytest.approx(EXPECTED[sequence])
    assert sorted(path.name for path in plain.iterdir()) == sorted(f"{s}.txt" for s in CLIPS)  # left as found


def test_matching_threshold_comes_from_the_config(layout):
    at_half = run(layout, ["offset"])
    at_quarter = run(layout, ["offset"], read_config(["evaluation.trackeval_threshold=0.25"]))
    assert (at_half["MOTA"], at_half["IDF1"]) == (-100.0, 0.0)
    assert (at_quarter["MOTA"], at_quarter["IDF1"], at_quarter["IDSW"]) == (100.0, 100.0, 0.0)
    # HOTA has its own localization thresholds and does not follow this one
    assert (at_half["HOTA"], at_quarter["HOTA"]) == (100 * 5 / 19, 100 * 5 / 19)
    assert run(layout, ["offset"], {"evaluation": {"trackeval_threshold": 0.25}}) == at_quarter


def test_metric_names_come_from_the_config(layout):
    cfg = read_config(["evaluation.trackeval_metrics=[HOTA, MOTA, IDSW]"])
    assert set(run(layout, ["switch"], cfg)) == {"HOTA", "MOTA", "IDSW"}
    assert set(run(layout, ["switch"], read_config(["evaluation.trackeval_metrics=[DetA, OWTA]"]))) == {"DetA", "OWTA"}
    with pytest.raises(ValueError, match="unknown tracking metric"):
        run(layout, ["switch"], {"evaluation": {"trackeval_metrics": ["HOTA_TP"]}})  # not a summary field
    assert set(run(layout, ["switch"])) == set(METRICS)


def test_prepare_functions_lay_out_trackeval_input(tmp_path):
    # the tracker's own files: <videos>/<seq>/gt.txt and <tracks>/<seq>.txt
    for sequence, (gt_rows, tracker_rows) in CLIPS.items():
        write_mot(tmp_path / "videos" / sequence / "gt.txt", gt_rows)
        write_mot(tmp_path / "tracks" / f"{sequence}.txt", tracker_rows)
    sequences = ["perfect", "switch"]
    gt_dir = evaluation.prepare_ground_truth(str(tmp_path / "videos"), str(tmp_path / "gt"), sequences)
    tracker_dir = evaluation.prepare_tracker_folder(str(tmp_path / "tracks"), str(tmp_path / "trackers"),
                                                    sequences, "lytracknet")
    assert Path(gt_dir) == tmp_path / "gt"
    assert tracker_dir == tmp_path / "trackers" / "lytracknet"
    assert (tmp_path / "gt" / "seqmap.ini").read_text(encoding="utf-8") == "name\nperfect\nswitch\n"
    for sequence in sequences:
        gt_file = tmp_path / "gt" / sequence / "gt" / "gt.txt"
        assert formats.read_tracks(gt_file)[:, :6] == pytest.approx(np.array(CLIPS[sequence][0])[:, :6])
        assert [line.endswith(",1,1,1") for line in gt_file.read_text(encoding="utf-8").splitlines()] == [True] * len(CLIPS[sequence][0])
        copied = tmp_path / "trackers" / "lytracknet" / "data" / f"{sequence}.txt"
        assert copied.read_bytes() == (tmp_path / "tracks" / f"{sequence}.txt").read_bytes()
    mean = {metric: (EXPECTED["perfect"][metric] + EXPECTED["switch"][metric]) / 2 for metric in METRICS}
    assert run((gt_dir, str(tmp_path / "trackers")), sequences) == pytest.approx(mean)

    # arrays held in memory work as well, and a later call extends the sequence list
    evaluation.prepare_ground_truth({"offset": np.array(CLIPS["offset"][0])}, str(gt_dir), ["offset"])
    evaluation.prepare_tracker_folder({"offset": np.array(CLIPS["offset"][1])}, str(tmp_path / "trackers"),
                                      ["offset"], "lytracknet")
    assert (tmp_path / "gt" / "seqmap.ini").read_text(encoding="utf-8") == "name\nperfect\nswitch\noffset\n"
    assert run((gt_dir, str(tmp_path / "trackers")), ["offset"]) == pytest.approx(EXPECTED["offset"])


def test_tracking_metrics_reports_bad_input(tmp_path, layout):
    gt_dir, trackers_dir = layout
    with pytest.raises(FileNotFoundError, match="nowhere"):
        run(layout, ["nowhere"])
    with pytest.raises(ValueError, match="at least one sequence"):
        run(layout, [])
    with pytest.raises(ValueError, match="neither holds"):
        evaluation.tracking_metrics(gt_dir, ["perfect"], gt_dir)  # not a folder of tracker results
    write_ground_truth(tmp_path, "empty", [])
    with pytest.raises(ValueError, match="no ground-truth box"):
        run(layout, ["empty"])
    (Path(trackers_dir) / "second" / "data").mkdir(parents=True)
    with pytest.raises(ValueError, match="exactly one"):
        run(layout, ["perfect"])


def test_upstream_copy_and_numpy_are_left_alone(tmp_path, layout, capsys):
    assert (VENDORED / "LICENSE").is_file() and (VENDORED / "SOURCES.md").is_file()
    module = evaluation.tracking.import_trackeval()
    assert Path(module.__file__).resolve().parent.parent == VENDORED.resolve()
    error_log = VENDORED / "error_log.txt"
    existed = error_log.exists()
    aliases = {name: hasattr(np, name) for name in ("float", "int")}
    # the same identity twice in one frame: TrackEval refuses it, and the error must surface here
    write_tracker(tmp_path / "failing", "perfect", CLIPS["perfect"][1] * 2, tracker="duplicate")
    with pytest.raises(Exception):
        evaluation.tracking_metrics(layout[0], ["perfect"], str(tmp_path / "failing"))
    assert error_log.exists() == existed  # no log written into the vendored copy
    assert not list(VENDORED.rglob("__pycache__")), "bytecode caches written into the vendored copy"
    assert {name: hasattr(np, name) for name in aliases} == aliases  # aliases withdrawn again
    assert capsys.readouterr().out == ""
    assert run(layout, ["perfect"]) == pytest.approx(EXPECTED["perfect"])  # still usable afterwards
