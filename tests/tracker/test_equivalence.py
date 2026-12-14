"""With every improvement off, the extended tracker is the original DeepOCSort frame by frame."""
from types import SimpleNamespace

import numpy as np
import pytest

import scenario
from lytrack.tracker import LyOCSort, build_metric
from lytrack.tracker import tracker as extension
from lytrack.tracker._upstream import load_upstream

cv2 = pytest.importorskip("cv2")
upstream = load_upstream()

DETECTIONS = dict(det_thresh=0.6, max_age=30, min_hits=3, iou_threshold=0.3, asso_func="iou")


def numpy_needs_scalar_shim():
    try:
        float(np.array([1.0]))
    except TypeError:
        return True
    return False


def to_xyxy(detections):
    detections = np.asarray(detections, dtype=float).reshape(-1, 5)
    return np.column_stack((detections[:, :2], detections[:, :2] + detections[:, 2:4], detections[:, 4]))


@pytest.fixture(scope="module")
def sequence():
    cv2.setRNGSeed(0)
    frames, detections, truth = scenario.build()
    return frames, detections, truth


def run_extended(frames, detections, cmc):
    """LyOCSort with metric IoU, the upstream thresholds in both rounds, the upstream motion model
    and no appearance model, i.e. with nothing of Sec. III-C2 / III-C3 switched on."""
    tracker = LyOCSort(DETECTIONS["det_thresh"], max_age=DETECTIONS["max_age"], min_hits=DETECTIONS["min_hits"],
                       iou_threshold=DETECTIONS["iou_threshold"], asso_func="iou", embedding_off=True, cmc_off=not cmc,
                       second_stage_func=build_metric("iou"), second_stage_threshold=DETECTIONS["iou_threshold"],
                       process_noise="deepocsort", embedder=None)
    return [tracker.update(to_xyxy(detections[t]), None if frames is None else frames[t], f"seq:{t}")[:, :5]
            for t in range(len(detections))]


def run_original(frames, detections, cmc, tmp_path, monkeypatch):
    """The vendored ``OCSort`` itself, unmodified.

    Its constructor looks for cached camera-motion files and writes its embedding cache below the
    working directory, so it runs in an empty temporary directory. CMC uses the repository's own
    sparse optical-flow method (``CMCComputer(method="sparse")``) instead of those MOT files. On
    NumPy >= 2 the upstream ``unfreeze`` cannot convert one-element arrays with ``float()``; there the
    upstream module is pointed at ``KalmanFilterCompatible`` for the duration of the run, which is
    the upstream method with only that conversion made explicit.
    """
    monkeypatch.chdir(tmp_path)
    for name in ("MOT17_ablation", "MOT20_ablation", "MOTChallenge"):
        (tmp_path / "cache" / "cmc_files" / name).mkdir(parents=True, exist_ok=True)
    if numpy_needs_scalar_shim():
        monkeypatch.setattr(upstream.kalmanfilter, "KalmanFilterNew", extension.KalmanFilterCompatible)
    original = upstream.ocsort.OCSort(DETECTIONS["det_thresh"], max_age=DETECTIONS["max_age"], min_hits=DETECTIONS["min_hits"],
                                      iou_threshold=DETECTIONS["iou_threshold"], asso_func="iou", embedding_off=True,
                                      cmc_off=not cmc, args=SimpleNamespace(dataset="dance"))
    original.cmc = upstream.cmc.CMCComputer(method="sparse")
    outputs = []
    height, width = (frames[0].shape[:2] if frames else (scenario.HEIGHT, scenario.WIDTH))
    for t in range(len(detections)):
        image = None if frames is None else frames[t]
        if image is None:
            image = np.zeros((height, width, 3), dtype=np.uint8)   # only used for the scale (1.0) in the original
        tensor = image.transpose(2, 0, 1)[None]                    # the original rescales by H / H and W / W
        outputs.append(original.update(to_xyxy(detections[t]), tensor, image, f"seq:{t}"))
    return outputs


@pytest.mark.parametrize("cmc", [True, False])
def test_all_improvements_off_matches_the_original_frame_by_frame(sequence, tmp_path, monkeypatch, cmc):
    frames, detections, truth = sequence
    cv2.setRNGSeed(0)
    ours = run_extended(frames if cmc else None, detections, cmc)
    cv2.setRNGSeed(0)
    theirs = run_original(frames if cmc else None, detections, cmc, tmp_path, monkeypatch)
    assert len(ours) == len(theirs) == len(detections)
    reported = 0
    for t, (mine, origin) in enumerate(zip(ours, theirs)):
        assert mine.shape == origin.shape, t
        assert np.array_equal(mine, origin), t           # boxes, ids and row order, to the last bit
        reported += len(origin)
    assert reported > 400                                   # the comparison is not vacuous
    # the sequence exercises the parts the extensions replace: a fruit seen again after a miss
    # (the re-update of the filter) and, with CMC, a camera that pans and stops.
    ids = sorted({int(row[4]) for rows in ours for row in rows})
    assert len(ids) >= 5


def test_switching_an_improvement_on_changes_the_original(sequence):
    frames, detections, truth = sequence
    cv2.setRNGSeed(0)
    baseline = run_extended(None, detections, cmc=False)

    def variant(**changes):
        settings = dict(DETECTIONS, embedding_off=True, cmc_off=True, second_stage_func=build_metric("iou"),
                        second_stage_threshold=0.3, process_noise="deepocsort", embedder=None)
        settings.update(changes)
        tracker = LyOCSort(settings.pop("det_thresh"), max_age=settings.pop("max_age"), min_hits=settings.pop("min_hits"),
                           iou_threshold=settings.pop("iou_threshold"), asso_func=settings.pop("asso_func"),
                           embedding_off=settings.pop("embedding_off"), cmc_off=settings.pop("cmc_off"), **settings)
        return [tracker.update(to_xyxy(detections[t]), None, f"seq:{t}")[:, :5] for t in range(len(detections))]

    gaussian = variant(second_stage_func=build_metric("gaussian", (scenario.WIDTH, scenario.HEIGHT)), second_stage_threshold=0.5)
    assert not all(np.array_equal(a, b) for a, b in zip(baseline, gaussian))
