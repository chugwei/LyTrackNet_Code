"""Ablation configurations of the tracker and the pluggable appearance model."""
import os

import numpy as np
import pytest

from helpers import ROOT
from lytrack.config import load_config
from lytrack.formats import SequenceMeta
from lytrack.tracker import METRIC_NAMES, MODES, build_backend, track_sequence, tracker_options
from lytrack.tracker.appearance import HistogramBackend
from lytrack.tracker.motion import detector_scale

import scenario

CONFIGS = ROOT / "configs" / "tracker"


def load(name):
    return load_config(CONFIGS / f"{name}.yaml")


@pytest.mark.parametrize("name", METRIC_NAMES)
def test_metric_configs(name):
    cfg = load(f"metric_{name}")
    assert cfg.tracker.metric == name
    assert cfg.tracker.second_stage_threshold == 0.5
    assert cfg.tracker.process_noise == "all"            # inherited from the default configuration
    assert cfg.tracker.gaussian.beta == 0.60
    options = tracker_options(cfg)
    assert options.metric == name and options.imgsz == 640


@pytest.mark.parametrize("name", MODES)
def test_process_noise_configs(name):
    cfg = load(f"noise_{name}")
    assert cfg.tracker.process_noise == name
    assert cfg.tracker.metric == "gaussian"              # Table tab:identity: motion models with Gaussian IoU
    assert cfg.tracker.adaptive.lambda_xy == {"low": 0.3, "mid": 1.0, "high": 2.8}
    assert cfg.tracker.adaptive.tau_low == 1.5 and cfg.tracker.adaptive.q_base_s == 0.10


def test_switch_configs():
    assert load("no_cmc").tracker.cmc is False
    reid = load("no_reid").tracker.reid
    assert reid.enabled is False and reid.backend == "fastreid" and reid.model == "sbs_R50"
    assert load("metric_gaussian").tracker.reid.enabled is True


def test_every_variant_has_a_file():
    files = sorted(path.stem for path in CONFIGS.glob("*.yaml"))
    assert files == sorted([f"metric_{m}" for m in METRIC_NAMES] + [f"noise_{m}" for m in MODES] + ["no_cmc", "no_reid"])


def _sequence(*fruits):
    rng = np.random.default_rng(0)
    frames, detections, truth = scenario.build(n_frames=60, fruits=fruits, jitter=0.0)
    return frames, detections, truth, SequenceMeta(width=scenario.WIDTH, height=scenario.HEIGHT, fps=30.0, n_frames=60)


def test_appearance_backend_is_pluggable():
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    image[10:30, 20:40] = (200, 40, 60)
    boxes = np.array([[20, 10, 40, 30], [21, 11, 41, 31], [0, 0, 5, 5]], dtype=float)
    backend = build_backend({"enabled": True, "backend": "histogram"})
    assert isinstance(backend, HistogramBackend)
    features = backend.extract(image, boxes)
    assert features.shape == (3, backend.dim)
    assert np.linalg.norm(features, axis=1) == pytest.approx(1.0)
    assert features[0] @ features[1] > 0.99                            # same crop, one pixel shifted
    assert features[0] @ features[2] == pytest.approx(0.0, abs=1e-5)    # different colour
    assert backend.extract(image, np.zeros((0, 4))).shape == (0, backend.dim)
    assert build_backend({"enabled": False, "backend": "fastreid"}) is None
    with pytest.raises(ValueError):
        build_backend({"enabled": True, "backend": "magic"})
    with pytest.raises(FileNotFoundError):
        build_backend({"enabled": True, "backend": "fastreid", "weights": None})


def test_appearance_features_flow_into_the_tracker():
    two = [scenario.Fruit(1, 100, 100, 14, lambda t: (2.0, 0.0), (40, 60, 220)),
           scenario.Fruit(2, 480, 100, 14, lambda t: (-2.0, 0.0), (80, 200, 220))]
    frames, detections, truth, meta = _sequence(*two)
    off = track_sequence(detections, meta, load("no_reid"), frames=frames)
    on = track_sequence(detections, meta, load_config(ROOT / "configs" / "lytracknet.yaml", overrides=["tracker.reid.backend=histogram", "tracker.cmc=false"]),
                        frames=frames)
    assert len({int(v) for v in on.tracks[:, 1]}) == len({int(v) for v in off.tracks[:, 1]}) == 2   # ids kept either way
    assert np.array_equal(on.tracks[:, :2], off.tracks[:, :2])


def test_detector_resize_factor_reaches_the_process_noise():
    # 1440p video: the detector resizes by 0.25, so the paper's 640-pixel thresholds become 6 and
    # 24 original px per frame and Q grows by 1 / r^2 = 16.
    cfg = load_config(ROOT / "configs" / "lytracknet.yaml")
    options = tracker_options(cfg)
    options["scale"] = detector_scale(2560, 1440, options.imgsz)
    from lytrack.tracker import build_process_noise

    noise = build_process_noise(options)
    assert noise.thresholds_in_frame_pixels() == pytest.approx((6.0, 24.0))
    assert noise.matrix(20.0, "all")[0, 0] == pytest.approx(0.35 * 16)    # 5 detector px: medium regime, lambda = 1


@pytest.mark.skipif(os.environ.get("LYTRACK_FASTREID_WEIGHTS") is None, reason="set LYTRACK_FASTREID_WEIGHTS to the sbs-R50 checkpoint")
def test_fastreid_sbs_r50_embeddings():
    pytest.importorskip("fastreid")
    import torch

    torch.set_num_threads(2)
    backend = build_backend({"enabled": True, "backend": "fastreid", "model": "sbs_R50", "weights": os.environ["LYTRACK_FASTREID_WEIGHTS"]})
    assert backend.dim == 2048
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(120, 200, 3), dtype=np.uint8)
    image[30:80, 60:120] = (30, 200, 60)
    boxes = np.array([[60, 30, 120, 80], [62, 31, 122, 82], [130, 20, 180, 70]], dtype=float)
    features = backend.extract(image, boxes)
    assert features.shape == (3, 2048)
    assert np.linalg.norm(features, axis=1) == pytest.approx(1.0, abs=1e-4)
    assert features[0] @ features[1] > features[0] @ features[2]        # near-identical crops are closer
    assert np.allclose(features, backend.extract(image, boxes))          # deterministic
