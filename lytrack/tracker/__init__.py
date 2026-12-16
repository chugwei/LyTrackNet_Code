"""Tracker stage of LyTrackNet: improved DeepOCSort (Sec. III-C1 to III-C3).

Entry point: :func:`track_sequence`. Extensions over DeepOCSort are switches:

* ``tracker.metric`` (``iou | diou | ciou | eiou | siou | giou | gaussian``): similarity of the
  second-stage association, Eq. (7)-(10), gated by ``tracker.second_stage_threshold``.
* ``tracker.process_noise`` (``cv | fixed | low_mid | mid_high | all``): motion model of the
  Kalman filter, Eq. (11)-(13) and Table tab:identity.
* ``tracker.cmc``: camera motion compensation on / off.
* ``tracker.reid``: appearance model (``enabled``, ``backend``, ``model``, ``weights``).

Keys of ``tracker`` that the configuration file does not list keep the DeepOCSort defaults; they live in
:data:`DEFAULTS` here and are merged with the ``tracker`` section of the configuration.
"""
from __future__ import annotations

import itertools
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from lytrack.config import Config, deep_update
from lytrack.formats import SequenceMeta, TRACK_COLUMNS

from .appearance import BACKENDS, build_backend
from .metrics import METRIC_NAMES, build_metric, eiou, gaussian_iou, siou
from .motion import MODES, ProcessNoise, detector_scale, multipliers, regime
from .tracker import AdaptiveKalmanBoxTracker, LyOCSort, SparseCMCComputer

__all__ = [
    "BACKENDS",
    "DEFAULTS",
    "METRIC_NAMES",
    "MODES",
    "AdaptiveKalmanBoxTracker",
    "LyOCSort",
    "ProcessNoise",
    "SparseCMCComputer",
    "TrackResult",
    "build_backend",
    "build_metric",
    "build_tracker",
    "detector_scale",
    "eiou",
    "gaussian_iou",
    "multipliers",
    "regime",
    "siou",
    "track_sequence",
    "tracker_options",
]

# DeepOCSort defaults of the upstream repository for the keys the configuration file does not list.
# ``first_stage_threshold`` is the IoU gate of the first (cascaded) association; the second-stage
# threshold (0.50) is ``tracker.second_stage_threshold`` in the default configuration.
DEFAULTS: Dict = {
    "det_thresh": 0.25,
    "first_stage_threshold": 0.3,
    "min_hits": 3,
    "inertia": 0.2,
    "delta_t": 3,
    "w_association_emb": 0.75,
    "alpha_fixed_emb": 0.95,
    "aw_param": 0.5,
    "aw_off": False,
    "velocity_ratio": 0.125,  # std_weight_velocity / std_weight_position of DeepOCSort, see motion.ProcessNoise
    "reid": {"enabled": True, "backend": "fastreid", "model": "sbs_R50", "weights": None, "device": None},
}


def tracker_options(cfg=None) -> Config:
    """Merge the ``tracker`` section of ``cfg`` with :data:`DEFAULTS` (all defaults when ``cfg`` is None)."""
    section: Dict = {}
    detector: Dict = {}
    if cfg is not None:
        section = dict(cfg.get("tracker") or {})
        detector = dict(cfg.get("detector") or {})
    options = Config(deep_update(DEFAULTS, section))
    options.setdefault("metric", "gaussian")
    options.setdefault("second_stage_threshold", 0.5)
    options.setdefault("process_noise", "all")
    options.setdefault("cmc", True)
    options.setdefault("track_buffer", 30)
    options.setdefault("adaptive", {})
    options.setdefault("gaussian", {})
    options["imgsz"] = detector.get("imgsz", 640)  # detector input, the pixel system of Eq. (11)-(13)
    if options.metric not in METRIC_NAMES:
        raise ValueError(f"tracker.metric={options.metric!r}; choose one of {METRIC_NAMES}")
    if options.process_noise not in MODES:
        raise ValueError(f"tracker.process_noise={options.process_noise!r}; choose one of {MODES}")
    if options.reid.get("backend") not in BACKENDS:
        raise ValueError(f"tracker.reid.backend={options.reid.get('backend')!r}; choose one of {BACKENDS}")
    return options


def build_process_noise(options) -> ProcessNoise:
    """Process noise of Eq. (12)-(13) for one sequence; ``options`` needs ``scale`` (detector resize factor)."""
    adaptive = options.get("adaptive", {})
    return ProcessNoise(
        tau_low=float(adaptive.get("tau_low", 1.5)),
        tau_high=float(adaptive.get("tau_high", 6.0)),
        lambda_xy=tuple(float(adaptive.get("lambda_xy", {}).get(key, value)) for key, value in zip(("low", "mid", "high"), (0.3, 1.0, 2.8))),
        lambda_s=tuple(float(adaptive.get("lambda_s", {}).get(key, value)) for key, value in zip(("low", "mid", "high"), (0.3, 1.0, 2.2))),
        q_base_xy=float(adaptive.get("q_base_xy", 0.35)),
        q_base_s=float(adaptive.get("q_base_s", 0.10)),
        velocity_ratio=float(options.get("velocity_ratio", 0.125)),
        scale=float(options.get("scale", 1.0)),
    )


@dataclass
class TrackResult:
    tracks: np.ndarray      # (n, 10) MOT rows: 1-based frame, 1-based id, x, y, w, h, conf, -1, -1, -1
    seconds: List[float]    # wall-clock seconds per processed frame, in order


class _FrameSource:
    """Yields the BGR frames of a sequence: a caller-provided iterable, or the video named by ``meta``."""

    def __init__(self, frames: Optional[Iterable[np.ndarray]], meta: SequenceMeta, wanted: bool):
        self._iterator = None
        self._capture = None
        self._exhausted = False
        self.available = False
        if frames is not None:
            self._iterator = iter(frames)
            self.available = True
        elif wanted and meta.video:
            import cv2

            path = Path(meta.video)
            if path.is_file():
                self._capture = cv2.VideoCapture(str(path))
                self.available = self._capture.isOpened()

    def next(self):
        if self._exhausted:
            return None
        if self._iterator is not None:
            try:
                return next(self._iterator)
            except StopIteration:
                self._exhausted = True
                return None
        if self._capture is not None:
            ok, image = self._capture.read()
            if not ok:
                self._exhausted = True
                self._capture.release()
                return None
            return image
        return None

    def close(self):
        if self._capture is not None:
            self._capture.release()



def build_tracker(meta: SequenceMeta, cfg=None, *, backend="config") -> LyOCSort:
    """Build the tracker of one sequence from ``cfg`` (the same object :func:`track_sequence` runs).

    ``backend`` is an appearance backend instance, ``"config"`` to build the one named by
    ``cfg.tracker.reid`` (needs a checkpoint when it is FastReID), or ``None`` for no appearance.
    """
    options = tracker_options(cfg)
    options["scale"] = detector_scale(meta.width, meta.height, options["imgsz"])
    reid = options.reid
    embedder = None
    if backend == "config":
        embedder = build_backend(reid) if reid.get("enabled", True) else None
    else:
        embedder = backend
    return LyOCSort(
        options.get("det_thresh", 0.25),
        max_age=int(options.get("track_buffer", 30)),
        min_hits=int(options.get("min_hits", 3)),
        iou_threshold=float(options.get("first_stage_threshold", 0.3)),
        delta_t=int(options.get("delta_t", 3)),
        inertia=float(options.get("inertia", 0.2)),
        w_association_emb=float(options.get("w_association_emb", 0.75)),
        alpha_fixed_emb=float(options.get("alpha_fixed_emb", 0.95)),
        aw_param=float(options.get("aw_param", 0.5)),
        aw_off=bool(options.get("aw_off", False)),
        cmc_off=not bool(options.get("cmc", True)),
        second_stage_func=build_metric(options.metric, (meta.width, meta.height), options.get("gaussian")),
        second_stage_threshold=float(options.get("second_stage_threshold", 0.5)),
        process_noise=options.process_noise,
        noise=build_process_noise(options),
        embedder=embedder,
    )


_SEQUENCE_IDS = itertools.count()


def track_sequence(detections: Dict[int, np.ndarray], meta: SequenceMeta, cfg=None, *, frames=None) -> TrackResult:
    """Track one sequence. `detections` maps a 0-based frame to an (n, 5) array in original-frame
    pixels; frames without detections may be missing. `meta` gives the original frame size.
    The number of frames is meta.n_frames, or max(detections) + 1 when it is 0.

    Camera motion compensation and appearance features need the frames. They are taken from
    ``meta.video`` (when it names a readable video file) or from ``frames``, an iterable of BGR
    frames in original resolution (the frame index is the position in the iterable). Without
    frames the sequence still runs: CMC applies the identity and no appearance feature is used,
    and a warning is issued.

    Coordinate conversion (the only place of the pipeline where it happens): detections and output
    are in original-frame pixels; the speed thresholds and the process noise of the paper are
    in pixels of the 640 x 640 detector input and are converted with the detector resize factor
    ``r = min(imgsz / meta.width, imgsz / meta.height)`` — speeds are multiplied by ``r``, variances
    divided by ``r^2`` (``lytrack.tracker.motion``).
    """
    options = tracker_options(cfg)
    n_frames = int(meta.n_frames or 0)
    if n_frames <= 0:
        n_frames = max(detections) + 1 if detections else 0

    reid = options.reid
    wants_frames = bool(options.cmc) or bool(reid.get("enabled", True))
    source = _FrameSource(frames, meta, wants_frames)
    backend = None
    if reid.get("enabled", True):
        if source.available:
            backend = build_backend(reid)
        else:
            warnings.warn(
                "Appearance features are enabled but no frame is available for this sequence "
                "(meta.video is empty and frames=None); running without them.",
                RuntimeWarning,
                stacklevel=2,
            )
    if options.cmc and not source.available:
        warnings.warn("Camera motion compensation is enabled but no frame is available; applying the identity.", RuntimeWarning, stacklevel=2)

    tracker = build_tracker(meta, cfg, backend=backend)

    sequence = f"lytrack{next(_SEQUENCE_IDS)}"
    rows: List = []
    seconds: List[float] = []
    try:
        for frame in range(n_frames):
            image = source.next()
            if image is not None and (image.shape[1], image.shape[0]) != (meta.width, meta.height):
                raise ValueError(
                    f"frame {frame} is {image.shape[1]}x{image.shape[0]} but the sequence is declared {meta.width}x{meta.height}; "
                    "frames must be in original resolution"
                )
            det = np.asarray(detections.get(frame, np.empty((0, 5))), dtype=float).reshape(-1, 5)
            boxes = np.column_stack((det[:, 0], det[:, 1], det[:, 0] + np.maximum(det[:, 2], 0), det[:, 1] + np.maximum(det[:, 3], 0)))
            start = time.perf_counter()
            output = tracker.update(np.column_stack((boxes, det[:, 4])), image, f"{sequence}:{frame}")
            seconds.append(time.perf_counter() - start)
            for x1, y1, x2, y2, identity, score in output:
                rows.append((frame + 1, int(identity), x1, y1, x2 - x1, y2 - y1, score, -1.0, -1.0, -1.0))
    finally:
        source.close()
    tracks = np.asarray(rows, dtype=float).reshape(-1, TRACK_COLUMNS) if rows else np.zeros((0, TRACK_COLUMNS))
    return TrackResult(tracks=tracks, seconds=seconds)
