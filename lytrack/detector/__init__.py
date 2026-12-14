"""LyFocusDet, the detector of LyTrackNet (Sec. III-B), built on ultralytics YOLOv8.

Entry points: :func:`build_model`, :func:`train`, :func:`run_inference`,
:func:`validate`. Importing this package registers the ``MSCAM`` and ``C2f_iRMB``
layers with ultralytics (:mod:`lytrack.detector.register`).

Options that the default configuration does not carry live in :data:`DEFAULTS`
and are overridden by the ``detector`` section of a configuration of the same
name, e.g. ``detector.train.workers=4`` or ``detector.fps=25``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from lytrack.config import deep_update
from lytrack.formats import SequenceMeta, write_detections

from . import modules

MODELS_DIR = Path(__file__).resolve().parent / "models"

#: (p2, mscam, c2f_irmb) -> model YAML; the order is that of Table tab:ablation
MODEL_FILES = {
    (False, False, False): "yolov8s-m1.yaml",
    (True, False, False): "yolov8s-p2-m2.yaml",
    (True, True, False): "yolov8s-p2-mscam-m3.yaml",
    (True, False, True): "yolov8s-p2-irmb-m4.yaml",
    (True, True, True): "yolov8s-p2-mscam-irmb-m5.yaml",
}

#: Defaults of the keys that configs/lytracknet.yaml does not carry
DEFAULTS = {
    "fps": 30.0,  # frame rate recorded for a directory of frames; videos carry their own
    "val_conf": 0.001,  # lowest confidence kept during validation; the precision-recall curve of mAP starts there
    "val_split": "val",  # split that validate() runs on; the tables of the paper use the test split
    "train": {"workers": None, "cache": False, "exist_ok": False},
}

IMAGE_SUFFIXES = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp"}


def _get(cfg, dotted: str, default=None):
    """``cfg.get_path`` when ``cfg`` has it, a dotted lookup in a plain dict otherwise."""
    if hasattr(cfg, "get_path"):
        return cfg.get_path(dotted, default)
    node = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def _options(cfg) -> dict:
    """:data:`DEFAULTS` merged with the matching keys of ``cfg.detector``; also activates the block options."""
    given = {key: value for key, value in (_get(cfg, "detector", {}) or {}).items() if key in DEFAULTS}
    modules.set_options(cfg)
    return deep_update(DEFAULTS, given)


def model_file(cfg) -> Path:
    """Model YAML that ``cfg`` selects: ``detector.model``, else the one its three switches pick."""
    path = _get(cfg, "detector.model")
    if path:
        return Path(str(path))
    switches = (
        bool(_get(cfg, "detector.p2", False)),
        bool(_get(cfg, "detector.mscam", False)),
        bool(_get(cfg, "detector.c2f_irmb", False)),
    )
    try:
        return MODELS_DIR / MODEL_FILES[switches]
    except KeyError:
        shapes = ", ".join(f"p2={int(k[0])} mscam={int(k[1])} c2f_irmb={int(k[2])}" for k in MODEL_FILES)
        raise ValueError(
            f"no model YAML for p2={int(switches[0])} mscam={int(switches[1])} c2f_irmb={int(switches[2])}; "
            f"the five models of the ablation table are: {shapes}. Set detector.model=<yaml> for anything else."
        ) from None


def _device(cfg):
    device = str(_get(cfg, "detector.device", "auto") or "auto").lower()
    return None if device == "auto" else device


def _pretrained(cfg):
    """Weights to start from: a file on disk is passed by absolute path, a name is left to ultralytics."""
    weights = _get(cfg, "detector.weights") or _get(cfg, "detector.pretrained")
    if not weights:
        return False
    path = Path(str(weights))
    return str(path.resolve()) if path.is_file() else str(weights)


def _project(cfg) -> Path:
    """Directory of the runs: ``<output.root>/detector``."""
    return Path(str(_get(cfg, "output.root", "runs"))) / "detector"


def build_model(cfg) -> "ultralytics.YOLO":
    """Model 1-5 chosen by cfg.detector.p2 / mscam / c2f_irmb, or cfg.detector.model when it is a path."""
    from ultralytics import YOLO

    modules.set_options(cfg)
    path = model_file(cfg)
    if not path.is_file():
        raise FileNotFoundError(f"model YAML not found: {path}")
    return YOLO(str(path))


def train(cfg, data_yaml: str) -> Path:
    """Fine-tune with the hyper-parameters in cfg.detector.train; return the path of best.pt."""
    options = _options(cfg)
    params = dict(_get(cfg, "detector.train", {}) or {})
    extra = dict(options["train"])
    if extra.get("workers") is None:  # loader processes do not pay off on a CPU, and do not spawn under pytest on Windows
        device = _device(cfg)
        extra["workers"] = 0 if device == "cpu" or (device is None and not _cuda()) else 8
    params.update(
        data=str(data_yaml),
        imgsz=int(_get(cfg, "detector.imgsz", 640)),
        device=_device(cfg),
        project=str(_project(cfg)),
        name=model_file(cfg).stem,
        pretrained=_pretrained(cfg),
        cos_lr=False,  # the learning rate decays linearly from lr0 to lr0 * lrf (IV-A2)
        plots=False,
    )
    params.update({key: value for key, value in extra.items() if key not in params})
    model = build_model(cfg)
    model.train(**params)
    best = Path(model.trainer.best)
    if not best.is_file():  # only when no epoch could be validated; last.pt then holds the final weights
        best = Path(model.trainer.last)
    return best


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # pragma: no cover - torch is importable wherever this package is
        return False


def _frame_files(source: Path):
    """Image files of ``source``, sorted by name."""
    return [path for path in sorted(source.iterdir(), key=lambda item: item.name) if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES]


def _sequence_meta(source: Path, options: dict, shape=None) -> SequenceMeta:
    """Size, frame rate and length of a directory of frames or of a video; ``shape`` is a (height, width) fallback."""
    import cv2

    if source.is_dir():
        if shape is None:
            first = cv2.imread(str(_frame_files(source)[0]))
            if first is None:
                raise ValueError(f"cannot read the first frame of {source}")
            shape = first.shape[:2]
        return SequenceMeta(
            width=int(shape[1]), height=int(shape[0]), fps=float(options.get("fps", 30.0)), n_frames=0, video=None
        )
    capture = cv2.VideoCapture(str(source))
    fps = 0.0
    if capture.isOpened():
        if shape is None:
            shape = (int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        capture.release()
    if shape is None:
        raise ValueError(f"cannot open the video {source}")
    return SequenceMeta(
        width=int(shape[1]),
        height=int(shape[0]),
        fps=fps if 0 < fps <= 1000 else float(options.get("fps", 30.0)),
        n_frames=0,
        video=str(source),
    )


def run_inference(cfg, source: str, dets_dir: str, seq_name: str) -> Dict[int, np.ndarray]:
    """Run on `source` (a video file, or a directory of frames sorted by name) and write
    <dets_dir>/<seq_name>.txt and .json. Returns {frame: (n, 5) x, y, w, h, conf} in original-frame pixels.
    Weights come from cfg.detector.weights, else cfg.detector.pretrained."""
    from ultralytics import YOLO

    options = _options(cfg)
    weights = _get(cfg, "detector.weights") or _get(cfg, "detector.pretrained")
    if not weights:
        raise ValueError("run_inference needs weights: set detector.weights (or detector.pretrained) to a trained .pt file")
    model = YOLO(str(weights)) if Path(str(weights)).suffix.lower() in {".pt", ".pth"} else build_model(cfg)
    source_path = Path(source)
    if source_path.is_dir():
        files = _frame_files(source_path)
        if not files:
            raise ValueError(f"{source} holds no image files")
        to_run = files
    else:
        to_run = source_path
    results = model.predict(
        source=to_run,
        imgsz=int(_get(cfg, "detector.imgsz", 640)),
        conf=float(_get(cfg, "detector.conf", 0.25)),
        iou=float(_get(cfg, "detector.iou", 0.5)),
        device=_device(cfg),
        stream=True,
        verbose=False,
        save=False,
    )
    meta: Optional[SequenceMeta] = None
    detections: Dict[int, np.ndarray] = {}
    frames = 0
    for frame, result in enumerate(results):
        frames = frame + 1
        if meta is None:  # ultralytics decoded the frame even where cv2 could not: take the size from it
            meta = _sequence_meta(source_path, options, shape=result.orig_shape)
        corners = result.boxes.xyxy.cpu().numpy()
        conf = result.boxes.conf.cpu().numpy()
        if len(corners):  # ultralytics' xyxy -> the top-left xywh of lytrack/formats.py
            detections[frame] = np.concatenate([corners[:, :2], corners[:, 2:4] - corners[:, :2], conf[:, None]], axis=1)
    if meta is None:
        raise ValueError(f"no frame could be read from {source}")
    meta = SequenceMeta(width=meta.width, height=meta.height, fps=meta.fps, n_frames=frames, video=meta.video)
    write_detections(Path(dets_dir) / f"{seq_name}.txt", detections, meta)
    return detections


class _MatchRecorder:
    """Keeps the matches ultralytics makes while validating.

    ``model.add_callback("on_val_batch_end", recorder)`` calls :meth:`__call__` after every batch
    with the validator. Its ``metrics.stats`` then hold one entry per image for ``tp``
    (``(n, 10)``, a column per IoU threshold 0.50, 0.55, ..., 0.95, True where a detection was
    matched), ``conf``, ``pred_cls`` and ``target_cls``. ultralytics clears them as soon as the mAP
    is computed, so they are copied here.
    """

    def __init__(self) -> None:
        self.stats: Dict[str, list] = {}

    def __call__(self, validator) -> None:
        stats = getattr(getattr(validator, "metrics", None), "stats", None)
        if isinstance(stats, dict):  # the lists only grow until the last batch: the latest copy is complete
            self.stats = {key: list(values) for key, values in stats.items()}

    def arrays(self):
        """``(tp, conf, pred_cls, target_cls)`` of the whole validation, or ``None`` when nothing was kept."""
        if not self.stats.get("tp"):
            return None

        def stacked(key, columns=None):
            parts = [np.asarray(value).reshape(len(value), -1) if columns else np.asarray(value).reshape(-1) for value in self.stats[key]]
            if not parts:
                return np.zeros((0, columns) if columns else (0,))
            joined = np.concatenate(parts, axis=0)
            return joined[:, :columns] if columns else joined

        return stacked("tp", 10), stacked("conf"), stacked("pred_cls"), stacked("target_cls")


def precision_recall_at(tp, conf, pred_cls, target_cls, confidence: float, iou_column: int = 0) -> Dict[str, object]:
    """Precision and recall at one confidence (Sec. IV-A3: "P and R use confidence 0.25").

    A detection with ``conf >= confidence`` that ultralytics matched to a box of its class at IoU 0.5
    (``tp[:, iou_column]``, the matching behind the mAP curve) is a true positive. Per class,
    ``P = TP / (TP + FP)`` and ``R = TP / (TP + FN)``; ``precision`` and ``recall`` are the means over
    the classes that have a box or a detection. ``tp``, ``fp`` and ``fn`` are the summed counts.
    """
    kept = np.asarray(conf, dtype=float).reshape(-1) >= confidence
    matched = np.asarray(tp)[:, iou_column].astype(bool).reshape(-1) & kept
    predicted_classes = np.asarray(pred_cls).reshape(-1)
    expected_classes = np.asarray(target_cls).reshape(-1)
    per_class: Dict[int, list] = {}
    for category in sorted(set(predicted_classes.tolist()) | set(expected_classes.tolist())):
        true_positives = int(matched[predicted_classes == category].sum())
        predictions = int((kept & (predicted_classes == category)).sum())
        ground_truth = int((expected_classes == category).sum())
        per_class[int(category)] = [
            true_positives / predictions if predictions else 0.0,
            true_positives / ground_truth if ground_truth else 0.0,
            true_positives,
            predictions - true_positives,
            ground_truth - true_positives,
        ]
    values = np.array(list(per_class.values()), dtype=float).reshape(-1, 5)
    empty = not len(values)
    return {
        "precision": 0.0 if empty else float(values[:, 0].mean()),
        "recall": 0.0 if empty else float(values[:, 1].mean()),
        "tp": int(values[:, 2].sum()),
        "fp": int(values[:, 3].sum()),
        "fn": int(values[:, 4].sum()),
        "per_class": {name: [float(v) if index < 2 else int(v) for index, v in enumerate(row)] for name, row in per_class.items()},
    }


def validate(cfg, data_yaml: str, weights: str) -> dict:
    """Validation of a checkpoint::

        {"precision", "recall", "map50", "map5095", "speed_fps", "conf", "tp", "fp", "fn",
         "precision_best_f1", "recall_best_f1", "per_class"}

    The four accuracy figures are fractions in [0, 1]. ``precision`` and ``recall`` are taken at the
    confidence ``detector.conf`` (0.25) as Sec. IV-A3 defines them, from the matches ultralytics
    made; ``map50`` and ``map5095`` integrate the precision-recall curve from ``detector.val_conf``
    upwards. ``speed_fps`` counts the preprocessing, inference and post-processing time per image
    that ultralytics measures. ``precision_best_f1`` and ``recall_best_f1`` are ultralytics' own
    figures, taken at the confidence that maximises F1.
    """
    from ultralytics import YOLO

    options = _options(cfg)
    confidence = float(_get(cfg, "detector.conf", 0.25))
    model = YOLO(str(weights))
    recorder = _MatchRecorder()
    model.add_callback("on_val_batch_end", recorder)
    metrics = model.val(
        data=str(data_yaml),
        imgsz=int(_get(cfg, "detector.imgsz", 640)),
        conf=float(options["val_conf"]),  # the curve of mAP starts at the lowest confidence kept
        iou=float(_get(cfg, "detector.iou", 0.5)),
        device=_device(cfg),
        split=str(options["val_split"]),
        plots=False,
        verbose=False,
        project=str(_project(cfg)),
        name="val",
        exist_ok=True,
    )
    per_image_ms = sum(float(metrics.speed.get(key, 0.0)) for key in ("preprocess", "inference", "postprocess"))
    result = {
        "map50": float(metrics.box.map50),
        "map5095": float(metrics.box.map),
        "speed_fps": 1000.0 / per_image_ms if per_image_ms > 0 else 0.0,
        "conf": confidence,
        "precision_best_f1": float(metrics.box.mp),
        "recall_best_f1": float(metrics.box.mr),
    }
    statistics = recorder.arrays()
    if statistics is None:
        raise RuntimeError("ultralytics did not report the matches of the validation; precision and recall at "
                           f"confidence {confidence} cannot be computed")
    result.update(precision_recall_at(*statistics, confidence))
    return result


def complexity(model, imgsz: int = 640) -> dict:
    """Parameters and FLOPs of a built model at ``imgsz x imgsz``.

    ``params`` is the parameter count. ``gflops_info`` is what ultralytics' ``model.info()``
    prints: thop on a stride-sized input, scaled up. ``gflops`` is thop on the full input.
    The two agree except for the window attention of iRMB: on a stride-sized input a whole
    feature map is smaller than one 7 x 7 window, its padding is counted many times over,
    and ``gflops_info`` comes out several times too high.
    """
    import copy

    import thop
    import torch
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    net = getattr(model, "model", model)
    macs, _ = thop.profile(copy.deepcopy(net).eval(), inputs=[torch.zeros(1, 3, imgsz, imgsz)], verbose=False)
    return {"params": get_num_params(net), "gflops_info": get_flops(net, imgsz), "gflops": macs * 2 / 1e9}


__all__ = [
    "build_model",
    "train",
    "run_inference",
    "validate",
    "precision_recall_at",
    "complexity",
    "model_file",
    "MODEL_FILES",
    "MODELS_DIR",
    "DEFAULTS",
]
