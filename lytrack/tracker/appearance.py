"""Pluggable appearance (ReID) backends of the improved DeepOCSort (Sec. III-C1).

The paper uses FastReID ``sbs_R50`` (an MSMT17-trained ResNet-50 with non-local blocks and
generalised mean pooling). FastReID is a pip dependency (Apache-2.0) and is loaded through its
public API, so the backend needs the installed package plus a checkpoint. Any object with
``extract(image, boxes) -> (n, dim)`` L2-normalised embeddings and an attribute ``dim`` can take
its place; :func:`build_backend` picks one from the ``tracker.reid`` section of the configuration:

    backend: fastreid   FastReID sbs_R50 (default; needs ``pip install fastreid`` and ``weights``)
    backend: histogram  colour histograms, no model; for tests and machines without FastReID
    enabled: false      appearance features off (DeepOCSort with ``embedding_off``)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np

# (width, height) of the crops fed to the network: INPUT.SIZE_TEST = [384, 128] of the SBS
# configurations; the same crops DeepOCSort's EmbeddingComputer uses.
CROP_SIZE = (128, 384)

BACKENDS = ("fastreid", "histogram")

# Parameter names of older FastReID releases (which wrote the model-zoo checkpoints) -> pip release.
LEGACY_HEAD_KEYS = {"bnneck": "bottleneck.0", "classifier": ""}


def _rename_head_key(key: str) -> str:
    parts = key.split(".")
    if len(parts) >= 2 and parts[0] == "heads" and parts[1] in LEGACY_HEAD_KEYS:
        renamed = [part for part in [parts[0], LEGACY_HEAD_KEYS[parts[1]], *parts[2:]] if part]
        return ".".join(renamed)
    return key


def _crops(image: np.ndarray, boxes: np.ndarray):
    """RGB crops of ``boxes`` ([x1, y1, x2, y2], clipped to the image) resized to :data:`CROP_SIZE`."""
    import cv2

    height, width = image.shape[:2]
    coords = np.round(np.asarray(boxes, dtype=float).reshape(-1, 4)).astype(np.int32)
    coords[:, 0] = coords[:, 0].clip(0, width)
    coords[:, 1] = coords[:, 1].clip(0, height)
    coords[:, 2] = coords[:, 2].clip(0, width)
    coords[:, 3] = coords[:, 3].clip(0, height)
    target = (max(CROP_SIZE[0], 1), max(CROP_SIZE[1], 1))
    crops = []
    for x1, y1, x2, y2 in coords:
        crop = image[y1:y2, x1:x2]
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crops.append(cv2.resize(crop, target, interpolation=cv2.INTER_LINEAR))
    if not crops:
        return np.zeros((0, CROP_SIZE[1], CROP_SIZE[0], 3), dtype=np.float32)
    return np.stack(crops).astype(np.float32)


def _normalise(features) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (features / norms).astype(np.float32)


class HistogramBackend:
    """HSV colour histogram of every crop (8 x 8 x 4 bins), L2-normalised. No model, no weights."""

    dim = 256

    def extract(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        import cv2

        crops = _crops(image, boxes)
        if len(crops) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        features = [
            cv2.calcHist([cv2.cvtColor(crop.astype(np.uint8), cv2.COLOR_RGB2HSV)], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256]).ravel()
            for crop in crops
        ]
        return _normalise(np.asarray(features, dtype=np.float64))


class FastReIDBackend:
    """FastReID person-re-identification model (the paper's ``sbs_R50``).

    The experiment configurations are not part of the pip wheel, so the ``sbs_R50`` settings of
    FastReID (``configs/MSMT17/sbs_R50.yml``: ``Base-bagtricks`` + ``Base-SBS``) are applied with
    ``merge_from_list``. The checkpoint is read once, its classifier sizes the classification
    layer, and every key of it must land in the network.
    """

    dim = 2048

    SETTINGS = (
        "MODEL.META_ARCHITECTURE", "Baseline",
        "MODEL.BACKBONE.NAME", "build_resnet_backbone",
        "MODEL.BACKBONE.NORM", "BN",
        "MODEL.BACKBONE.DEPTH", "50x",
        "MODEL.BACKBONE.LAST_STRIDE", 1,
        "MODEL.BACKBONE.FEAT_DIM", 2048,
        "MODEL.BACKBONE.WITH_IBN", False,
        "MODEL.BACKBONE.WITH_NL", True,
        "MODEL.HEADS.NAME", "EmbeddingHead",
        "MODEL.HEADS.NORM", "BN",
        "MODEL.HEADS.WITH_BNNECK", True,
        "MODEL.HEADS.POOL_LAYER", "GeneralizedMeanPoolingP",
        "MODEL.HEADS.NECK_FEAT", "after",
        "MODEL.HEADS.CLS_LAYER", "CircleSoftmax",
        "MODEL.HEADS.SCALE", 64,
        "MODEL.HEADS.MARGIN", 0.35,
    )

    def __init__(self, weights, model: str = "sbs_R50", device: Optional[str] = None):
        if model != "sbs_R50":
            raise ValueError(f"unsupported FastReID model {model!r}; only 'sbs_R50' is configured")
        try:
            import torch
            from fastreid.config import get_cfg
            from fastreid.modeling.meta_arch import build_model
        except ImportError as error:  # pragma: no cover - depends on the environment
            raise RuntimeError(
                "fastreid is not installed. Install it with pip or switch the appearance model off "
                "(tracker.reid.enabled=false)."
            ) from error

        weights = Path(weights) if weights else None
        if weights is None or not weights.is_file():
            raise FileNotFoundError(
                f"FastReID checkpoint not found: {weights}. Set tracker.reid.weights to the sbs-R50 "
                "checkpoint or switch the appearance model off (tracker.reid.enabled=false)."
            )
        checkpoint = torch.load(str(weights), map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
        # Checkpoints of the FastReID model zoo were written by older releases whose head named the
        # batch norm ``bnneck`` and the classifier ``classifier``; the pip release calls them
        # ``bottleneck.0`` and ``weight``. Same parameters, different names.
        state = {_rename_head_key(key): value for key, value in state.items()}
        num_classes = int(state["heads.weight"].shape[0])

        cfg = get_cfg()
        cfg.merge_from_list(
            [*self.SETTINGS, "MODEL.HEADS.NUM_CLASSES", num_classes, "INPUT.SIZE_TEST", "(384, 128)", "MODEL.DEVICE", "cpu"]
        )
        cfg.MODEL.BACKBONE.PRETRAIN = False
        cfg.freeze()
        network = build_model(cfg)
        # The normalisation buffers are stored in the checkpoint but not in the module's state dict.
        for name in ("pixel_mean", "pixel_std"):
            if name in state:
                getattr(network, name).copy_(state.pop(name).to(getattr(network, name).device))
        incompatible = network.load_state_dict(state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"{weights} does not match the {model} architecture: missing {incompatible.missing_keys}, "
                f"unexpected {incompatible.unexpected_keys}"
            )
        network.eval()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        network.to(self.device)
        self.model = network
        self.size = tuple(int(value) for value in cfg.INPUT.SIZE_TEST)  # (height, width)

    def extract(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        import torch

        crops = _crops(image, boxes)
        if len(crops) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)
        # Pixel values stay in [0, 255]; the network normalises with its own pixel mean and std.
        batch = torch.from_numpy(crops.transpose(0, 3, 1, 2)).to(self.device)
        if self.device.type == "cuda":
            batch = batch.half()  # as DeepOCSort's FastReID wrapper does
        with torch.no_grad():
            features = self.model(batch)
        return _normalise(features.float().cpu().numpy())


def build_backend(section) -> Optional[object]:
    """Instantiate the appearance backend described by the ``tracker.reid`` configuration section.

    Returns ``None`` when appearance features are off.
    """
    section = dict(section or {})
    if not section.get("enabled", True):
        return None
    backend = section.get("backend", "fastreid")
    if backend in ("fastreid", "sbs_R50") or backend is None:
        model = section.get("model") or "sbs_R50"
        return FastReIDBackend(section.get("weights"), model, section.get("device"))
    if backend == "histogram":
        return HistogramBackend()
    raise ValueError(f"unknown appearance backend {backend!r}; choose one of {(*BACKENDS, 'off')}")


def describe(section) -> Dict[str, object]:
    """Short, loggable description of the appearance settings."""
    section = dict(section or {})
    enabled = bool(section.get("enabled", True))
    return {"enabled": enabled, "backend": section.get("backend") if enabled else "off", "model": section.get("model")}
