"""Similarity metrics of the second-stage association (Sec. III-C2, Eq. 7-10; Table tab:metrics).

Every function takes two arrays of boxes ``[x1, y1, x2, y2, (score)]`` in one pixel system and
returns an ``(m, n)`` matrix of similarities. A pair is accepted when its similarity is at least
the second-stage threshold (0.50 in the paper).

Coordinates and units
---------------------
All metrics are ratios (overlap areas over areas, offsets over image size), so they take the same
value in original-frame pixels and in the resized 640 x 640 detector input. They are evaluated in
original-frame pixels, i.e. the system the track boxes live in; no conversion is needed here.
Gaussian IoU (Eq. 8) needs the size of the *original* frame (``width``, ``height``).

``iou``, ``diou`` and ``ciou`` are the functions DeepOCSort already ships
(``trackers/ocsort_embedding/association.py``, used unmodified). ``giou`` follows the published
definition (DeepOCSort's ``giou_batch`` deviates from it, see :func:`giou`). ``eiou``, ``siou`` and
``gaussian_iou`` are added by LyTrackNet.

Losses as similarities
----------------------
GIoU, DIoU, CIoU, EIoU and SIoU were published as regression losses and can be negative. They are
turned into similarities exactly the way DeepOCSort does it for its own giou/diou/ciou association
functions: the "generalised IoU" is written as IoU minus its penalty terms, and the similarity is
``(generalised_iou + 1) / 2``. Hence threshold 0.50 is reached when IoU exactly balances the
penalties, for every metric. For EIoU and SIoU the penalties are larger, so the mapped value may
go below zero for very poor pairs; it is not clipped, since such pairs fail the gate anyway.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import numpy as np

from ._upstream import load_upstream

_association = load_upstream().association

# Order of Table tab:metrics (IoU, DIoU, CIoU, EIoU, SIoU, GIoU, Gaussian IoU).
METRIC_NAMES = ("iou", "diou", "ciou", "eiou", "siou", "giou", "gaussian")

_EPS = 1e-7


def _boxes(boxes, first: bool):
    """``(m, >=4)`` (first) or ``(n, >=4)`` (second) boxes as ``(m, 1, 4)`` / ``(1, n, 4)`` for broadcasting."""
    arr = np.asarray(boxes, dtype=float).reshape(-1, np.shape(boxes)[-1])[:, :4]
    return arr[:, None, :] if first else arr[None, :, :]


def iou(a, b):
    """Standard IoU, Eq. (7) (DeepOCSort's ``iou_batch``)."""
    return _association.iou_batch(a, b)


def giou(a, b):
    """GIoU (Rezatofighi et al., 2019) mapped to [0, 1].

    GIoU = IoU - (area of the enclosing box - union) / area of the enclosing box. This is the
    published definition; DeepOCSort's own ``giou_batch`` puts the intersection where the union
    stands, which is not used here.
    """
    b1 = _boxes(a, first=True)
    b2 = _boxes(b, first=False)
    overlap = _association.iou_batch(a, b)
    ex1 = np.minimum(b1[..., 0], b2[..., 0])
    ey1 = np.minimum(b1[..., 1], b2[..., 1])
    ex2 = np.maximum(b1[..., 2], b2[..., 2])
    ey2 = np.maximum(b1[..., 3], b2[..., 3])
    enclosing = np.maximum((ex2 - ex1) * (ey2 - ey1), 0.0)
    area_a = (b1[..., 2] - b1[..., 0]) * (b1[..., 3] - b1[..., 1])
    area_b = (b2[..., 2] - b2[..., 0]) * (b2[..., 3] - b2[..., 1])
    ix1 = np.maximum(b1[..., 0], b2[..., 0])
    iy1 = np.maximum(b1[..., 1], b2[..., 1])
    ix2 = np.minimum(b1[..., 2], b2[..., 2])
    iy2 = np.minimum(b1[..., 3], b2[..., 3])
    union = area_a + area_b - np.maximum(ix2 - ix1, 0.0) * np.maximum(iy2 - iy1, 0.0)
    penalty = np.where(enclosing > _EPS, (enclosing - union) / np.maximum(enclosing, _EPS), 1.0)
    return (overlap - penalty + 1.0) / 2.0


def diou(a, b):
    """DIoU (Zheng et al., 2020) mapped to [0, 1] (DeepOCSort's ``diou_batch``)."""
    return _association.diou_batch(a, b)


def ciou(a, b):
    """CIoU (Zheng et al., 2021) mapped to [0, 1] (DeepOCSort's ``ciou_batch``)."""
    return _association.ciou_batch(a, b)


def eiou(a, b):
    """EIoU (Zhang et al., 2022, Focal-EIoU) as a similarity.

    L_EIoU = L_IoU + L_Dis + L_Asp, i.e. IoU minus the normalised centre distance and the
    normalised width and height differences; the enclosing box sets the normalisation.
    """
    b1 = _boxes(a, first=True)
    b2 = _boxes(b, first=False)

    overlap = _association.iou_batch(a, b)
    # smallest enclosing box
    ex1 = np.minimum(b1[..., 0], b2[..., 0])
    ey1 = np.minimum(b1[..., 1], b2[..., 1])
    ex2 = np.maximum(b1[..., 2], b2[..., 2])
    ey2 = np.maximum(b1[..., 3], b2[..., 3])
    cw = ex2 - ex1
    ch = ey2 - ey1
    w1, h1 = b1[..., 2] - b1[..., 0], b1[..., 3] - b1[..., 1]
    w2, h2 = b2[..., 2] - b2[..., 0], b2[..., 3] - b2[..., 1]
    cx1, cy1 = (b1[..., 0] + b1[..., 2]) / 2.0, (b1[..., 1] + b1[..., 3]) / 2.0
    cx2, cy2 = (b2[..., 0] + b2[..., 2]) / 2.0, (b2[..., 1] + b2[..., 3]) / 2.0

    dis = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) / (cw**2 + ch**2 + _EPS)
    asp = (w1 - w2) ** 2 / (cw**2 + _EPS) + (h1 - h2) ** 2 / (ch**2 + _EPS)
    return (overlap - dis - asp + 1.0) / 2.0


def siou(a, b):
    """SIoU (Gevorgyan, 2022) as a similarity.

    SIoU = IoU - (distance_cost + shape_cost) / 2 with the angle-aware distance cost of the
    paper, following the author's reference implementation (YOLOv6 ``siou_loss``).
    """
    b1 = _boxes(a, first=True)
    b2 = _boxes(b, first=False)

    overlap = _association.iou_batch(a, b)
    ex1 = np.minimum(b1[..., 0], b2[..., 0])
    ey1 = np.minimum(b1[..., 1], b2[..., 1])
    ex2 = np.maximum(b1[..., 2], b2[..., 2])
    ey2 = np.maximum(b1[..., 3], b2[..., 3])
    cw = ex2 - ex1 + _EPS
    ch = ey2 - ey1 + _EPS
    w1, h1 = b1[..., 2] - b1[..., 0] + _EPS, b1[..., 3] - b1[..., 1] + _EPS
    w2, h2 = b2[..., 2] - b2[..., 0] + _EPS, b2[..., 3] - b2[..., 1] + _EPS

    # angle cost
    s_cw = ((b2[..., 0] + b2[..., 2]) - (b1[..., 0] + b1[..., 2])) * 0.5 + _EPS
    s_ch = ((b2[..., 1] + b2[..., 3]) - (b1[..., 1] + b1[..., 3])) * 0.5 + _EPS
    sigma = np.sqrt(s_cw**2 + s_ch**2)
    sin_alpha_1 = np.abs(s_cw) / sigma
    sin_alpha_2 = np.abs(s_ch) / sigma
    threshold = pow(2.0, 0.5) / 2.0
    sin_alpha = np.where(sin_alpha_1 > threshold, sin_alpha_2, sin_alpha_1)
    angle_cost = np.cos(np.arcsin(np.clip(sin_alpha, -1.0, 1.0)) * 2.0 - np.pi / 2.0)

    # distance cost
    rho_x = (s_cw / cw) ** 2
    rho_y = (s_ch / ch) ** 2
    gamma = angle_cost - 2.0
    distance_cost = 2.0 - np.exp(gamma * rho_x) - np.exp(gamma * rho_y)

    # shape cost
    omega_w = np.abs(w1 - w2) / np.maximum(w1, w2)
    omega_h = np.abs(h1 - h2) / np.maximum(h1, h2)
    shape_cost = (1.0 - np.exp(-omega_w)) ** 4 + (1.0 - np.exp(-omega_h)) ** 4

    return (overlap - 0.5 * (distance_cost + shape_cost) + 1.0) / 2.0


def gaussian_iou(a, b, width, height, sigma_x=0.05, sigma_y=0.05, alpha=0.30, beta=0.60):
    """Gaussian IoU, Eq. (7)-(10).

    Parameters
    ----------
    a, b : boxes ``[x1, y1, x2, y2]`` in original-frame pixels (predicted / detected boxes).
    width, height : size of the original frame (``W`` and ``H`` of Eq. 8), same pixel system.
    sigma_x, sigma_y : positional decay (0.05 each), alpha : aspect-ratio weight (0.30),
    beta : overlap-versus-proximity weight (0.60).
    """
    b1 = _boxes(a, first=True)
    b2 = _boxes(b, first=False)
    w_a, h_a = b1[..., 2] - b1[..., 0], b1[..., 3] - b1[..., 1]
    w_b, h_b = b2[..., 2] - b2[..., 0], b2[..., 3] - b2[..., 1]

    overlap = _association.iou_batch(a, b)  # Eq. (7)

    # Eq. (8): centre offsets, normalised by the frame size (unitless, so independent of the scale).
    dx = (b1[..., 0] + b1[..., 2]) / 2.0 - (b2[..., 0] + b2[..., 2]) / 2.0
    dy = (b1[..., 1] + b1[..., 3]) / 2.0 - (b2[..., 1] + b2[..., 3]) / 2.0
    g_pos = np.exp(-((dx / width) ** 2) / (2.0 * sigma_x**2) - ((dy / height) ** 2) / (2.0 * sigma_y**2))

    # Eq. (9): aspect-ratio consistency.
    r_a = w_a / (h_a + _EPS)
    r_b = w_b / (h_b + _EPS)
    # Degenerate boxes (zero width or height, e.g. the placeholder of a track without observation)
    # get the neutral ratio 1; their pairs are rejected by the caller.
    safe_a = np.where(r_a > _EPS, r_a, 1.0)
    safe_b = np.where(r_b > _EPS, r_b, 1.0)
    aspect = np.minimum(safe_a / safe_b, safe_b / safe_a)

    # Eq. (10).
    return (1.0 - beta) * overlap + beta * g_pos * (1.0 - alpha + alpha * aspect)


def build_metric(
    name: str,
    image_size: Optional[Tuple[float, float]] = None,
    gaussian: Optional[Dict] = None,
) -> Callable:
    """Return ``metric(a, b) -> (m, n)`` for one of :data:`METRIC_NAMES`.

    ``image_size`` is the ``(width, height)`` of the original frame and ``gaussian`` the
    ``tracker.gaussian`` section of the configuration; both are only used by ``"gaussian"``.
    """
    name = name.lower()
    if name == "gaussian":
        if image_size is None:
            raise ValueError("gaussian IoU needs the size of the original frame")
        params = dict(sigma_x=0.05, sigma_y=0.05, alpha=0.30, beta=0.60)
        params.update(gaussian or {})
        width, height = image_size
        return lambda a, b: gaussian_iou(a, b, width, height, **params)
    functions = {"iou": iou, "diou": diou, "ciou": ciou, "eiou": eiou, "siou": siou, "giou": giou}
    if name not in functions:
        raise ValueError(f"unknown metric {name!r}; choose one of {METRIC_NAMES}")
    return functions[name]
