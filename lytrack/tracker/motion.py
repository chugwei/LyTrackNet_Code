"""Speed-adaptive Kalman filter process noise (Sec. III-C3, Eq. 11-13; Table tab:identity).

Units
-----
The Kalman filter of the tracker runs in original-frame pixels, while the speed thresholds and
the base process noise of the paper are given in pixels of the 640 x 640 detector input. With
``r = min(640 / W0, 640 / H0)``, the resize factor applied by the detector to the original frame
(the letterbox padding does not change the scale), one original pixel is ``r`` detector pixels:

    speed in detector px/frame   = r * speed in original px/frame        (Eq. 11)
    process-noise variance       = Q(paper) / r^2                   (Eq. 12)

All of it is encapsulated in :class:`ProcessNoise`, which is constructed with the scale of the
sequence and receives speeds in original-frame pixels.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# Motion models of Table tab:identity. "deepocsort" is the unmodified DeepOCSort filter (the
# reference for the "all improvements off" test); it is not one of the ablation variants.
MODES = ("cv", "fixed", "low_mid", "mid_high", "all")
REGIMES = ("low", "mid", "high")


def detector_scale(width: float, height: float, imgsz: float = 640) -> float:
    """Resize factor of the detector: original frame (``width`` x ``height``) -> ``imgsz`` square input."""
    if width <= 0 or height <= 0:
        raise ValueError("frame size must be positive")
    return min(imgsz / width, imgsz / height)


def regime(speed: float, tau_low: float = 1.5, tau_high: float = 6.0) -> str:
    """Speed regime of Eq. (13); ``speed`` is in detector-input pixels per frame.

    ``s < tau_low`` -> "low", ``tau_low <= s <= tau_high`` -> "mid", ``s > tau_high`` -> "high".
    """
    if speed < tau_low:
        return "low"
    if speed <= tau_high:
        return "mid"
    return "high"


def multipliers(
    speed: Optional[float],
    mode: str,
    lambda_xy: Tuple[float, float, float] = (0.3, 1.0, 2.8),
    lambda_s: Tuple[float, float, float] = (0.3, 1.0, 2.2),
    tau_low: float = 1.5,
    tau_high: float = 6.0,
) -> Tuple[float, float]:
    """``(lambda_xy, lambda_s)`` for a speed in detector-input px/frame.

    ``speed is None`` (a track seen only once so far) uses the medium-speed multipliers, as does
    every regime a mode omits ("Each omitted regime uses the medium-speed multipliers").
    """
    if mode not in MODES:
        raise ValueError(f"unknown process-noise mode {mode!r}; choose one of {MODES}")
    if mode == "fixed":
        return 1.0, 1.0
    if speed is None:
        return lambda_xy[1], lambda_s[1]
    current = regime(speed, tau_low, tau_high)
    if mode == "low_mid" and current == "high":
        current = "mid"
    if mode == "mid_high" and current == "low":
        current = "mid"
    index = REGIMES.index(current)
    return lambda_xy[index], lambda_s[index]


@dataclass(frozen=True)
class ProcessNoise:
    """Process-noise covariance of one track as a function of its speed (Eq. 11-13).

    Baseline Q and DeepOCSort's filter
    ----------------------------------
    DeepOCSort's "new" Kalman filter keeps the state ``[cx, cy, w, h, vcx, vcy, vw, vh]`` in pixels
    and at every ``predict()`` uses a size-proportional process noise::

        Q_doc = diag((w/20)^2, (h/20)^2, (w/20)^2, (h/20)^2, (w/160)^2, (h/160)^2, (w/160)^2, (h/160)^2)

    with ``std_weight_position = 1/20`` and ``std_weight_velocity = 1/160``, the weights of the
    SORT / DeepSORT filter (there the state ``[x, y, s, r]`` is normalised; DeepOCSort applies the
    same weights to the box size in pixels). The adaptive filter does not use this size-proportional
    noise but absolute variances at the 640 x 640 detector input: ``Q^base_xy = 0.35 px^2`` for the position
    and ``Q^base_s = 0.10 px^2`` for the scale. The correspondence adopted here:

    * ``Q_xy`` is the process-noise variance of the position states ``cx, cy`` and ``Q_s`` of the
      scale states ``w, h``. The adaptive filter replaces DeepOCSort's ``(size/20)^2`` terms by the
      paper's absolute values (0.35 px^2 equals ``(w/20)^2`` for a box of 11.8 px wide, a
      typical fruit at 640 input).
    * The velocity states keep DeepOCSort's ratio of weights, ``(1/160) / (1/20) = 1/8``, relative
      to the position or scale term they belong to.
    * A multiplier scales a state and its velocity together: ``Q_xy = lambda_xy(s_t) * Q^base_xy``
      applies to ``cx, cy, vcx, vcy`` and ``Q_s = lambda_s(s_t) * Q^base_s`` to ``w, h, vw, vh``
      (Eq. 12). Larger multipliers let the velocity follow a sudden acceleration; smaller ones
      suppress drift while the operator pauses.

    Attributes
    ----------
    tau_low, tau_high : speed thresholds of Eq. (13), detector-input px per frame (1.5, 6.0).
    lambda_xy, lambda_s : multipliers of the low / mid / high regime, Eq. (13).
    q_base_xy, q_base_s : baseline variances, detector-input px^2 (Eq. 12).
    velocity_ratio : ``std_weight_velocity / std_weight_position`` of DeepOCSort (1/8).
    scale : detector resize factor ``r`` of the tracked sequence (original -> 640 input).
    """

    tau_low: float = 1.5
    tau_high: float = 6.0
    lambda_xy: Tuple[float, float, float] = (0.3, 1.0, 2.8)
    lambda_s: Tuple[float, float, float] = (0.3, 1.0, 2.2)
    q_base_xy: float = 0.35
    q_base_s: float = 0.10
    velocity_ratio: float = 0.125
    scale: float = 1.0

    def to_detector_pixels(self, speed: float) -> float:
        """Speed in original-frame px/frame -> detector-input px/frame (times ``r``)."""
        return speed * self.scale

    def thresholds_in_frame_pixels(self) -> Tuple[float, float]:
        """``(tau_low, tau_high)`` converted to original-frame px/frame (divided by ``r``)."""
        return self.tau_low / self.scale, self.tau_high / self.scale

    def multipliers(self, speed: Optional[float], mode: str) -> Tuple[float, float]:
        """``(lambda_xy, lambda_s)``; ``speed`` is in original-frame px/frame, ``None`` if unknown."""
        detector_speed = None if speed is None else self.to_detector_pixels(speed)
        return multipliers(detector_speed, mode, self.lambda_xy, self.lambda_s, self.tau_low, self.tau_high)

    def matrix(self, speed: Optional[float], mode: str) -> np.ndarray:
        """``Q`` (8 x 8, diagonal) in original-frame px^2 for ``mode`` (``fixed``, ``low_mid``,
        ``mid_high`` or ``all``); ``speed`` is in original-frame px/frame."""
        lambda_xy, lambda_s = self.multipliers(speed, mode)
        q_xy = lambda_xy * self.q_base_xy / self.scale**2  # Eq. (12), converted to original pixels
        q_s = lambda_s * self.q_base_s / self.scale**2
        velocity = self.velocity_ratio**2
        return np.diag((q_xy, q_xy, q_s, q_s, q_xy * velocity, q_xy * velocity, q_s * velocity, q_s * velocity))
