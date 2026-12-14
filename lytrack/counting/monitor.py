"""Loop-closure monitor that stops the fruit count (Sec. III-C4, Eq. 14).

* The first frame fed to the monitor becomes the reference template: BGR ->
  grayscale -> resized to ``template_size x template_size`` (256 x 256).
* Every ``sample_interval`` frames (10) the SSIM between the current frame and
  the template is computed with ``skimage.metrics.structural_similarity``.
* The window holds the ``window`` (5) most recent scores
  ``S_t, S_{t-10}, ..., S_{t-40}``.
* Monitoring is armed at the first sample below ``arm_threshold`` (0.35) taken
  ``t_min`` (150) frames or later; the flag ``A_t`` then stays 1.
* Counting stops at the first sampled frame ``t`` that satisfies          # Eq. (14)
  ``A_t = 1``, ``max(W_t) > trigger_threshold`` (0.6) and ``S_t > S_{t-10}``.

The SSIM settings are module defaults:
scikit-image's own (7 x 7 uniform window, no Gaussian weighting) applied to the
8-bit grayscale images with ``data_range = 255``.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from lytrack.config import Config, deep_update

#: Defaults of every setting. The public ``configs/lytracknet.yaml`` carries the
#: values the paper states; the keys it does not have (the SSIM settings)
#: only exist here. Settings are merged with :func:`resolve_settings`.
DEFAULTS: Dict[str, Any] = {
    "auto_stop": True,
    "sample_interval": 10,      # SSIM every 10 frames
    "template_size": 256,       # 256 x 256 grayscale template
    "arm_threshold": 0.35,      # armed at the first sample below 0.35
    "trigger_threshold": 0.60,  # peak similarity in the window must exceed this
    "t_min": 150,               # frames
    "window": 5,                # five most recent scores
    "ssim_win_size": 7,
    "ssim_gaussian_weights": False,
    "ssim_gaussian_sigma": 1.5,
    "ssim_data_range": 255.0,
}


def resolve_settings(cfg: Optional[Mapping] = None) -> Config:
    """Merge the ``counting`` section of ``cfg`` into :data:`DEFAULTS`.

    ``cfg`` may be the whole configuration, only its ``counting`` section, or ``None``.
    """
    section: Mapping = {}
    if cfg is not None:
        section = cfg["counting"] if "counting" in cfg else cfg
    return Config(deep_update(DEFAULTS, dict(section)))


class LoopClosureMonitor:
    """Online monitor implementing Eq. (14)."""

    def __init__(self, cfg: Optional[Mapping] = None) -> None:
        self.settings = resolve_settings(cfg)
        self.sample_interval = int(self.settings.sample_interval)
        self.window_size = int(self.settings.window)
        if self.sample_interval < 1 or self.window_size < 1:
            raise ValueError("counting.sample_interval and counting.window must be at least 1")
        self._template: Optional[np.ndarray] = None
        self._template_index: Optional[int] = None
        self._window: deque = deque(maxlen=self.window_size)
        self._armed_at: Optional[int] = None
        self._scores: List[Tuple[int, float]] = []

    # ------------------------------------------------------------------ state
    @property
    def armed(self) -> bool:
        """The flag ``A_t`` of Eq. (14)."""
        return self._armed_at is not None

    @property
    def armed_at(self) -> Optional[int]:
        """0-based frame at which the monitor armed; ``None`` while it has not."""
        return self._armed_at

    @property
    def scores(self) -> List[Tuple[int, float]]:
        """``(frame_index, ssim)`` of every sample, oldest first."""
        return list(self._scores)

    @property
    def window_scores(self) -> List[float]:
        """The window ``W_t``: ``S_t, S_{t-10}, ...``, newest first."""
        return list(self._window)[::-1]

    # ------------------------------------------------------------- SSIM input
    def _to_template(self, frame: np.ndarray) -> np.ndarray:
        """BGR (or grayscale) frame -> 8-bit grayscale of the template size."""
        frame = np.asarray(frame)
        if frame.ndim == 3 and frame.shape[2] >= 3:
            gray = cv2.cvtColor(np.ascontiguousarray(frame[:, :, :3]), cv2.COLOR_BGR2GRAY)
        elif frame.ndim == 2:
            gray = frame
        else:
            raise ValueError(f"expected a BGR (h, w, 3) or grayscale (h, w) frame, got shape {frame.shape}")
        if gray.dtype != np.uint8:
            raise ValueError("frames must be 8-bit images")
        size = (int(self.settings.template_size), int(self.settings.template_size))
        if gray.shape != size:
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(gray, dtype=np.uint8)

    def similarity(self, frame: np.ndarray) -> float:
        """SSIM between ``frame`` and the stored reference template."""
        current = self._to_template(frame)
        return float(
            structural_similarity(
                self._template,
                current,
                win_size=int(self.settings.ssim_win_size),
                gaussian_weights=bool(self.settings.ssim_gaussian_weights),
                sigma=float(self.settings.ssim_gaussian_sigma),
                data_range=float(self.settings.ssim_data_range),
            )
        )

    # ----------------------------------------------------------------- input
    def step(self, frame: np.ndarray, frame_index: int) -> bool:
        """Feed one BGR frame; True means counting must stop now.

        The first frame fed becomes the template. Afterwards only frames whose
        index is a multiple of ``sample_interval`` after the template frame are
        scored. Stop feeding after the first ``True``.
        """
        frame_index = int(frame_index)
        if self._template is None:
            self._template = self._to_template(frame)
            self._template_index = frame_index
            return False
        offset = frame_index - int(self._template_index)
        if offset <= 0 or offset % self.sample_interval != 0:
            return False
        return self.step_score(frame_index, self.similarity(frame))

    def step_score(self, frame_index: int, score: float) -> bool:
        """Feed one precomputed sample ``S_t`` taken at ``frame_index``; True means stop now."""
        frame_index, score = int(frame_index), float(score)
        previous = self._window[-1] if self._window else None
        self._window.append(score)
        self._scores.append((frame_index, score))
        if (
            self._armed_at is None
            and frame_index >= self.settings.t_min
            and score < self.settings.arm_threshold
        ):
            self._armed_at = frame_index
        if self._armed_at is None:
            return False
        # Eq. (14): A_t = 1, max(W_t) > trigger_threshold and S_t > S_{t-10}.
        return (
            max(self._window) > self.settings.trigger_threshold
            and previous is not None
            and score > previous
        )

    def feed_scores(self, scores: Iterable) -> Optional[int]:
        """Feed precomputed samples; return the frame where counting must stop, or ``None``.

        Items are ``(frame_index, score)`` pairs, or plain scores that are then
        taken to be sampled at ``sample_interval, 2 * sample_interval, ...`` after
        the template frame (index 0). Feeding stops at the first trigger.
        """
        origin = self._template_index or 0
        for position, item in enumerate(scores, start=1):
            if isinstance(item, (tuple, list, np.ndarray)):
                frame_index, score = int(item[0]), float(item[1])
            else:
                frame_index, score = origin + position * self.sample_interval, float(item)
            if self.step_score(frame_index, score):
                return frame_index
        return None
