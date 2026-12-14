"""Counting by distinct track IDs, stopped at loop closure (Sec. III-C4, Eq. 14)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

from lytrack import formats

from .monitor import DEFAULTS, LoopClosureMonitor, resolve_settings

__all__ = ["CountResult", "LoopClosureMonitor", "DEFAULTS", "count_sequence", "resolve_settings"]


@dataclass
class CountResult:
    count: int                      # distinct track IDs seen up to the stop
    stop_frame: Optional[int]       # 0-based frame where counting stopped; None when it ran to the end
    scores: List[Tuple[int, float]] # (frame_index, ssim) of every sample
    armed_at: Optional[int]         # 0-based frame where the monitor armed; None when it never did

    def table_row(self, sequence: str, n_frames: int) -> Dict[str, object]:
        """Row for ``formats.write_counts_table``.

        ``stop_frame`` becomes ``n_frames - 1`` when counting ran to the end, as the
        ``counts.csv`` format requires.
        """
        last = self.stop_frame if self.stop_frame is not None else n_frames - 1
        return {"sequence": sequence, "count": self.count, "n_frames": n_frames, "stop_frame": last}


def count_sequence(frames: Iterable[np.ndarray], tracks: np.ndarray, cfg) -> CountResult:
    """Count one sequence. `frames` yields BGR frames in order (the frame index is the position in
    the iterable); `tracks` is the (n, 10) track array of the tracker.

    Frames are read up to the frame at which Eq. (14) fires and no further; the
    count is the number of distinct track IDs whose 1-based track frame is at most
    ``stop_frame + 1``. When the monitor never fires, the count covers the whole
    track array and ``stop_frame`` is ``None``. With ``counting.auto_stop`` off no
    frame is read and no SSIM is computed: ``scores`` and ``armed_at`` are empty.
    """
    settings = resolve_settings(cfg)
    tracks = np.asarray(tracks, dtype=float).reshape(-1, formats.TRACK_COLUMNS)
    if not settings.auto_stop:
        return CountResult(len(formats.unique_ids(tracks)), None, [], None)
    monitor = LoopClosureMonitor(settings)
    for frame_index, frame in enumerate(frames):
        if monitor.step(frame, frame_index):
            # Eq. (14): count the distinct IDs accumulated up to the stop and halt.
            seen = formats.unique_ids(formats.tracks_up_to(tracks, frame_index + 1))
            return CountResult(len(seen), frame_index, monitor.scores, monitor.armed_at)
    return CountResult(len(formats.unique_ids(tracks)), None, monitor.scores, monitor.armed_at)
