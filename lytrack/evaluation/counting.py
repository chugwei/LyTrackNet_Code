"""Counting metrics of the paper: Eqs. (15)-(17) and the processing speed in frames per second (Sec. IV-A3)."""
from __future__ import annotations

import math
import re
import time
from contextlib import contextmanager
from typing import Dict, Iterable, List

from lytrack import formats

ERROR_FIELDS = ("reference", "predicted", "abs_error", "signed_error", "ape")


def tree_order(names) -> List:
    """Tree names in natural order, so that ``Video_2`` comes before ``Video_10``.

    Trees are always processed in this order, whatever the order of the input dictionaries. It matters
    for the bootstrap: resamples are drawn by position.
    """
    return sorted(names, key=lambda name: [int(part) if part.isdigit() else part
                                            for part in re.split(r"(\d+)", str(name))])


def counting_errors(predicted: Dict[str, int], reference: Dict[str, int]) -> Dict[str, Dict[str, float]]:
    """Per-tree counting errors.

    ``predicted`` maps each tree to the method count and ``reference`` to the manual count; the two
    must name the same trees. Returns ``{tree: {"reference", "predicted", "abs_error",
    "signed_error", "ape"}}`` with ``ape`` in percent, the trees in :func:`tree_order`.
    """
    if not reference:
        raise ValueError("reference must contain at least one tree")
    trees = tree_order(reference)
    missing = [tree for tree in trees if tree not in predicted]
    unexpected = sorted(set(predicted) - set(trees))
    if missing or unexpected:
        raise ValueError("predicted and reference must name the same trees; missing in predicted: "
                         f"{missing}, not in reference: {unexpected}")
    errors: Dict[str, Dict[str, float]] = {}
    for tree in trees:
        manual, method = float(reference[tree]), float(predicted[tree])
        if not (math.isfinite(manual) and math.isfinite(method)):
            raise ValueError(f"counts of tree {tree!r} must be finite numbers")
        if manual <= 0:
            raise ValueError(f"manual count of tree {tree!r} must be positive: Eq. (15) divides by it")
        errors[tree] = {
            "reference": manual,
            "predicted": method,
            "abs_error": abs(method - manual),  # Eq. (16), one tree
            "signed_error": method - manual,  # Eq. (17), one tree: negative means undercounting
            "ape": 100.0 * abs(method - manual) / manual,  # Eq. (15), one tree, in percent
        }
    return errors


def counting_summary(errors: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    """Average the per-tree errors: ``{"mape": mean ape in %, "mae": mean abs_error, "me": mean signed_error}``.

    ``mape``, ``mae`` and ``me`` are Eqs. (15), (16) and (17); each is the mean over the trees.
    """
    if not errors:
        raise ValueError("counting_summary needs at least one tree")
    rows = list(errors.values())
    return {
        "mape": sum(row["ape"] for row in rows) / len(rows),  # Eq. (15)
        "mae": sum(row["abs_error"] for row in rows) / len(rows),  # Eq. (16)
        "me": sum(row["signed_error"] for row in rows) / len(rows),  # Eq. (17)
    }


def sequence_fps(seconds_per_frame: Iterable[float]) -> float:
    """Frames per second of one video: timed frames divided by their total wall-clock time.

    Zero entries are ignored and an empty timing gives 0.0, as in :func:`lytrack.formats.fps`.
    """
    return formats.fps(seconds_per_frame)


def mean_fps(per_video: Iterable[float]) -> float:
    """Mean of the per-video FPS.

    This is the figure the tables of the paper report, e.g. 20.05 FPS for the ten videos of Sec. IV-C1.
    """
    values = [float(value) for value in per_video]
    if not values:
        raise ValueError("mean_fps needs at least one video")
    return sum(values) / len(values)


class FrameTimer:
    """Times frames with an injectable clock, so the FPS can be tested without waiting.

    Each ``with timer.frame():`` block is one frame::

        timer = FrameTimer(clock)
        for frame in frames:
            with timer.frame():
                process(frame)
        timer.seconds   # wall-clock seconds of every timed frame, in order
        timer.fps       # sequence_fps(timer.seconds)

    ``clock`` is a function returning seconds, :func:`time.perf_counter` by default.
    """

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.seconds: List[float] = []

    @contextmanager
    def frame(self):
        """Time one frame: the block's wall-clock time is appended to :attr:`seconds`."""
        start = self.clock()
        try:
            yield
        finally:
            self.seconds.append(self.clock() - start)

    @property
    def fps(self) -> float:
        """Frames per second of the frames timed so far."""
        return sequence_fps(self.seconds)
