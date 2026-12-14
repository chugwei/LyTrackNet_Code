"""Evaluation of LyTrackNet: counting errors, tracking and detection metrics, and the paper's statistics.

Section, equation and table numbers refer to the paper.

Entry points
------------
``counting_errors``, ``counting_summary``      Eqs. (15)-(17)
``sequence_fps``, ``mean_fps``, ``FrameTimer``  processing speed in frames per second (Sec. IV-A3)
``tracking_metrics``                            HOTA, MOTA, IDF1, IDSW through the vendored TrackEval
``detection_summary``                           P, R, mAP@0.5, mAP@0.5:0.95 of the detector's validation
``bootstrap_interval``, ``paired_bootstrap``    percentile bootstrap over trees (100,000 resamples, seed 2026)
``wilcoxon_exact``                              exact two-sided Wilcoxon signed-rank test

Configuration: the ``evaluation`` section of ``cfg`` is merged on top of :data:`DEFAULTS`, so a key that
is missing from ``configs/lytracknet.yaml`` falls back to the paper value.
"""
from lytrack.evaluation.config import DEFAULTS, evaluation_config
from lytrack.evaluation.counting import (
    FrameTimer,
    counting_errors,
    counting_summary,
    mean_fps,
    sequence_fps,
    tree_order,
)
from lytrack.evaluation.detection import detection_summary
from lytrack.evaluation.statistics import bootstrap_interval, paired_bootstrap, wilcoxon_exact
from lytrack.evaluation.tracking import (
    prepare_ground_truth,
    prepare_tracker_folder,
    tracking_metrics,
)

__all__ = [
    "DEFAULTS",
    "FrameTimer",
    "bootstrap_interval",
    "counting_errors",
    "counting_summary",
    "detection_summary",
    "evaluation_config",
    "mean_fps",
    "paired_bootstrap",
    "prepare_ground_truth",
    "prepare_tracker_folder",
    "sequence_fps",
    "tracking_metrics",
    "tree_order",
    "wilcoxon_exact",
]
