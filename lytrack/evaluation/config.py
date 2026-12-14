"""Defaults of the ``evaluation`` configuration section.

``configs/lytracknet.yaml`` is shared by every module and is not edited here. The values below are
merged with whatever ``cfg.evaluation`` holds, so a key that the YAML file does not carry (the two
``trackeval_*`` ones) falls back to the value stated in the paper.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from lytrack.config import deep_update

DEFAULTS: Dict[str, Any] = {
    "conf": 0.25,  # P and R are read at confidence 0.25; mAP uses the whole PR curve (Sec. IV-A3)
    "bootstrap_samples": 100000,  # percentile bootstrap over trees (Sec. IV-A3)
    "bootstrap_seed": 2026,
    "wilcoxon": "exact_two_sided",  # Sec. IV-C3
    "trackeval_metrics": ["HOTA", "MOTA", "IDF1", "IDSW"],  # Tables tab:metrics and tab:identity
    "trackeval_threshold": 0.5,  # IoU at which a tracker box counts as a match
    "trackeval_tracker_name": "lytracknet",  # folder name given to staged tracker results
}


def evaluation_config(cfg=None) -> Dict[str, Any]:
    """``DEFAULTS`` merged with the ``evaluation`` section of ``cfg`` (a mapping, a ``Config``, or ``None``)."""
    section: Optional[Dict[str, Any]] = None
    if cfg is not None:
        section = cfg.get("evaluation")
    config = deep_update(DEFAULTS, dict(section or {}))
    if config["wilcoxon"] != "exact_two_sided":
        raise ValueError("only the exact two-sided Wilcoxon signed-rank test is implemented "
                         f"(evaluation.wilcoxon = {config['wilcoxon']!r})")
    return config
