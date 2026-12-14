"""Detection metrics of Sec. IV-A3 as tabulated in Tables tab:ablation and tab:detection."""
from __future__ import annotations

import math
from typing import Dict

from lytrack.evaluation.config import DEFAULTS

FRACTION_KEYS = ("precision", "recall", "map50", "map5095")


def detection_summary(validate_result: dict) -> Dict[str, float]:
    """Percent summary of the detector's validation.

    ``validate_result`` is the dict returned by ``lytrack.detector.validate``: ``precision``, ``recall``,
    ``map50`` and ``map5095`` as fractions in [0, 1], plus ``speed_fps``. Returns the four accuracy
    figures in percent, the way the tables print them, and ``speed_fps`` unchanged.

    P = TP / (TP + FP) and R = TP / (TP + FN) must be read at confidence 0.25, while mAP integrates
    the whole precision-recall curve (Sec. IV-A3). When the result says which confidence it used
    (``validate_result["conf"]``), it has to be 0.25.
    """
    conf = float(validate_result.get("conf", DEFAULTS["conf"]))
    if not math.isclose(conf, DEFAULTS["conf"]):
        raise ValueError("precision and recall must be computed at confidence "
                         f"{DEFAULTS['conf']} (Sec. IV-A3), the result was produced at {conf}")
    summary: Dict[str, float] = {}
    for key in FRACTION_KEYS:
        value = float(validate_result[key])
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{key} must be a fraction in [0, 1], got {value}; the summary converts to percent")
        summary[key] = 100.0 * value
    if "speed_fps" in validate_result:
        summary["speed_fps"] = float(validate_result["speed_fps"])
    return summary
